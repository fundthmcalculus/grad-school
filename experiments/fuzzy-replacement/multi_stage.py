"""Replace the MLP of several (default: all six) Pythia-14M blocks with TSK Gaussian fuzzy blocks.

Two schedules, both matching each block's output to the original MLP, as in pythia_stage.py:
  progressive  block t is trained with blocks 0..t-1 already spliced in; its target is
               orig_mlp_t(x) where x is the input the replaced prefix produces. Splice it in and move on.
  independent  every block is trained against the original model's inputs; all are spliced in at the end.

Held-out next-token CE is measured on the same windows as pythia_stage.py. Logs go to runs/<name>/ in the
same format as pythia_stage.py, so make_dashboard.py can read them (layer is reported as "all").

Run: uv run python multi_stage.py --schedule progressive --steps-per-layer 2000 --name pythia-all-prog-K4
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fuzzy import TSKFuzzyFFN
from pythia_stage import (
    HERE,
    MODEL_DIR,
    TRAIN_TXT,
    VALID_TXT,
    heldout_ce,
    linear_cka,
    stream_tokens,
    windows,
    write_status,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="all", help="'all' or a comma list such as 0,2,4")
    ap.add_argument("--schedule", choices=["progressive", "independent"], default="progressive")
    ap.add_argument("--rules", type=int, default=4)
    ap.add_argument("--consequent", choices=["dense", "lowrank", "diag"], default="dense")
    ap.add_argument("--rank", type=int, default=8, help="rank of the low-rank consequent (ignored otherwise)")
    ap.add_argument("--membership", choices=["gaussian", "cauchy", "bell"], default="gaussian")
    ap.add_argument("--steps-per-layer", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-chars", type=int, default=4_000_000)
    ap.add_argument("--valid-chars", type=int, default=400_000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    name = args.name or f"pythia-all-{args.schedule[:4]}-K{args.rules}"
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    write_status(out, state="loading", step=0, total=0, name=name)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    blocks_mod = model.gpt_neox.layers
    n_layers = len(blocks_mod)
    layers = list(range(n_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    orig = [blk.mlp for blk in blocks_mod]
    d = model.config.hidden_size
    teacher_params = sum(p.numel() for p in orig[0].parameters()) * len(layers)

    train_win = windows(stream_tokens(tok, TRAIN_TXT, args.train_chars), args.ctx)
    val_win = windows(stream_tokens(tok, VALID_TXT, args.valid_chars), args.ctx)[: args.eval_windows]
    total_steps = args.steps_per_layer * len(layers)

    fuzzy_params = 0
    blocks: dict[int, TSKFuzzyFFN] = {}
    base_ce = heldout_ce(model, val_win, device)
    config = dict(vars(args), device=device, layer="all", steps=total_steps, d_model=d,
                  teacher_mlp_params=teacher_params, fuzzy_params=None, layers_replaced=layers,
                  train_windows=int(train_win.shape[0]), val_windows=int(val_win.shape[0]),
                  model="EleutherAI/pythia-14m @ cf967c0a9a04383db6f7b1108d86b2962634b4ac")
    (out / "config.json").write_text(json.dumps(config, indent=2))

    log_path = out / "log.jsonl"
    log_path.write_text("")

    def log(row: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    log(dict(step=0, stage="none", layer="none", val_ce_teacher=base_ce, val_ce_fuzzy=None,
             val_gap=None, train_cka=None, train_mse_rel=None, train_loss=None, lr=args.lr, elapsed=0.0))
    write_status(out, state="running", step=0, total=total_steps, name=name, val_ce_teacher=base_ce, last=None)

    t0 = time.time()
    gstep = 0
    for t in layers:
        fz = TSKFuzzyFFN(d, d, n_rules=args.rules, consequent=args.consequent, rank=args.rank,
                         membership=args.membership).to(device)
        fuzzy_params = sum(p.numel() for p in fz.parameters())
        opt = torch.optim.AdamW(fz.parameters(), lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, args.steps_per_layer) / args.steps_per_layer))
        )
        cap: dict[str, torch.Tensor] = {}
        hook = orig[t].register_forward_hook(lambda m, inp, o: cap.__setitem__("x", inp[0]))
        run_cka = run_mse = run_loss = 0.0
        n_run = 0
        for s in range(1, args.steps_per_layer + 1):
            ids = train_win[torch.randint(0, train_win.shape[0], (args.batch,))].to(device)
            with torch.no_grad():
                model.gpt_neox(input_ids=ids)  # progressive: earlier blocks already spliced in
                x = cap["x"].reshape(-1, d)
                y = orig[t](x)  # teacher target for this block's input
            pred = fz(x)
            cka = linear_cka(pred, y)
            mse_rel = (pred - y).pow(2).mean() / y.pow(2).mean().clamp_min(1e-12)
            loss = (1.0 - cka) + mse_rel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fz.parameters(), 1.0)
            opt.step()
            sched.step()
            gstep += 1
            run_cka += cka.item()
            run_mse += mse_rel.item()
            run_loss += loss.item()
            n_run += 1

            if s % args.eval_every == 0 or s == args.steps_per_layer:
                # Splice the block in only for the evaluation, so the training forward path is unchanged.
                blocks_mod[t].mlp = fz
                try:
                    ce = heldout_ce(model, val_win, device)
                finally:
                    blocks_mod[t].mlp = orig[t]
                row = dict(step=gstep, stage=t, layer=t, val_ce_teacher=base_ce, val_ce_fuzzy=ce,
                           val_gap=ce - base_ce, train_cka=run_cka / n_run, train_mse_rel=run_mse / n_run,
                           train_loss=run_loss / n_run, lr=sched.get_last_lr()[0],
                           elapsed=round(time.time() - t0, 1))
                log(row)
                write_status(out, state="running", step=gstep, total=total_steps, name=name,
                             val_ce_teacher=base_ce, last=row)
                print(json.dumps(row), flush=True)
                run_cka = run_mse = run_loss = 0.0
                n_run = 0

        hook.remove()
        blocks[t] = fz
        torch.save(fz.state_dict(), out / f"fuzzy_ffn_L{t}.pt")
        if args.schedule == "progressive":
            blocks_mod[t].mlp = fz  # later stages see this block in place

    if args.schedule == "independent":
        for t, fz in blocks.items():
            blocks_mod[t].mlp = fz

    final_ce = heldout_ce(model, val_win, device)
    final = dict(step=gstep, stage="all", layer="all", val_ce_teacher=base_ce, val_ce_fuzzy=final_ce,
                 val_gap=final_ce - base_ce, elapsed=round(time.time() - t0, 1))
    log(final)
    config["fuzzy_params"] = fuzzy_params * len(layers)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    summary = dict(name=name, state="done", total=total_steps, final=final,
                   teacher_mlp_params=teacher_params, fuzzy_params=fuzzy_params * len(layers),
                   schedule=args.schedule, layers_replaced=layers,
                   note="all listed MLPs replaced; attention untouched; held-out CE on the same windows as pythia_stage.py")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_status(out, state="done", step=gstep, total=total_steps, name=name, val_ce_teacher=base_ce, last=final)
    print("done", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
