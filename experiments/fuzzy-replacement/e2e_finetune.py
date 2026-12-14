"""End-to-end fine-tuning after matching: the whole Pythia-14M, with the six K=8 progressive fuzzy blocks spliced in.

Post-step to the all-six progressive K=8 run. Every parameter is trained (embeddings, attention, LayerNorms,
fuzzy blocks) with next-token cross-entropy on TinyStories training text. Held-out CE uses the same 32 windows
as the matching runs, so numbers are comparable.

--control  fine-tunes the ORIGINAL model (no fuzzy blocks) with the same schedule. Its gap is measured against
the fixed original teacher, which is what the fuzzy model is compared to. Without this control, any improvement
could be the teacher adapting to TinyStories rather than the replacement recovering.

Log rows use val_ce_fuzzy for the current model's held-out CE (the control reuses the key), and val_gap
against the fixed original teacher, so make_dashboard.py can read them.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fuzzy import TSKFuzzyFFN
from pythia_stage import HERE, MODEL_DIR, TRAIN_TXT, VALID_TXT, heldout_ce, stream_tokens, windows, write_status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="runs/pythia-all-prog-K8")
    ap.add_argument("--rules", type=int, default=8)
    ap.add_argument("--control", action="store_true", help="fine-tune the original model without replacement")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--train-chars", type=int, default=4_000_000)
    ap.add_argument("--valid-chars", type=int, default=400_000)
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    name = args.name or ("e2e-control" if args.control else "e2e-prog-K8")
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    write_status(out, state="loading", step=0, total=args.steps, name=name)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).to(device)
    blocks = model.gpt_neox.layers
    d = model.config.hidden_size

    # Fixed original teacher: a separate frozen copy, used for the gap denominator.
    teacher = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    train_win = windows(stream_tokens(tok, TRAIN_TXT, args.train_chars), args.ctx)
    val_win = windows(stream_tokens(tok, VALID_TXT, args.valid_chars), args.ctx)[: args.eval_windows]

    base_ce = heldout_ce(teacher, val_win, device)
    if not args.control:
        ckpt = pathlib.Path(args.ckpt_dir)
        for t in range(len(blocks)):
            fz = TSKFuzzyFFN(d, d, n_rules=args.rules).to(device)
            fz.load_state_dict(torch.load(ckpt / f"fuzzy_ffn_L{t}.pt", map_location=device, weights_only=True))
            blocks[t].mlp = fz
    start_ce = heldout_ce(model, val_win, device)
    # Sanity check: before any training the spliced model must reproduce the matching run's gap (0.5209 at seed 0).
    print(f"teacher {base_ce:.4f}  start {start_ce:.4f}  start gap {start_ce - base_ce:.4f}", flush=True)

    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    )
    config = dict(vars(args), device=device, mode="control" if args.control else "e2e",
                  teacher_ce=base_ce, start_ce=start_ce, train_windows=int(train_win.shape[0]),
                  val_windows=int(val_win.shape[0]), layer="all", steps=args.steps,
                  trainable_params=sum(p.numel() for p in model.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    log_path = out / "log.jsonl"
    log_path.write_text("")

    def log(row: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    log(dict(step=0, stage="start", layer="all", val_ce_teacher=base_ce, val_ce_fuzzy=start_ce,
             val_gap=start_ce - base_ce, train_cka=None, train_mse_rel=None, train_loss=None,
             lr=args.lr, elapsed=0.0))
    write_status(out, state="running", step=0, total=args.steps, name=name, val_ce_teacher=base_ce, last=None)

    t0 = time.time()
    model.train()
    run_loss = 0.0
    n_run = 0
    for step in range(1, args.steps + 1):
        ids = train_win[torch.randint(0, train_win.shape[0], (args.batch,))].to(device)
        loss = model(input_ids=ids, labels=ids).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        n_run += 1
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ce = heldout_ce(model, val_win, device)
            model.train()
            row = dict(step=step, stage="e2e", layer="all", val_ce_teacher=base_ce, val_ce_fuzzy=ce,
                       val_gap=ce - base_ce, train_cka=None, train_mse_rel=None,
                       train_loss=run_loss / n_run, lr=sched.get_last_lr()[0],
                       elapsed=round(time.time() - t0, 1))
            log(row)
            write_status(out, state="running", step=step, total=args.steps, name=name,
                         val_ce_teacher=base_ce, last=row)
            print(json.dumps(row), flush=True)
            run_loss = 0.0
            n_run = 0

    model.eval()
    final_ce = heldout_ce(model, val_win, device)
    final = dict(step=args.steps, stage="final", layer="all", val_ce_teacher=base_ce, val_ce_fuzzy=final_ce,
                 val_gap=final_ce - base_ce, elapsed=round(time.time() - t0, 1))
    log(final)
    summary = dict(name=name, state="done", total=args.steps, final=final, start_ce=start_ce,
                   mode=config["mode"], fuzzy_params=None if args.control else
                   sum(p.numel() for b in [blk.mlp for blk in blocks] for p in b.parameters()),
                   note="same held-out windows as the matching runs; gap is against the fixed original teacher")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.control:
        torch.save(model.state_dict(), out / "e2e_model.pt")
    write_status(out, state="done", step=args.steps, total=args.steps, name=name, val_ce_teacher=base_ce, last=final)
    print("done", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
