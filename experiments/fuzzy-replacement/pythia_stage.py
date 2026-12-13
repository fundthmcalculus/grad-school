"""Stage 2 of the plan: replace one Pythia-14M MLP with a TSK fuzzy block, by staged activation matching.

Frozen teacher: pretrained Pythia-14M (EleutherAI, revision pinned in MODELS.md).
Replaced component: the MLP of block LAYER (GPT-NeoX parallel residual; the MLP sees LayerNorm(h)).
Objective (per token, teacher-forced on TinyStories text):
    loss = (1 - linear CKA(fuzzy(x), mlp(x))) + mean((fuzzy(x) - mlp(x))^2) / mean(mlp(x)^2)
Only the fuzzy block is trained. Every EVAL_EVERY steps the fuzzy block is spliced into the
model and held-out next-token cross-entropy is measured against the original model.

Writes runs/<name>/log.jsonl (one row per evaluation), status.json (live state for the dashboard),
summary.json (at the end) and fuzzy_ffn.pt (gitignored checkpoint).

Run:  uv run python pythia_stage.py --layer 3 --rules 4 --steps 3000 --name pythia-L3-K4
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fuzzy import TSKFuzzyFFN

HERE = pathlib.Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "pythia-14m"
DATA_DIR = pathlib.Path(os.environ.get("GRAD_SCHOOL_DATA", "/Users/sphillips/personal/grad-school/data"))
TRAIN_TXT = DATA_DIR / "tinystories" / "TinyStoriesV2-GPT4-train.txt"
VALID_TXT = DATA_DIR / "tinystories" / "TinyStoriesV2-GPT4-valid.txt"


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear CKA between two (n, d) activation matrices, in [0, 1]."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    num = (y.T @ x).pow(2).sum()
    den = (x.T @ x).norm() * (y.T @ y).norm()
    return num / den.clamp_min(1e-12)


def stream_tokens(tok, path: pathlib.Path, n_chars: int) -> torch.Tensor:
    with open(path, encoding="utf-8") as f:
        text = f.read(n_chars)
    return torch.tensor(tok(text)["input_ids"], dtype=torch.long)


def windows(stream: torch.Tensor, ctx: int) -> torch.Tensor:
    n = (stream.numel() // ctx) * ctx
    return stream[:n].view(-1, ctx)


def write_status(out: pathlib.Path, **kw) -> None:
    kw["updated"] = dt.datetime.now().isoformat(timespec="seconds")
    tmp = out / "status.json.tmp"
    tmp.write_text(json.dumps(kw, indent=2))
    tmp.replace(out / "status.json")


@torch.no_grad()
def heldout_ce(model, val_win: torch.Tensor, device: str, bs: int = 8) -> float:
    total, count = 0.0, 0
    for i in range(0, val_win.shape[0], bs):
        ids = val_win[i : i + bs].to(device)
        loss = model(input_ids=ids, labels=ids).loss.item()
        total += loss * ids.shape[0]
        count += ids.shape[0]
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--rules", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-chars", type=int, default=4_000_000)
    ap.add_argument("--valid-chars", type=int, default=400_000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    name = args.name or f"pythia-L{args.layer}-K{args.rules}"
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    write_status(out, state="loading", step=0, total=args.steps, name=name)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layer = model.gpt_neox.layers[args.layer]
    orig_mlp = layer.mlp
    d = model.config.hidden_size
    orig_params = sum(p.numel() for p in orig_mlp.parameters())

    fuzzy = TSKFuzzyFFN(d, d, n_rules=args.rules).to(device)
    fuzzy_params = sum(p.numel() for p in fuzzy.parameters())
    opt = torch.optim.AdamW(fuzzy.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    )

    train_win = windows(stream_tokens(tok, TRAIN_TXT, args.train_chars), args.ctx)
    val_win = windows(stream_tokens(tok, VALID_TXT, args.valid_chars), args.ctx)[: args.eval_windows]

    config = dict(vars(args), device=device, d_model=d, layer=args.layer,
                  teacher_mlp_params=orig_params, fuzzy_params=fuzzy_params,
                  train_windows=int(train_win.shape[0]), val_windows=int(val_win.shape[0]),
                  model="EleutherAI/pythia-14m @ cf967c0a9a04383db6f7b1108d86b2962634b4ac")
    (out / "config.json").write_text(json.dumps(config, indent=2))

    # Captured teacher activations for the replaced MLP.
    cap = {}
    hook = orig_mlp.register_forward_hook(lambda m, inp, o: cap.update(x=inp[0], y=o))

    # Baseline held-out loss with the original MLP (before any replacement).
    base_ce = heldout_ce(model, val_win, device)
    log_path = out / "log.jsonl"
    log_path.write_text("")

    def log(row: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    log(dict(step=0, val_ce_teacher=base_ce, val_ce_fuzzy=None, val_gap=None,
             train_cka=None, train_mse_rel=None, train_loss=None, lr=args.lr, elapsed=0.0))
    write_status(out, state="running", step=0, total=args.steps, name=name,
                 val_ce_teacher=base_ce, last=None)

    t0 = time.time()
    run_cka, run_mse, run_loss, n_run = 0.0, 0.0, 0.0, 0
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, train_win.shape[0], (args.batch,))
        ids = train_win[idx].to(device)
        with torch.no_grad():
            model.gpt_neox(input_ids=ids)
        x = cap["x"].reshape(-1, d)
        y = cap["y"].reshape(-1, d)

        pred = fuzzy(x)
        cka = linear_cka(pred, y)
        mse_rel = (pred - y).pow(2).mean() / y.pow(2).mean().clamp_min(1e-12)
        loss = (1.0 - cka) + mse_rel

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fuzzy.parameters(), 1.0)
        opt.step()
        sched.step()

        run_cka += cka.item()
        run_mse += mse_rel.item()
        run_loss += loss.item()
        n_run += 1

        if step % args.eval_every == 0 or step == args.steps:
            layer.mlp = fuzzy
            try:
                fz_ce = heldout_ce(model, val_win, device)
            finally:
                layer.mlp = orig_mlp
            row = dict(step=step, val_ce_teacher=base_ce, val_ce_fuzzy=fz_ce,
                       val_gap=fz_ce - base_ce,
                       train_cka=run_cka / n_run, train_mse_rel=run_mse / n_run,
                       train_loss=run_loss / n_run, lr=sched.get_last_lr()[0],
                       elapsed=round(time.time() - t0, 1))
            log(row)
            write_status(out, state="running", step=step, total=args.steps, name=name,
                         val_ce_teacher=base_ce, last=row)
            print(json.dumps(row), flush=True)
            run_cka, run_mse, run_loss, n_run = 0.0, 0.0, 0.0, 0

    hook.remove()
    torch.save(fuzzy.state_dict(), out / "fuzzy_ffn.pt")
    final = [json.loads(line) for line in open(log_path)][-1]
    summary = dict(name=name, state="done", total=args.steps, final=final,
                   teacher_mlp_params=orig_params, fuzzy_params=fuzzy_params,
                   note="held-out CE on first %d windows of %d-char validation slice, ctx %d"
                        % (val_win.shape[0], args.valid_chars, args.ctx))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_status(out, state="done", step=args.steps, total=args.steps, name=name,
                 val_ce_teacher=base_ce, last=final)
    print("done", json.dumps(summary["final"]), flush=True)


if __name__ == "__main__":
    main()
