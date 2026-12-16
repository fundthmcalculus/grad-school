"""Sequential back-to-front replacement of ResNet-18's residual blocks with TSK fuzzy blocks.

Stages go from the last block (layer4.1) to the first (layer1.0). Replaced: each BasicBlock's residual branch
(conv-bn-relu-conv-bn), as a TSK block over the 3x3 patch around each position with dense consequents.
Kept: stem conv1/bn1, the shortcut of every block (identity or 1x1 downsample), avgpool, and the restricted
100-class head. The ReLU and max-pool have no parameters and are unchanged.

Fitting: the input to block b is the TEACHER's prefix (blocks before b are unchanged when b is replaced), so the
target is the teacher's branch on that input and does not depend on later replacements. Loss per stage:
    (1 - linear CKA over tokens) + relative MSE, on the branch output. No labels.

Evaluation after each stage: held-out top-1 and agreement with the teacher on the full replaced model. The
held-out half is the same 25/25 split as resnet_head.py. Results are written to runs/resnet-seq/stages.json.

Run: uv run python resnet_seq.py --rules 2 --steps 1500
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from fuzzy import TSKFuzzyFFN
from pythia_stage import linear_cka
from resnet_head import MEAN, STD, WEIGHTS, class_indices, load_test

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "data" / "cache_test224.npz"


class FuzzyBlock(nn.Module):
    """Residual block whose branch is a TSK block over 3x3 patches; shortcut taken from the teacher block."""

    def __init__(self, teacher: torchvision.models.resnet.BasicBlock, rules: int) -> None:
        super().__init__()
        c_in = teacher.conv1.in_channels
        c_out = teacher.conv2.out_channels
        self.c_in = c_in
        self.c_out = c_out
        self.stride = teacher.conv1.stride[0]
        self.fuzzy = TSKFuzzyFFN(9 * c_in, c_out, n_rules=rules)
        self.downsample = teacher.downsample  # kept: linear (conv + bn)

    def branch(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        Ho = (H + 2 - 3) // self.stride + 1
        Wo = (W + 2 - 3) // self.stride + 1
        patches = F.unfold(x, kernel_size=3, padding=1, stride=self.stride)  # B, 9C, L
        tokens = patches.transpose(1, 2).reshape(-1, 9 * self.c_in)
        y = self.fuzzy(tokens)  # (B*L, c_out)
        return y.reshape(B, Ho * Wo, self.c_out).transpose(1, 2).reshape(B, self.c_out, Ho, Wo)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idt = self.downsample(x) if self.downsample is not None else x
        return F.relu(idt + self.branch(x))


def teacher_branch(blk: torchvision.models.resnet.BasicBlock, x: torch.Tensor) -> torch.Tensor:
    return blk.bn2(blk.conv2(blk.relu(blk.bn1(blk.conv1(x)))))


def stem(net, x: torch.Tensor) -> torch.Tensor:
    x = net.relu(net.bn1(net.conv1(x)))
    return net.maxpool(x)


def forward_logits(net, blocks, x, W, b):
    x = stem(net, x)
    for blk in blocks:
        x = blk(x)
    x = torch.flatten(net.avgpool(x), 1)
    return x @ W.T + b


def batch_tensor(arr: np.ndarray, idx: np.ndarray, device: str, flip: np.ndarray | None = None) -> torch.Tensor:
    x = torch.from_numpy(arr[idx]).permute(0, 3, 1, 2).float() / 255.0
    if flip is not None:
        x[torch.from_numpy(flip)] = torch.flip(x[torch.from_numpy(flip)], dims=[3])
    return ((x - MEAN) / STD).to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=4096, help="tokens sampled per step for the loss")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="resnet-seq")
    ap.add_argument("--standardize", action="store_true",
                    help="z-score patch features per dimension, using statistics of the block's own input (fit half)")
    ap.add_argument("--sigma-scale", type=float, default=1.0,
                    help="multiplies the initial membership width of each block (1.0 = sqrt(d_in))")
    ap.add_argument("--blocks", type=int, nargs="+", default=None,
                    help="block indices (0..7) to replace, in this order; overrides --order")
    ap.add_argument("--rules-map", nargs="+", default=[],
                    help="per-block rule overrides as idx:K, e.g. 7:8")
    ap.add_argument("--order", choices=["back", "front"], default="back",
                    help="back: layer4.1 first (previous run); front: layer1.0 first (progressive forward)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    if CACHE.exists():
        z = np.load(CACHE)
        arr, labels = z["arr"], z["labels"]
    else:
        arr, labels = load_test()
        np.savez(CACHE, arr=arr, labels=labels)

    # Same split procedure as resnet_head.py (seeded per class, half fit, half held out).
    fit_mask = np.zeros(len(labels), dtype=bool)
    for c in range(100):
        ids = np.where(labels == c)[0]
        fit_mask[rng.permutation(ids)[: len(ids) // 2]] = True
    fit_idx, test_idx = np.where(fit_mask)[0], np.where(~fit_mask)[0]
    y_test = torch.from_numpy(labels[test_idx])

    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    cls = torch.tensor(class_indices())
    W = net.fc.weight.detach()[cls].clone().to(device)
    b = net.fc.bias.detach()[cls].clone().to(device)

    teacher_blocks = [blk for layer in (net.layer1, net.layer2, net.layer3, net.layer4) for blk in layer]
    n = len(teacher_blocks)
    blocks = list(teacher_blocks)  # current model: teacher blocks until replaced

    @torch.no_grad()
    def eval_model():
        preds, agree_pred = [], []
        t_logits_all = []
        for i in range(0, len(test_idx), 64):
            ids = test_idx[i : i + 64]
            x = batch_tensor(arr, ids, device)
            logits = forward_logits(net, blocks, x, W, b).cpu()
            preds.append(logits.argmax(-1))
        pred = torch.cat(preds)
        return (pred == y_test).float().mean().item(), (pred == teacher_pred).float().mean().item(), pred

    # Teacher restricted predictions on held-out, for agreement.
    with torch.no_grad():
        tp = []
        for i in range(0, len(test_idx), 64):
            ids = test_idx[i : i + 64]
            tp.append(forward_logits(net, teacher_blocks, batch_tensor(arr, ids, device), W, b).cpu().argmax(-1))
        teacher_pred = torch.cat(tp)
    teacher_acc = (teacher_pred == y_test).float().mean().item()
    print(f"teacher top-1 held-out {teacher_acc:.4f}", flush=True)

    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    stages = []
    config = dict(vars(args), device=device, teacher_top1=teacher_acc, n_blocks=n,
                  order_label=("back-to-front (layer4.1 first)" if args.order == "back"
                               else "front-to-back (layer1.0 first, progressive)"),
                  fit=int(len(fit_idx)), test=int(len(test_idx)),
                  standardize=args.standardize, sigma_scale=args.sigma_scale)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    if args.blocks is not None:
        order = list(args.blocks)
    else:
        order = list(range(n - 1, -1, -1)) if args.order == "back" else list(range(n))
    rules_for = {int(k): int(v) for k, v in (kv.split(":") for kv in args.rules_map)}
    for stage_no, idx in enumerate(order, start=1):
        tb = teacher_blocks[idx]
        fb = FuzzyBlock(tb, rules=rules_for.get(idx, args.rules)).to(device)
        if args.standardize:
            # statistics of the 3x3 patch features this block actually receives (current prefix, fit half)
            with torch.no_grad():
                toks = []
                for i in range(0, 256, 64):
                    xs = stem(net, batch_tensor(arr, fit_idx[i : i + 64], device))
                    for blk in blocks[:idx]:
                        xs = blk(xs)
                    pat = F.unfold(xs, kernel_size=3, padding=1, stride=tb.conv1.stride[0])
                    toks.append(pat.transpose(1, 2).reshape(-1, pat.shape[1]))
                toks = torch.cat(toks)
                mu, sd = toks.mean(0), toks.std(0).clamp_min(1e-6)
            from diag_membership import StdWrap
            fb.fuzzy = StdWrap(fb.fuzzy, mu, sd).to(device)
        if args.sigma_scale != 1.0:
            with torch.no_grad():
                fb.fuzzy.log_sigma.add_(math.log(args.sigma_scale))
        fb.fuzzy.train()
        n_params = sum(p.numel() for p in fb.fuzzy.parameters())
        teacher_params = sum(p.numel() for p in tb.conv1.parameters()) + sum(p.numel() for p in tb.conv2.parameters())
        opt = torch.optim.AdamW(fb.fuzzy.parameters(), lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
        for step in range(1, args.steps + 1):
            ids = rng.choice(fit_idx, size=args.batch, replace=False)
            flip = rng.random(args.batch) < 0.5
            x = batch_tensor(arr, ids, device, flip=flip)
            with torch.no_grad():
                x = stem(net, x)
                for blk in blocks[:idx]:  # teacher prefix (blocks before idx are still teacher here)
                    x = blk(x)
                target = teacher_branch(tb, x)
            pred = fb.branch(x)
            tgt = target.permute(0, 2, 3, 1).reshape(-1, target.shape[1])
            prd = pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1])
            sel = torch.randperm(tgt.shape[0], device=device)[: args.tokens]
            tgt, prd = tgt[sel], prd[sel]
            cka = linear_cka(prd, tgt)
            mse_rel = (prd - tgt).pow(2).mean() / tgt.pow(2).mean().clamp_min(1e-12)
            loss = (1.0 - cka) + mse_rel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fb.fuzzy.parameters(), 1.0)
            opt.step()
            sched.step()

        # Held-out branch match at this block's input (teacher prefix), then install and evaluate the full model.
        fb.fuzzy.eval()
        with torch.no_grad():
            ids = test_idx[:256]
            x = stem(net, batch_tensor(arr, ids, device))
            for blk in blocks[:idx]:
                x = blk(x)
            tgt = teacher_branch(tb, x)
            prd = fb.branch(x)
            tgt2 = tgt.permute(0, 2, 3, 1).reshape(-1, tgt.shape[1])
            prd2 = prd.permute(0, 2, 3, 1).reshape(-1, prd.shape[1])
            held_cka = linear_cka(prd2, tgt2).item()
            held_rel = ((prd2 - tgt2).pow(2).mean() / tgt2.pow(2).mean()).item()
        blocks[idx] = fb
        acc, agree, _ = eval_model()
        row = dict(stage=stage_no, block=idx, name=f"layer{idx // 2 + 1}.{idx % 2}", params=n_params,
                   teacher_branch_params=teacher_params, held_branch_cka=held_cka, held_branch_rel_mse=held_rel,
                   top1=acc, drop_vs_teacher=teacher_acc - acc, agreement_with_teacher=agree,
                   replaced=sorted(i for i in range(n) if isinstance(blocks[i], FuzzyBlock)))
        stages.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                          if k != "replaced"}), flush=True)
        (out / "stages.json").write_text(json.dumps(dict(teacher_top1=teacher_acc, stages=stages), indent=2))

    print("done", out / "stages.json", flush=True)


if __name__ == "__main__":
    main()
