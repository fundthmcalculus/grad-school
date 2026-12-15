"""Does the Gaussian partition actually separate inputs? Measures the normalized rule weights of a trained block.

Trains layer4.1 alone (individual case) at K rules with the same objective as resnet_seq.py, then on held-out
tokens reports: mean max-weight, mean entropy (nats; log K = uniform), fraction of tokens whose top rule takes
>= 0.9, and the spread of the weights across tokens. Also reports held CKA and relative MSE of the branch.

--sigma-scale multiplies the initial width (default 1.0 = sqrt(d_in), the current setting).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import torch

from pythia_stage import linear_cka
from resnet_seq import CACHE, FuzzyBlock, batch_tensor, stem, teacher_branch
from resnet_head import WEIGHTS
import torchvision

HERE = pathlib.Path(__file__).resolve().parent


class StdWrap(torch.nn.Module):
    """Standardize inputs, then apply the wrapped TSK block. Exposes membership_weights on standardized inputs."""

    def __init__(self, inner, mu, sd):
        super().__init__()
        self.inner = inner
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)

    def forward(self, x):
        return self.inner((x - self.mu) / self.sd)

    def membership_weights(self, x):
        return self.inner.membership_weights((x - self.mu) / self.sd)

    @property
    def log_sigma(self):
        return self.inner.log_sigma


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, default=8)
    ap.add_argument("--sigma-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--standardize", action="store_true",
                    help="z-score the patch features with fit-set mean/std before the fuzzy block")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    z = np.load(CACHE)
    arr, labels = z["arr"], z["labels"]
    fit_mask = np.zeros(len(labels), dtype=bool)
    for c in range(100):
        ids = np.where(labels == c)[0]
        fit_mask[rng.permutation(ids)[: len(ids) // 2]] = True
    fit_idx, test_idx = np.where(fit_mask)[0], np.where(~fit_mask)[0]

    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    teacher = [blk for layer in (net.layer1, net.layer2, net.layer3, net.layer4) for blk in layer]
    tb = teacher[7]

    fb = FuzzyBlock(tb, rules=args.rules).to(device)
    fz = fb.fuzzy
    if args.standardize:
        # fit-set statistics of the 3x3 patch features entering layer4.1
        with torch.no_grad():
            toks = []
            for i in range(0, 256, 64):
                x = stem(net, batch_tensor(arr, fit_idx[i : i + 64], device))
                for blk in teacher[:7]:
                    x = blk(x)
                pat = torch.nn.functional.unfold(x, kernel_size=3, padding=1, stride=tb.conv1.stride[0])
                toks.append(pat.transpose(1, 2).reshape(-1, pat.shape[1]))
            toks = torch.cat(toks)
            mu, sd = toks.mean(0), toks.std(0).clamp_min(1e-6)
        fb.fuzzy = StdWrap(fz, mu, sd)
        fz = fb.fuzzy
    with torch.no_grad():
        fz.log_sigma.add_(math.log(args.sigma_scale))
    opt = torch.optim.AdamW(fz.parameters(), lr=args.lr, weight_decay=0.0)  # parameters of the inner block only
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    for _ in range(args.steps):
        ids = rng.choice(fit_idx, size=args.batch, replace=False)
        flip = rng.random(args.batch) < 0.5
        x = batch_tensor(arr, ids, device, flip=flip)
        with torch.no_grad():
            x = stem(net, x)
            for blk in teacher[:7]:
                x = blk(x)
            tgt_map = teacher_branch(tb, x)
        pred_map = fb.branch(x)
        tgt = tgt_map.permute(0, 2, 3, 1).reshape(-1, tgt_map.shape[1])
        prd = pred_map.permute(0, 2, 3, 1).reshape(-1, pred_map.shape[1])
        sel = torch.randperm(tgt.shape[0], device=device)[: args.tokens]
        tgt, prd = tgt[sel], prd[sel]
        loss = (1.0 - linear_cka(prd, tgt)) + (prd - tgt).pow(2).mean() / tgt.pow(2).mean().clamp_min(1e-12)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fz.parameters(), 1.0)
        opt.step()
        sched.step()

    # Held-out measurements: membership weights on the teacher-prefix tokens of 256 held-out images.
    fz.eval()
    W, Y, T = [], [], []
    with torch.no_grad():
        for i in range(0, 256, 64):
            ids = test_idx[i : i + 64]
            x = stem(net, batch_tensor(arr, ids, device))
            for blk in teacher[:7]:
                x = blk(x)
            tgt_map = teacher_branch(tb, x)
            pat = torch.nn.functional.unfold(x, kernel_size=3, padding=1, stride=tb.conv1.stride[0])
            tok = pat.transpose(1, 2).reshape(-1, pat.shape[1])
            W.append(fz.membership_weights(tok).cpu())
            Y.append(fb.branch(x).permute(0, 2, 3, 1).reshape(-1, tgt_map.shape[1]).cpu())
            T.append(tgt_map.permute(0, 2, 3, 1).reshape(-1, tgt_map.shape[1]).cpu())
    W = torch.cat(W).double()
    Y = torch.cat(Y).float()
    T = torch.cat(T).float()
    K = args.rules
    maxw = W.max(-1).values
    ent = -(W.clamp_min(1e-12) * W.clamp_min(1e-12).log()).sum(-1)
    mean_w = W.mean(0)
    stats = dict(
        rules=K, sigma_scale=args.sigma_scale, standardize=args.standardize,
        held_cka=linear_cka(Y, T).item(),
        held_rel_mse=((Y - T).pow(2).mean() / T.pow(2).mean()).item(),
        mean_max_weight=maxw.mean().item(),
        frac_tokens_top_ge_0_9=(maxw >= 0.9).double().mean().item(),
        mean_entropy_nats=ent.mean().item(),
        uniform_entropy_nats=math.log(K),
        rule_mean_weights=[round(v, 4) for v in mean_w.tolist()],
        weight_std_across_tokens=W.std(0).mean().item(),
        learned_sigma=torch.exp(fz.log_sigma).detach().cpu().tolist(),
    )
    name = args.name or f"membership-K{K}-s{args.sigma_scale:g}" + ("-std" if args.standardize else "")
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()
                      if k not in ("rule_mean_weights", "learned_sigma")}), flush=True)
    print("rule_mean_weights", stats["rule_mean_weights"], flush=True)


if __name__ == "__main__":
    main()
