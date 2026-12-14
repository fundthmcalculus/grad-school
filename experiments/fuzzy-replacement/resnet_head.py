"""Replace the classifier head of a pretrained ResNet-18 with a TSK fuzzy block, by matching the teacher's logits.

Task: the 100 classes of the mini-ImageNet test split (5,000 ImageNet-validation images, 50 per class).
Teacher: torchvision ResNet-18 (IMAGENET1K_V1), its 512 -> 1000 head restricted to those 100 classes.
Replaced: that head, as TSKFuzzyFFN(512, 100, K) with dense consequents, fitted on pooled features by
    loss = (1 - linear CKA(pred, teacher_logits)) + mean((pred - teacher)^2) / mean(teacher^2)
Labels are never used for fitting. Accuracy and agreement are measured on a held-out half of the same test split
(25 per class for fitting, 25 for testing, seeded). Horizontal flips double the fit set.

Run: uv run python resnet_head.py --rules 1 2 4 8
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision
from PIL import Image

from fuzzy import TSKFuzzyFFN
from pythia_stage import linear_cka

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "imagenet-mini-test"
META = HERE / "data" / "meta"
WEIGHTS = HERE / "models" / "resnet18-f37072fd.pth"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess(raw: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((left, top, left + 224, top + 224)), dtype=np.uint8)


def load_test() -> tuple[np.ndarray, np.ndarray]:
    imgs, labels = [], []
    for f in sorted(DATA.glob("*.parquet")):
        t = pq.read_table(f).to_pydict()
        for im, lb in zip(t["image"], t["label"]):
            imgs.append(preprocess(im["bytes"]))
            labels.append(lb)
    return np.stack(imgs), np.array(labels)


def class_indices() -> list[int]:
    """Mini-ImageNet label k -> ImageNet-1k index, via the dataset card's wnid list and the standard index file."""
    txt = (META / "mini_readme.md").read_text()
    pairs = dict((int(k), w) for k, w in re.findall(r"'(\d+)':\s*(n\d{8})", txt))
    idx = json.loads((META / "imagenet_class_index.json").read_text())
    wn2i = {v[0]: int(k) for k, v in idx.items()}
    return [wn2i[pairs[k]] for k in range(100)]


@torch.no_grad()
def pooled(backbone: torch.nn.Module, arr: np.ndarray, device: str, flip: bool = False) -> torch.Tensor:
    out = []
    for i in range(0, arr.shape[0], 64):
        x = torch.from_numpy(arr[i : i + 64]).permute(0, 3, 1, 2).float() / 255.0
        if flip:
            x = torch.flip(x, dims=[3])
        x = (x - MEAN) / STD
        out.append(backbone(x.to(device)).cpu())
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cache = DATA.parent / "cache_test224.npz"
    if cache.exists():
        z = np.load(cache)
        arr, labels = z["arr"], z["labels"]
    else:
        arr, labels = load_test()
        np.savez(cache, arr=arr, labels=labels)
    print(f"images {arr.shape} labels {labels.shape} classes {len(set(labels.tolist()))}", flush=True)

    rng = np.random.default_rng(args.seed)
    fit_mask = np.zeros(len(labels), dtype=bool)
    for c in range(100):
        ids = np.where(labels == c)[0]
        fit_mask[rng.permutation(ids)[: len(ids) // 2]] = True
    fit_idx, test_idx = np.where(fit_mask)[0], np.where(~fit_mask)[0]

    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.eval()
    cls = torch.tensor(class_indices())
    W = net.fc.weight.detach()[cls].clone()  # 100 x 512
    b = net.fc.bias.detach()[cls].clone()
    net.fc = torch.nn.Identity()
    net = net.to(device)

    feats = pooled(net, arr, device)  # N x 512
    feats_flip = pooled(net, arr, device, flip=True)
    teacher_logits = feats @ W.T + b
    teacher_logits_flip = feats_flip @ W.T + b
    y_test = torch.from_numpy(labels[test_idx])
    t_pred = teacher_logits[test_idx].argmax(-1)
    teacher_acc = (t_pred == y_test).float().mean().item()
    print(f"teacher (100-class head) top-1 on held-out half: {teacher_acc:.4f}", flush=True)

    # Fit set: original + flipped features of the fit half. Targets are the teacher's logits, no labels.
    X = torch.cat([feats[fit_idx], feats_flip[fit_idx]])
    Y = torch.cat([teacher_logits[fit_idx], teacher_logits_flip[fit_idx]])
    Xte = feats[test_idx]

    results = dict(teacher_top1=teacher_acc, n_fit=int(X.shape[0]), n_test=int(len(test_idx)), heads=[])
    for K in args.rules:
        fz = TSKFuzzyFFN(512, 100, n_rules=K).to(device)
        n_params = sum(p.numel() for p in fz.parameters())
        opt = torch.optim.AdamW(fz.parameters(), lr=args.lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
        for step in range(args.steps):
            idx = torch.randint(0, X.shape[0], (args.batch,))
            x = X[idx].to(device)
            y = Y[idx].to(device)
            pred = fz(x)
            cka = linear_cka(pred, y)
            mse_rel = (pred - y).pow(2).mean() / y.pow(2).mean().clamp_min(1e-12)
            loss = (1.0 - cka) + mse_rel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fz.parameters(), 1.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            fz.eval()
            logits = fz(Xte.to(device)).cpu()
            pred_test = logits.argmax(-1)
            top1 = (pred_test == y_test).float().mean().item()
            agree = (pred_test == t_pred).float().mean().item()
            fit_cka = linear_cka(fz(X.to(device)).cpu(), Y).item()
        row = dict(K=K, params=n_params, top1=top1, drop_vs_teacher=teacher_acc - top1,
                   agreement_with_teacher=agree, fit_cka=fit_cka)
        results["heads"].append(row)
        print(json.dumps(row), flush=True)

    out = HERE / "runs" / "resnet-head"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2))
    print("written", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
