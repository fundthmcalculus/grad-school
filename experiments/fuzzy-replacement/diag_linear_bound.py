"""Linear upper-bound check for layer4.1's residual branch: how well can ANY linear map on the 3x3 patch do?

If a linear map matches the TSK block's held-out CKA and relative MSE, the fuzzy structure is not contributing.
Input: the teacher's activation entering layer4.1 (layer4.0 output). Target: teacher branch of layer4.1.
Fit on the fit half (subsampled tokens, ridge regression); evaluate on held-out tokens.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from pythia_stage import linear_cka
from resnet_head import WEIGHTS, class_indices  # noqa: F401  (ensures same weights/paths)
from resnet_seq import CACHE, batch_tensor, stem, teacher_branch

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    z = np.load(CACHE)
    arr, labels = z["arr"], z["labels"]
    rng = np.random.default_rng(0)  # same split as resnet_seq.py
    fit_mask = np.zeros(len(labels), dtype=bool)
    for c in range(100):
        ids = np.where(labels == c)[0]
        fit_mask[rng.permutation(ids)[: len(ids) // 2]] = True
    fit_idx, test_idx = np.where(fit_mask)[0], np.where(~fit_mask)[0]

    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.eval().to(device)
    teacher = [blk for layer in (net.layer1, net.layer2, net.layer3, net.layer4) for blk in layer]
    tb = teacher[7]
    stride = tb.conv1.stride[0]

    def tokens(ids: np.ndarray, flip: bool = False):
        x = batch_tensor(arr, ids, device)
        if flip:
            x = torch.flip(x, dims=[3])
        with torch.no_grad():
            x = stem(net, x)
            for blk in teacher[:7]:
                x = blk(x)
            tgt = teacher_branch(tb, x)
            pat = F.unfold(x, kernel_size=3, padding=1, stride=stride)  # B, 9C, L
        P = pat.transpose(1, 2).reshape(-1, pat.shape[1]).float().cpu()
        T = tgt.permute(0, 2, 3, 1).reshape(-1, tgt.shape[1]).float().cpu()
        return P, T

    Pf, Tf = [], []
    for i in range(0, len(fit_idx), 64):
        P, T = tokens(fit_idx[i : i + 64])
        Pf.append(P)
        Tf.append(T)
    P, T = torch.cat(Pf), torch.cat(Tf)
    sel = torch.randperm(P.shape[0], generator=torch.Generator().manual_seed(0))[:60000]
    P, T = P[sel], T[sel]

    Ph, Th = [], []
    for i in range(0, 256, 64):
        p, t = tokens(test_idx[i : i + 64])
        Ph.append(p)
        Th.append(t)
    Ph, Th = torch.cat(Ph), torch.cat(Th)

    # ridge with bias: W = (X^T X + lam I)^-1 X^T Y
    Xa = torch.cat([P, torch.ones(P.shape[0], 1)], 1).double()
    Xh = torch.cat([Ph, torch.ones(Ph.shape[0], 1)], 1).double()
    Y = T.double()
    lam = 1e-3 * float(Xa.pow(2).mean())
    A = Xa.T @ Xa + lam * torch.eye(Xa.shape[1], dtype=torch.float64)
    Wt = torch.linalg.solve(A, Xa.T @ Y)
    pred = (Xh @ Wt).float()
    cka = linear_cka(pred, Th.float()).item()
    rel = ((pred - Th).pow(2).mean() / Th.pow(2).mean()).item()
    out = dict(block="layer4.1", linear_patch_map_held_cka=cka, linear_patch_map_held_rel_mse=rel,
               fit_tokens=int(P.shape[0]), held_tokens=int(Ph.shape[0]))
    (HERE / "runs" / "diag-linear-bound.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
