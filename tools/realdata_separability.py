"""Threshold-free check on the SPEED+ runs of tools/realdata_speedplus.py.

For each inspection group it paints the same darkened patch onto the real photos and
compares, on spacecraft pixels only (rendered opacity > 0.5), the change score d of the
patch pixels with the change score of the unchanged spacecraft pixels. This removes the
background from the question and asks only: does the change stand out from the
baseline's own error on the spacecraft?

    python tools/realdata_separability.py --root ../speedplus/data/speedplusv2 --domain lightbox \
        --run results_real/lightbox [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from realdata_speedplus import exposure, load  # noqa: E402
from larissa.detect import difference_map, exact_quantile  # noqa: E402
from larissa.gaussians import GaussianModel, render  # noqa: E402


def auc(pos, neg):
    """Probability that a random patch pixel scores higher than a random unchanged pixel."""
    pos, neg = np.sort(pos), np.sort(neg)
    ranks = np.searchsorted(neg, pos, side="left") + 0.5 * (np.searchsorted(neg, pos, side="right")
                                                           - np.searchsorted(neg, pos, side="left"))
    return float(ranks.mean() / len(neg))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--domain", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--factors", default="0.5,0.25,0.0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    run = Path(args.run)
    cfg = json.load(open(run / "results.json"))["args"]
    model = GaussianModel.from_state_dict(torch.load(run / "baseline.pt", weights_only=True), dev)
    imgs, cams, _ = load(Path(args.root), args.domain, cfg["scale"], cfg["convention"], cfg["max_range"], dev)
    n = len(imgs)
    tr = list(range(0, n, 2))[:cfg["n_train"]]
    te = [i for i in range(n) if i not in set(tr)]
    perm = np.random.default_rng(0).permutation(te).tolist()
    cal_idx, insp_idx = perm[:40], perm[40:]
    groups = [insp_idx[k * 8:(k + 1) * 8] for k in range(min(cfg["groups"], len(insp_idx) // 8))]

    def views(idx):
        for i in idx:
            o = render(model, cams[i])
            _, a, bgl = exposure(o, imgs[i])
            yield i, o, a, bgl

    # threshold from healthy spacecraft pixels only (the calibration photos)
    cal_d = []
    for i, o, a, bgl in views(cal_idx):
        obj = o["alpha"] > 0.5
        x = ((imgs[i] - bgl * (1 - o["alpha"][..., None])) / a).clamp(0, 1)
        cal_d.append(difference_map(x, o["rgb"])[obj].flatten())
    cal_d = torch.cat(cal_d)
    tau_obj = exact_quantile(cal_d, 0.995)
    op = torch.sigmoid(model.opacity_logit)
    R = {"domain": args.domain, "tau_spacecraft_pixels_q995": tau_obj,
         "healthy_spacecraft_median_d": float(cal_d.median()), "factors": {}}
    for factor in [float(f) for f in args.factors.split(",")]:
        pos, neg, contrast = [], [], []
        for gi, gidx in enumerate(groups):
            g = torch.Generator().manual_seed(1000 + gi)
            cand = torch.nonzero(op > 0.5).squeeze(1)
            seed = cand[int(torch.randint(len(cand), (1,), generator=g))]
            dd = (model.means - model.means[seed]).norm(dim=1)
            sel = dd <= torch.quantile(dd, 0.04)
            col = torch.zeros(len(model), 3, device=dev)
            col[sel] = 1.0
            for i, o, a, bgl in views(gidx):
                obj = o["alpha"] > 0.5
                P = (render(model, cams[i], colors_override=col)["rgb"][..., 0] > 0.5) & obj
                if int(P.sum()) < 20:
                    continue
                y = imgs[i].clone()
                y[P] = y[P] * factor
                bg = bgl * (1 - o["alpha"][..., None])
                x_h = ((imgs[i] - bg) / a).clamp(0, 1)
                x_f = ((y - bg) / a).clamp(0, 1)
                d_h, d_f = difference_map(x_h, o["rgb"]), difference_map(x_f, o["rgb"])
                pos.append(d_f[P].cpu().numpy())
                neg.append(d_h[obj & ~P].cpu().numpy())
                contrast.append(float((x_h[P] - x_f[P]).abs().mean()))
        pos, neg = np.concatenate(pos), np.concatenate(neg)
        rng = np.random.default_rng(0)
        neg_s = neg if len(neg) < 400_000 else rng.choice(neg, 400_000, replace=False)
        R["factors"][str(factor)] = {
            "patch_pixels": int(len(pos)), "unchanged_pixels": int(len(neg)),
            "mean_patch_contrast": float(np.mean(contrast)),
            "auc": auc(pos, neg_s),
            "patch_recall_at_tau_spacecraft": float((pos > tau_obj).mean()),
            "unchanged_marked_at_tau_spacecraft": float((neg > tau_obj).mean()),
            "patch_recall_at_0.04": float((pos > 0.04).mean()),
            "unchanged_marked_at_0.04": float((neg > 0.04).mean()),
        }
        print(args.domain, factor, json.dumps(R["factors"][str(factor)]), flush=True)
    (run / "separability.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items() if k != "factors"}), flush=True)


if __name__ == "__main__":
    main()
