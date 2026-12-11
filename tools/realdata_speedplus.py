"""Larissa on real camera images: the SPEED+ hardware-in-the-loop photographs.

SPEED+ (Park, Martens, Lecuyer, Izzo, D'Amico 2021; CC BY-NC-SA 4.0) contains real
photographs of a half-scale Tango spacecraft mockup taken in Stanford's TRON facility,
each with its camera pose. The mockup is rotated by a robot arm while the lamp or
lightboxes stay fixed, so the lighting on the mockup changes from photo to photo.

    python tools/realdata_speedplus.py --root ../speedplus/data/speedplusv2 --domain lightbox \
        --out results_real/lightbox [--device cuda:0] [--mode check|run]

check: trains short baselines under both quaternion conventions and reports held-out
       PSNR, to confirm the pose convention.
run:   trains a baseline on the training split, then on unseen photos of the unchanged
       mockup measures (a) rendering agreement, (b) Larissa's healthy flag rates, and
       (c) whether a synthetic darkened patch painted onto real photos is detected.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from larissa.detect import calibrate_threshold, detect, difference_map  # noqa: E402
from larissa.gaussians import GaussianModel, _prune, psnr, render, ssim_map  # noqa: E402
from larissa.scene import Camera  # noqa: E402


def quat2dcm(q):
    q = np.asarray(q, float) / np.linalg.norm(q)
    q0, q1, q2, q3 = q
    return np.array([
        [2 * q0 ** 2 - 1 + 2 * q1 ** 2, 2 * q1 * q2 + 2 * q0 * q3, 2 * q1 * q3 - 2 * q0 * q2],
        [2 * q1 * q2 - 2 * q0 * q3, 2 * q0 ** 2 - 1 + 2 * q2 ** 2, 2 * q2 * q3 + 2 * q0 * q1],
        [2 * q1 * q3 + 2 * q0 * q2, 2 * q2 * q3 - 2 * q0 * q1, 2 * q0 ** 2 - 1 + 2 * q3 ** 2]])


def load(root: Path, domain: str, scale: float, convention: str, max_range: float, dev):
    camj = json.load(open(root / "camera.json"))
    K = np.array(camj["cameraMatrix"], float)
    dist = np.array(camj["distCoeffs"], float)
    labels = json.load(open(root / domain / "test.json"))
    W, H = int(round(camj["Nu"] * scale)), int(round(camj["Nv"] * scale))
    imgs, cams, names = [], [], []
    for e in labels:
        p = root / domain / "images" / e["filename"]
        if not p.exists():
            continue
        r = np.array(e["r_Vo2To_vbs_true"], float)
        if r[2] > max_range:
            continue
        D = quat2dcm(e["q_vbs2tango_true"])
        R = D.T if convention == "A" else D
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        g = cv2.undistort(g, K, dist)
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(g).float().div(255.0)[..., None].expand(-1, -1, 3).contiguous().to(dev)
        imgs.append(x)
        cams.append(Camera(torch.tensor(R, dtype=torch.float32), torch.tensor(r, dtype=torch.float32),
                           K[0, 0] * scale, K[1, 1] * scale, K[0, 2] * scale, K[1, 2] * scale, W, H))
        names.append(e["filename"])
    return imgs, cams, names


def random_init(n, half, sh_degree, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = (torch.rand(n, 3, generator=g) * 2 - 1) * half
    k = (sh_degree + 1) ** 2
    sh = torch.zeros(n, k, 3)
    sh[:, 0] = (0.3 - 0.5) / 0.28209479177387814
    p = lambda x: x.to(dev).requires_grad_(True)  # noqa: E731
    return GaussianModel(p(means), p(torch.full((n, 3), math.log(0.008))), p(torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1)),
                         p(torch.full((n,), -2.0)), p(sh), torch.ones(n, dtype=torch.long, device=dev))


def border_level(gt, w=10):
    """Background brightness of a photo: median of a w-pixel frame around its edge."""
    g = gt[..., 0]
    edge = torch.cat([g[:w].flatten(), g[-w:].flatten(), g[:, :w].flatten(), g[:, -w:].flatten()])
    return float(edge.median())


def exposure(o, gt):
    """Composite the render over the photo's own background level, and fit one global
    gain for the spacecraft (no free offset, so training cannot explain a photo by
    brightening everything). Returns the prediction, the gain and the background level."""
    alpha = o["alpha"][..., None]
    bgl = border_level(gt)
    resid = gt - bgl * (1 - alpha.detach())
    x, y = o["rgb"].detach()[..., 0].flatten(), resid[..., 0].flatten()
    a = float(((x * y).sum() / (x * x).sum().clamp(min=1e-6)).clamp(0.3, 3.0))
    return a * o["rgb"] + bgl * (1 - alpha), a, bgl


def train(model, imgs, cams, iters, half, log, use_exposure=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    groups = [{"params": [model.means], "lr": 4e-4}, {"params": [model.log_scales], "lr": 5e-3},
              {"params": [model.quats], "lr": 1e-3}, {"params": [model.opacity_logit], "lr": 5e-2},
              {"params": [model.sh], "lr": 2.5e-3}]
    opt = torch.optim.Adam(groups, eps=1e-15)
    prune_at = {int(iters * 0.3), int(iters * 0.6)}
    t0 = time.time()
    for it in range(1, iters + 1):
        groups[0]["lr"] = 4e-4 * (0.02 ** (it / iters))
        i = int(torch.randint(len(imgs), (1,), generator=g))
        o = render(model, cams[i])
        out = exposure(o, imgs[i])[0] if use_exposure else o["rgb"]
        loss = 0.8 * (out - imgs[i]).abs().mean() + 0.2 * (1 - ssim_map(out, imgs[i]).mean()) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.means.data.clamp_(-half, half)
        if it in prune_at:
            with torch.no_grad():
                keep = torch.sigmoid(model.opacity_logit) > 0.02
            if (~keep).any():
                model = _prune(model, keep, opt, groups)
        if it % 500 == 0:
            log(f"iter {it} loss {loss.item():.4f} gaussians {len(model)} {time.time() - t0:.0f}s")
    return model


@torch.no_grad()
def evaluate_render(model, imgs, cams):
    rows = []
    for x, c in zip(imgs, cams):
        o = render(model, c)
        obj = o["alpha"] > 0.5
        y, a, b = exposure(o, x)
        y = y.clamp(0, 1)
        d = difference_map(x, y)
        rows.append({"psnr": psnr(y, x), "obj_px": int(obj.sum()),
                     "obj_share_above_0.04": float((d[obj] > 0.04).float().mean()) if obj.any() else float("nan"),
                     "obj_median_d": float(d[obj].median()) if obj.any() else float("nan"), "gain": a, "background": b})
    return rows


@torch.no_grad()
def normalized(model, imgs, cams):
    """Observed images mapped to the baseline's exposure (two global numbers per photo)."""
    out = []
    for x, c in zip(imgs, cams):
        o = render(model, c)
        _, a, bgl = exposure(o, x)
        out.append(((x - bgl * (1 - o["alpha"][..., None])) / a).clamp(0, 1))
    return out


@torch.no_grad()
def paint_patch(model, imgs, cams, sel, factor):
    """Darken the real pixels where the selected Gaussians are the visible surface."""
    col = torch.zeros(len(model), 3, device=model.means.device)
    col[sel] = 1.0
    out, cover = [], []
    for x, c in zip(imgs, cams):
        m = render(model, c, colors_override=col)["rgb"][..., 0] > 0.5
        y = x.clone()
        y[m] = y[m] * factor
        out.append(y)
        cover.append(int(m.sum()))
    return out, cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--domain", default="lightbox")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mode", default="run", choices=["check", "run"])
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--max-range", type=float, default=8.0)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--gaussians", type=int, default=80_000)
    ap.add_argument("--half", type=float, default=0.6, help="half-size of the box that holds the mockup (m)")
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--depth-tol", type=float, default=0.04)
    ap.add_argument("--groups", type=int, default=30, help="inspection groups of 8 photos")
    ap.add_argument("--convention", default="A")
    args = ap.parse_args()
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    root = Path(args.root)
    R = {"args": vars(args)}
    if args.mode == "check":
        for conv in ("A", "B"):
            imgs, cams, names = load(root, args.domain, args.scale, conv, args.max_range, dev)
            tr, te = imgs[:200], imgs[-40:]
            ctr, cte = cams[:200], cams[-40:]
            torch.manual_seed(0)
            m = train(random_init(40_000, args.half, 1, dev), tr, ctr, 1200, args.half, log)
            ev = evaluate_render(m, te, cte)
            R[conv] = {"n_images": len(imgs), "heldout_psnr": float(np.mean([e["psnr"] for e in ev])),
                       "heldout_obj_px": float(np.mean([e["obj_px"] for e in ev]))}
            log("convention", conv, R[conv])
        (out / "check.json").write_text(json.dumps(R, indent=1))
        return

    imgs, cams, names = load(root, args.domain, args.scale, args.convention, args.max_range, dev)
    n = len(imgs)
    log(f"{args.domain}: {n} photos at {cams[0].W}x{cams[0].H}")
    tr_idx = list(range(0, n, 2))[:args.n_train]
    te_idx = [i for i in range(n) if i not in set(tr_idx)]
    log(f"train {len(tr_idx)}, unseen {len(te_idx)}")
    t0 = time.time()
    model = train(random_init(args.gaussians, args.half, args.sh_degree, dev),
                  [imgs[i] for i in tr_idx], [cams[i] for i in tr_idx], args.iters, args.half, log)
    R["train_seconds"] = time.time() - t0
    R["gaussians"] = len(model)
    torch.save(model.state_dict(), out / "baseline.pt")

    # (a) rendering agreement on training and unseen photos
    ev_tr = evaluate_render(model, [imgs[i] for i in tr_idx[:150]], [cams[i] for i in tr_idx[:150]])
    ev_te = evaluate_render(model, [imgs[i] for i in te_idx], [cams[i] for i in te_idx])
    summ = lambda ev, k: float(np.nanmedian([e[k] for e in ev]))  # noqa: E731
    R["render"] = {s: {k: summ(ev, k) for k in ("psnr", "obj_share_above_0.04", "obj_median_d")}
                   for s, ev in (("train", ev_tr), ("unseen", ev_te))}
    R["render_unseen_rows"] = ev_te
    log("render", json.dumps(R["render"]))

    # (b) Larissa on unseen healthy photos: calibrate on part of them, inspect the rest in groups of 8
    rng = np.random.default_rng(0)
    perm = rng.permutation(te_idx).tolist()
    cal_idx, insp_idx = perm[:40], perm[40:]
    cal = normalized(model, [imgs[i] for i in cal_idx], [cams[i] for i in cal_idx])
    tau = calibrate_threshold(model, cal, [cams[i] for i in cal_idx])
    dcal = detect(model, cal, [cams[i] for i in cal_idx], tau, depth_tol=args.depth_tol)
    f_h = dcal.components["bus"]["flagged"] / max(1, dcal.components["bus"]["evaluated"])
    level = max(3 * f_h, f_h + 0.02)
    R["calibration"] = {"tau": tau, "healthy_flag_fraction": f_h, "alarm_level": level}
    log("calibration", R["calibration"])
    groups = [insp_idx[k * 8:(k + 1) * 8] for k in range(min(args.groups, len(insp_idx) // 8))]
    healthy, fault = [], []
    for gi, gidx in enumerate(groups):
        gi_imgs = normalized(model, [imgs[i] for i in gidx], [cams[i] for i in gidx])
        gcams = [cams[i] for i in gidx]
        d = detect(model, gi_imgs, gcams, tau, depth_tol=args.depth_tol)
        c = d.components["bus"]
        frac = c["flagged"] / max(1, c["evaluated"])
        healthy.append({"group": gi, "flagged": c["flagged"], "evaluated": c["evaluated"], "fraction": frac,
                        "alarm": bool(frac >= level and c["flagged"] >= 60),
                        "pixel_share_marked": float(torch.stack(d.masks).float().mean())})
        # (c) synthetic appearance fault painted onto the same real photos: a compact cluster of
        #     surface Gaussians (about 4% of the model) darkened to 50%
        op = torch.sigmoid(model.opacity_logit).detach()
        g = torch.Generator().manual_seed(1000 + gi)
        cand = torch.nonzero(op > 0.5).squeeze(1)
        seed = cand[int(torch.randint(len(cand), (1,), generator=g))]
        dd = (model.means.detach() - model.means.detach()[seed]).norm(dim=1)
        sel = dd <= torch.quantile(dd, 0.04)
        f_imgs, cover = paint_patch(model, [imgs[i] for i in gidx], gcams, sel, 0.5)
        f_imgs = normalized(model, f_imgs, gcams)
        d2 = detect(model, f_imgs, gcams, tau, depth_tol=args.depth_tol)
        c2 = d2.components["bus"]
        fl = d2.flagged.to(sel.device)
        ev_sel = sel & (d2.n_vis.to(sel.device) >= 2)
        fault.append({"group": gi, "patch_gaussians": int(sel.sum()), "patch_pixels": cover,
                      "flagged": c2["flagged"], "fraction": c2["flagged"] / max(1, c2["evaluated"]),
                      "alarm": bool(c2["flagged"] / max(1, c2["evaluated"]) >= level and c2["flagged"] >= 60),
                      "patch_recall": float((fl & ev_sel).sum()) / max(1, int(ev_sel.sum())),
                      "flags_outside_patch": int((fl & ~sel).sum())})
        log(f"group {gi}: healthy {frac:.3f} alarm {healthy[-1]['alarm']} | patch frac {fault[-1]['fraction']:.3f} "
            f"alarm {fault[-1]['alarm']} recall {fault[-1]['patch_recall']:.2f}")
        if gi < 3:
            for k in range(3):
                with torch.no_grad():
                    pred = exposure(render(model, gcams[k]), imgs[gidx[k]])[0].clamp(0, 1)
                row = [imgs[gidx[k]], pred, f_imgs[k], d.masks[k].float()[..., None].expand(-1, -1, 3).to(dev),
                       d2.masks[k].float()[..., None].expand(-1, -1, 3).to(dev)]
                im = (torch.cat([r.detach() for r in row], 1).cpu().numpy() * 255).astype(np.uint8)
                cv2.imwrite(str(out / f"panel_g{gi}_v{k}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    R["healthy_groups"], R["fault_groups"] = healthy, fault
    R["note"] = ("panel_*.jpg columns: real photo, baseline render, photo with painted patch "
                 "(exposure-normalized), change mask healthy, change mask with patch")
    R["summary"] = {"groups": len(groups),
                    "healthy_false_alarms": sum(h["alarm"] for h in healthy),
                    "faults_detected": sum(f["alarm"] for f in fault),
                    "healthy_fraction_median": float(np.median([h["fraction"] for h in healthy])),
                    "fault_fraction_median": float(np.median([f["fraction"] for f in fault])),
                    "patch_recall_median": float(np.median([f["patch_recall"] for f in fault]))}
    log("summary", json.dumps(R["summary"]))
    (out / "results.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
