"""Train and/or evaluate a degree-3 SH (16 coefficients) baseline across camera offsets.

    python tools/eval_sh3.py --train --save-baseline baseline_sh3.pt --out audit [--device cuda:0]
    python tools/eval_sh3.py --baseline baseline_sh3.pt --out audit [--device cuda:0]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ablation_reference import TARGET, cams_at  # noqa: E402
from audit_checks import EXPECTED, FAULTS, correct  # noqa: E402
from audit_fairness_and_heldout import (  # noqa: E402
    _blur3_b,
    classify_3dgs_fast,
    diff_map_batch,
    fast_metrics,
    levels_from_passes,
    prep_3dgs_geom,
    vote_3dgs_from_dmap,
)
from larissa.detect import add_sensor_noise, difference_map, exact_quantile, verdict  # noqa: E402
from larissa.gaussians import GaussianModel, init_from_views, psnr, render, train  # noqa: E402
from larissa.scene import build_satellite, fibonacci_cameras, perturb, render_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None, help="existing SH-3 baseline checkpoint")
    ap.add_argument("--train", action="store_true", help="train a fresh degree-3 SH baseline from scratch")
    ap.add_argument("--save-baseline", default=None, help="where to save trained SH-3 baseline")
    ap.add_argument("--out", default="audit")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--deltas", default="0,0.5,1,2,3,5,10,20,45")
    args = ap.parse_args()

    dev = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = 256
    healthy = build_satellite(None, 68.0)

    if args.train or not args.baseline:
        t0 = time.time()
        gen = torch.Generator().manual_seed(0)
        cams_all = fibonacci_cameras(108, 9.0, S, S)
        hold_idx = set(range(0, len(cams_all), 9)[:12])
        train_cams = [c for i, c in enumerate(cams_all) if i not in hold_idx]
        hold_cams = [c for i, c in enumerate(cams_all) if i in hold_idx]
        train_views = [render_scene(healthy, c, device=dev) for c in train_cams]
        for v in train_views:
            v["rgb"] = add_sensor_noise(v["rgb"].cpu(), gen).to(dev)
            for k in ("depth", "comp"):
                v[k] = v[k].cpu()
        views_cpu = [{"rgb": v["rgb"].cpu(), "depth": v["depth"], "comp": v["comp"]} for v in train_views]
        model = init_from_views(views_cpu, list(train_cams), stride=3, voxel=0.02, max_points=60_000,
                                seed=0, device=dev, sh_degree=3)
        model = train(model, [v["rgb"] for v in train_views], train_cams, iters=args.iters, seed=0,
                      log_every=max(1, args.iters // 10),
                      prune_at=tuple(int(args.iters * f) for f in (0.3, 0.6)))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_s = time.time() - t0
        with torch.no_grad():
            clean_hold = [render_scene(healthy, c, device=dev)["rgb"] for c in hold_cams]
            hold_psnr = sum(psnr(render(model, c)["rgb"].clamp(0, 1), g) for c, g in zip(hold_cams, clean_hold)) / len(hold_cams)
        if args.save_baseline:
            torch.save(model.state_dict(), args.save_baseline)
        diag_sh3 = {}
        for delta in (0, 5, 10, 20, 45):
            percam, tot_hi, tot_fg, psnrs = [], 0, 0, []
            for c in cams_at(delta, S):
                tr = render_scene(healthy, c, device=dev)
                with torch.no_grad():
                    o = render(model, c)["rgb"].clamp(0, 1)
                    d = difference_map(tr["rgb"], o)
                fg = tr["comp"] > 0
                hi = (d > 0.04) & fg
                percam.append(round(100.0 * float(hi.sum()) / max(1, int(fg.sum())), 1))
                tot_hi += int(hi.sum()); tot_fg += int(fg.sum()); psnrs.append(psnr(o, tr["rgb"]))
            diag_sh3[str(delta)] = {"mean_psnr": round(st.mean(psnrs), 2),
                                    "fg_above_0.04_pct": round(100.0 * tot_hi / tot_fg, 2),
                                    "per_cam_pct": percam}
        (out_dir / "sh3_experiment.json").write_text(
            json.dumps({"gaussians": len(model), "train_s": round(train_s, 1),
                        "holdout_psnr_db": round(hold_psnr, 2), "diag": diag_sh3}, indent=1))
    else:
        model = GaussianModel.from_state_dict(torch.load(args.baseline, weights_only=True), dev)

    # Multi-offset evaluation
    comps = model.comp
    deltas = [float(x) for x in args.deltas.split(",")]
    zero_img = torch.zeros(S, S, 3)

    def capture(scene, cam, gen):
        true = perturb(cam, 0.15, 0.01, gen)
        return add_sensor_noise(render_scene(scene, true, device=dev)["rgb"].cpu(), gen).to(dev), true

    methods = ["sh3_mv1", "sh3_mv2", "sh3_mv2_k1"]
    summary = []
    t0 = time.time()
    for delta in deltas:
        ref_cams, cams = cams_at(0.0, S), cams_at(delta, S)
        with torch.no_grad():
            base_outs = [render(model, c) for c in cams]
        base_rgbs = torch.stack([o["rgb"] for o in base_outs])
        base_blur = _blur3_b(base_rgbs.clamp(0, 1)).permute(0, 2, 3, 1)
        geom_orig = prep_3dgs_geom(base_outs, S, S, use_floor=False)
        geom_flr = prep_3dgs_geom(base_outs, S, S, use_floor=True)
        counts = {m: {s: 0 for s in FAULTS} for m in methods}
        ious = {m: {s: [] for s in TARGET} for m in methods}
        recs = {m: {s: [] for s in TARGET} for m in methods}
        fps = {m: [] for m in methods}
        taus = {m: [] for m in methods}
        for seed in range(args.seeds):
            gen = torch.Generator().manual_seed(200_000 + int(round(delta * 1000)) * 100 + seed)
            for c in ref_cams:
                perturb(c, 0.15, 0.01, gen)
                add_sensor_noise(zero_img, gen)
            cal = [torch.stack([capture(healthy, c, gen)[0] for c in cams]) for _ in range(args.passes)]
            d_cal = [diff_map_batch(p, base_rgbs, shift=2) for p in cal]
            tau5 = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_cal]), 0.995))
            tau1 = max(0.04, exact_quantile(d_cal[0].flatten(), 0.995))
            thr_mv1 = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_orig, d, tau5, min_votes=1)[2].items()} for d in d_cal])
            thr_mv2 = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_flr, d, tau5, min_votes=2)[2].items()} for d in d_cal])
            thr_mv2_k1 = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_flr, d_cal[0], tau1, min_votes=2)[2].items()}])
            taus["sh3_mv1"].append(tau5); taus["sh3_mv2"].append(tau5); taus["sh3_mv2_k1"].append(tau1)
            for name, (fault, az) in FAULTS.items():
                scene, href = build_satellite(fault, az), build_satellite(None, az)
                imgs_l, gts_l = [], []
                for c in cams:
                    img, true = capture(scene, c, gen)
                    imgs_l.append(img)
                    if fault is None:
                        gts_l.append(torch.zeros(S, S, dtype=torch.bool, device=dev))
                    else:
                        a, b = render_scene(scene, true, device=dev), render_scene(href, true, device=dev)
                        gts_l.append((a["comp"] != b["comp"]) | (a["material"] != b["material"]))
                imgs, gts = torch.stack(imgs_l), torch.stack(gts_l)
                obs_b = _blur3_b(imgs).permute(0, 2, 3, 1)
                dm = diff_map_batch(imgs, base_rgbs, shift=2)
                for mkey, geom_u, t_u, th_u, mv_u, tm_u in [
                    ("sh3_mv1", geom_orig, tau5, thr_mv1, 1, False),
                    ("sh3_mv2", geom_flr, tau5, thr_mv2, 2, True),
                    ("sh3_mv2_k1", geom_flr, tau1, thr_mv2_k1, 2, True),
                ]:
                    masks, fl, cd = vote_3dgs_from_dmap(comps, geom_u, dm, t_u, min_votes=mv_u, comp_thresholds=th_u)
                    cl = classify_3dgs_fast(comps, geom_u, obs_b, base_blur, masks, fl, cd, use_true_median=tm_u)
                    counts[mkey][name] += int(correct(verdict(cl), EXPECTED[name]))
                    iou, rec, fp = fast_metrics(masks, gts)
                    if name == "healthy_control":
                        fps[mkey].append(fp)
                    if name in TARGET:
                        ious[mkey][name].append(iou)
                        recs[mkey][name].append(rec)
        for m in methods:
            summary.append({
                "delta": delta, "method": m, "tau_mean": round(st.mean(taus[m]), 4),
                "faults": sum(counts[m][s] for s in TARGET),
                "healthy": counts[m]["healthy_control"], "sun": counts[m]["sun_shift_control"],
                "by_scenario": counts[m],
                "iou": {s: round(st.mean(ious[m][s]), 4) for s in TARGET},
                "recall": {s: round(st.mean(recs[m][s]), 4) for s in TARGET},
                "healthy_fp_rate": round(st.mean(fps[m]), 5),
            })
    out_path = out_dir / "sh3_offsets_eval.json"
    out_path.write_text(json.dumps({"offsets": summary, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"wrote {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
