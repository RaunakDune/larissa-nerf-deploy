"""Independent audit follow-up: bug-fix evaluation, 2D fairness baselines, and held-out faults.

    python tools/audit_fairness_and_heldout.py --out audit [--device cuda:0] [--seeds 20]

Evaluates:
1. Original 3DGS vs fixed 3DGS (floor indexing, exact quantile, true median, min_votes=2)
   and true single-pass calibration (3dgs_k1_true, fixing the leaked 5-pass tau).
2. Stronger 2D reference-image baselines for fairness:
   - wider shift windows (ref2d_s4, warp2d_s4, warp2d_s6)
   - per-camera calibrated thresholds (warp2d_percam)
   - nearest-neighbor warped reference library spaced every 10 deg (reflib_10)
3. Eleven held-out fault scenarios & severity sweeps never used in detector development
   (hinge 5..22 deg, starboard hinge 15 deg, MLI patch 1..4.7% bus area, thruster missing,
   radiator degraded).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ablation_reference import TARGET, cams_at, warp_to  # noqa: E402
from audit_checks import EXPECTED, FAULTS, correct  # noqa: E402
from larissa.dataset import LarissaSynth  # noqa: E402
from larissa.detect import _lum, _true_nanmedian, add_sensor_noise, exact_quantile, verdict  # noqa: E402
from larissa.gaussians import GaussianModel, render  # noqa: E402
from larissa.scene import COMPONENTS, build_satellite, perturb, render_scene  # noqa: E402

IDS = {n: c for c, n in COMPONENTS.items()}


def _blur3_b(x: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False)


def _shift_min_b(a: torch.Tensor, b: torch.Tensor, r: int) -> torch.Tensor:
    _, _, H, W = b.shape
    bp = F.pad(b, (r, r, r, r), mode="replicate")
    best = None
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            d = (a - bp[:, :, dy:dy + H, dx:dx + W]).abs().mean(1)
            best = d if best is None else torch.minimum(best, d)
    return best


def diff_map_batch(obs: torch.Tensor, rend: torch.Tensor, shift: int = 2) -> torch.Tensor:
    o, r = _blur3_b(obs), _blur3_b(rend)
    d = torch.maximum(_shift_min_b(o, r, shift), _shift_min_b(r, o, shift))
    return F.avg_pool2d(d[:, None], 5, stride=1, padding=2, count_include_pad=False)[:, 0]


def open3_b(mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()[:, None]
    er = -F.max_pool2d(-m, 3, 1, 1)
    return F.max_pool2d(er, 3, 1, 1)[:, 0] > 0.5


def dilate_b(mask: torch.Tensor, k: int) -> torch.Tensor:
    return F.max_pool2d(mask.float()[:, None], k, 1, k // 2)[:, 0] > 0.5


def erode_b(mask: torch.Tensor, k: int) -> torch.Tensor:
    return -F.max_pool2d(-mask.float()[:, None], k, 1, k // 2)[:, 0] > 0.5


def prep_3dgs_geom(base_outs, W: int, H: int, use_floor: bool, depth_tol: float = 0.08):
    uu_list, vv_list, on_list, empty_list = [], [], [], []
    for out in base_outs:
        u = torch.floor(out["u"]).long() if use_floor else out["u"].round().long()
        v = torch.floor(out["v"]).long() if use_floor else out["v"].round().long()
        inside = out["visible"] & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uu, vv = u.clamp(0, W - 1), v.clamp(0, H - 1)
        on = inside & (out["z"] <= out["depth"][vv, uu] + depth_tol) & (out["alpha"][vv, uu] > 0.5)
        uu_list.append(uu)
        vv_list.append(vv)
        on_list.append(on)
        empty_list.append(erode_b((out["alpha"] < 0.5)[None], 5)[0])
    return uu_list, vv_list, on_list, torch.stack(empty_list)


@torch.no_grad()
def vote_3dgs_from_dmap(comps, geom, dmaps, tau, min_views=2, min_votes=1, vote_thresh=0.5,
                        comp_thresholds=None, comp_min=60):
    dev = comps.device
    uu_list, vv_list, on_list, _ = geom
    masks = open3_b(dmaps > tau)
    dil = dilate_b(masks, 5)
    N = comps.shape[0]
    visible = torch.zeros(N, device=dev)
    changed = torch.zeros(N, device=dev)
    for vi in range(len(uu_list)):
        on = on_list[vi]
        mk = dil[vi, vv_list[vi], uu_list[vi]]
        visible += on.float()
        changed += (on & mk).float()
    score = changed / visible.clamp(min=1)
    flagged = (visible >= min_views) & (changed >= min_votes) & (score >= vote_thresh)
    cd = {}
    for cid, name in COMPONENTS.items():
        if cid == 0:
            continue
        n_eval = int(((comps == cid) & (visible >= min_views)).sum())
        n_flag = int((flagged & (comps == cid)).sum())
        frac = n_flag / max(1, n_eval)
        thr = (comp_thresholds or {}).get(name, 0.15)
        cd[name] = {
            "id": cid, "evaluated": n_eval, "flagged": n_flag, "fraction": frac,
            "threshold": thr, "changed": bool(frac >= thr and n_flag >= comp_min),
        }
    return masks, flagged, cd


@torch.no_grad()
def classify_3dgs_fast(comps, geom, obs_blur, base_blur, masks, flagged, cd, use_true_median=True):
    dev = comps.device
    uu_list, vv_list, on_list, empty = geom
    V, H, W = masks.shape
    results = {}
    for name, info in cd.items():
        if not info["changed"]:
            continue
        fl = flagged & (comps == info["id"])
        idx = torch.nonzero(fl).squeeze(1)
        if idx.numel() == 0:
            continue
        obs = torch.full((len(idx), V, 3), float("nan"), device=dev)
        base = torch.full_like(obs, float("nan"))
        for vi in range(V):
            vis = on_list[vi][idx]
            if not vis.any():
                continue
            uu, vv = uu_list[vi][idx][vis], vv_list[vi][idx][vis]
            obs[vis, vi] = obs_blur[vi, vv, uu]
            base[vis, vi] = base_blur[vi, vv, uu]
        valid = ~torch.isnan(obs[..., 0])
        ok = valid.sum(1) >= 2
        if not ok.any():
            continue
        obs, base, valid = obs[ok], base[ok], valid[ok]
        lo = _lum(torch.nan_to_num(obs, nan=0.0))
        lb = _lum(torch.nan_to_num(base, nan=0.0))
        k = valid.sum(1)
        rows = torch.arange(len(k), device=dev)

        def spread(l):
            srt = torch.sort(torch.where(valid, l, torch.tensor(float("inf"), device=dev)), dim=1).values
            trim = (k >= 4).long()
            return srt[rows, (k - 1 - trim).clamp(min=0)] - srt[rows, trim]

        if use_true_median:
            med_o, med_b = _true_nanmedian(lo, valid), _true_nanmedian(lb, valid)
        else:
            med_o = torch.nanmedian(torch.where(valid, lo, torch.tensor(float("nan"), device=dev)), dim=1).values
            med_b = torch.nanmedian(torch.where(valid, lb, torch.tensor(float("nan"), device=dev)), dim=1).values
        vanished = (med_o < 0.035) & (med_b > 0.08)
        inconsistent = spread(lo) > spread(lb) + 0.12
        n = int(ok.sum())
        v_share = float(vanished.float().sum()) / n
        i_share = float((inconsistent & ~vanished).float().sum()) / n

        fps = torch.zeros((V, H, W), dtype=torch.bool, device=dev)
        for vi in range(V):
            kk = fl & on_list[vi]
            if kk.any():
                fps[vi, vv_list[vi][kk], uu_list[vi][kk]] = True
        fps = dilate_b(fps, 21)
        raw = masks & fps
        n_new = int((raw & empty).sum())
        new_frac = n_new / max(1, int(raw.sum()))
        kind = "geometric" if (v_share >= 0.4 or i_share >= 0.3 or new_frac >= 0.10) else "appearance"
        results[name] = {
            "type": kind, "gaussians_tested": n,
            "vanished_share": round(v_share, 3), "inconsistent_share": round(i_share, 3),
            "new_matter_fraction": round(new_frac, 3),
        }
    return results


@torch.no_grad()
def eval_2d_from_dmap(obs_blur, ref_blur, ref_comp, dmaps, taus, thr=None, comp_min=60):
    dev = dmaps.device
    if isinstance(taus, (int, float)):
        masks = open3_b(dmaps > float(taus))
    else:
        t_t = torch.tensor(taus, device=dev, dtype=dmaps.dtype)[:, None, None]
        masks = open3_b(dmaps > t_t)
    dil = dilate_b(masks, 5)
    cd = {}
    for cid, name in COMPONENTS.items():
        if cid == 0:
            continue
        sel = ref_comp == cid
        e = int(sel.sum())
        f = int((sel & dil).sum())
        cd[name] = {"evaluated": e, "flagged": f, "fraction": f / max(1, e)}
    if thr is None:
        return masks, cd, {}
    empty2d = erode_b(ref_comp == 0, 5)
    obs_lum, ref_lum = _lum(obs_blur), _lum(ref_blur)
    out = {}
    for name, c in cd.items():
        c["changed"] = bool(c["fraction"] >= thr[name] and c["flagged"] >= comp_min)
        if not c["changed"]:
            continue
        sel = (ref_comp == IDS[name]) & dil
        n = int(sel.sum())
        if n == 0:
            continue
        van = int(((obs_lum[sel] < 0.035) & (ref_lum[sel] > 0.08)).sum())
        r = masks & dilate_b(sel, 21)
        new = int((r & empty2d).sum())
        raw = int(r.sum())
        v_share, new_frac = van / max(1, n), new / max(1, raw)
        out[name] = {
            "type": "geometric" if (v_share >= 0.4 or new_frac >= 0.10) else "appearance",
            "vanished_share": round(v_share, 3), "new_matter_fraction": round(new_frac, 3),
        }
    return masks, cd, out


def levels_from_passes(fracs_per_pass):
    return {
        n: max(3.0 * f, f + 0.02)
        for n, f in {n: max(p[n] for p in fracs_per_pass) for n in fracs_per_pass[0]}.items()
    }


def fast_metrics(pred: torch.Tensor, gt: torch.Tensor):
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    fp_rate = float((pred & ~gt).float().mean())
    iou = inter / union if union > 0 else 0.0
    rec = inter / max(1, int(gt.sum()))
    return iou, rec, fp_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/larissa_synth_v1")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default="audit")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--deltas", default="0,0.5,1,2,3,5,10,20,45")
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = LarissaSynth(args.data)
    S = data.meta["resolution"]
    base_path = Path(args.baseline) if args.baseline else Path(args.data) / "baseline_gaussians.pt"
    model = GaussianModel.from_state_dict(torch.load(base_path, weights_only=True), dev)
    comps = model.comp
    healthy = build_satellite(None, 68.0)

    def capture(scene, cam, gen):
        true = perturb(cam, 0.15, 0.01, gen)
        return add_sensor_noise(render_scene(scene, true, device=dev)["rgb"].cpu(), gen).to(dev), true

    deltas = [float(x) for x in args.deltas.split(",")]
    methods = [
        "3dgs_orig", "3dgs_k1_true", "3dgs_mv2", "3dgs_mv2_k1",
        "ref2d_s4", "warp2d_s4", "warp2d_s6", "warp2d_percam", "reflib_10",
    ]
    summary = []

    for delta in deltas:
        t_d = time.time()
        ref_cams, cams = cams_at(0.0, S), cams_at(delta, S)
        lib_cams = cams_at(round(delta / 10.0) * 10.0, S)
        with torch.no_grad():
            base_outs = [render(model, c) for c in cams]
        base_rgbs = torch.stack([o["rgb"] for o in base_outs])
        base_blur = _blur3_b(base_rgbs.clamp(0, 1)).permute(0, 2, 3, 1)
        geom_orig = prep_3dgs_geom(base_outs, S, S, use_floor=False)
        geom_flr = prep_3dgs_geom(base_outs, S, S, use_floor=True)

        comp0_l = [render_scene(healthy, c, device=dev)["comp"] for c in ref_cams]
        comp0 = torch.stack(comp0_l)
        comp_w = torch.stack([warp_to(c, a, b, nearest=True) for c, a, b in zip(comp0_l, ref_cams, cams)])
        comp_lib0 = [render_scene(healthy, c, device=dev)["comp"] for c in lib_cams]
        comp_lib = torch.stack([warp_to(c, a, b, nearest=True) for c, a, b in zip(comp_lib0, lib_cams, cams)])

        counts = {m: {s: 0 for s in FAULTS} for m in methods}
        ious = {m: {s: [] for s in TARGET} for m in methods}
        recs = {m: {s: [] for s in TARGET} for m in methods}
        fps = {m: [] for m in methods}
        taus_rec = {m: [] for m in methods}

        for seed in range(args.seeds):
            gen = torch.Generator().manual_seed(200_000 + int(round(delta * 1000)) * 100 + seed)
            refs0_l = [capture(healthy, c, gen)[0] for c in ref_cams]
            refs0 = torch.stack(refs0_l)
            refs_w = torch.stack([warp_to(r, a, b) for r, a, b in zip(refs0_l, ref_cams, cams)])
            gen_lib = torch.Generator().manual_seed(900_000 + int(round(delta * 1000)) * 100 + seed)
            refs_lib0 = [capture(healthy, c, gen_lib)[0] for c in lib_cams]
            refs_lib = torch.stack([warp_to(r, a, b) for r, a, b in zip(refs_lib0, lib_cams, cams)])

            refs0_b = _blur3_b(refs0).permute(0, 2, 3, 1)
            refs_w_b = _blur3_b(refs_w).permute(0, 2, 3, 1)
            refs_lib_b = _blur3_b(refs_lib).permute(0, 2, 3, 1)
            cal = [torch.stack([capture(healthy, c, gen)[0] for c in cams]) for _ in range(args.passes)]

            d_3dgs = [diff_map_batch(p, base_rgbs, shift=2) for p in cal]
            tau5 = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_3dgs]), 0.995))
            tau1 = max(0.04, exact_quantile(d_3dgs[0].flatten(), 0.995))

            thr_orig = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_orig, d, tau5, min_votes=1)[2].items()} for d in d_3dgs])
            thr_k1_t = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_orig, d_3dgs[0], tau1, min_votes=1)[2].items()}])
            thr_mv2 = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_flr, d, tau5, min_votes=2)[2].items()} for d in d_3dgs])
            thr_mv2_k1 = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom_flr, d_3dgs[0], tau1, min_votes=2)[2].items()}])

            d_r4 = [diff_map_batch(p, refs0, shift=4) for p in cal]
            t_r4 = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_r4]), 0.995))
            thr_r4 = levels_from_passes([{n: c["fraction"] for n, c in eval_2d_from_dmap(refs0_b, refs0_b, comp0, d, t_r4)[1].items()} for d in d_r4])

            d_w4 = [diff_map_batch(p, refs_w, shift=4) for p in cal]
            t_w4 = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_w4]), 0.995))
            thr_w4 = levels_from_passes([{n: c["fraction"] for n, c in eval_2d_from_dmap(refs_w_b, refs_w_b, comp_w, d, t_w4)[1].items()} for d in d_w4])

            d_w6 = [diff_map_batch(p, refs_w, shift=6) for p in cal]
            t_w6 = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_w6]), 0.995))
            thr_w6 = levels_from_passes([{n: c["fraction"] for n, c in eval_2d_from_dmap(refs_w_b, refs_w_b, comp_w, d, t_w6)[1].items()} for d in d_w6])

            d_w2 = [diff_map_batch(p, refs_w, shift=2) for p in cal]
            t_wpc = [max(0.04, exact_quantile(torch.cat([d[k].flatten() for d in d_w2]), 0.995)) for k in range(8)]
            thr_wpc = levels_from_passes([{n: c["fraction"] for n, c in eval_2d_from_dmap(refs_w_b, refs_w_b, comp_w, d, t_wpc)[1].items()} for d in d_w2])

            d_lib = [diff_map_batch(p, refs_lib, shift=2) for p in cal]
            t_lib = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_lib]), 0.995))
            thr_lib = levels_from_passes([{n: c["fraction"] for n, c in eval_2d_from_dmap(refs_lib_b, refs_lib_b, comp_lib, d, t_lib)[1].items()} for d in d_lib])

            for k_m, v_t in (("3dgs_orig", tau5), ("3dgs_k1_true", tau1), ("3dgs_mv2", tau5),
                             ("3dgs_mv2_k1", tau1), ("ref2d_s4", t_r4), ("warp2d_s4", t_w4),
                             ("warp2d_s6", t_w6), ("warp2d_percam", st.mean(t_wpc)), ("reflib_10", t_lib)):
                taus_rec[k_m].append(v_t)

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

                dm_3d = diff_map_batch(imgs, base_rgbs, shift=2)
                for mkey, geom_u, t_u, th_u, mv_u, tm_u in [
                    ("3dgs_orig", geom_orig, tau5, thr_orig, 1, False),
                    ("3dgs_k1_true", geom_orig, tau1, thr_k1_t, 1, False),
                    ("3dgs_mv2", geom_flr, tau5, thr_mv2, 2, True),
                    ("3dgs_mv2_k1", geom_flr, tau1, thr_mv2_k1, 2, True),
                ]:
                    masks, fl, cd = vote_3dgs_from_dmap(comps, geom_u, dm_3d, t_u, min_votes=mv_u, comp_thresholds=th_u)
                    cl = classify_3dgs_fast(comps, geom_u, obs_b, base_blur, masks, fl, cd, use_true_median=tm_u)
                    counts[mkey][name] += int(correct(verdict(cl), EXPECTED[name]))
                    iou, rec, fp = fast_metrics(masks, gts)
                    if name == "healthy_control":
                        fps[mkey].append(fp)
                    if name in TARGET:
                        ious[mkey][name].append(iou); recs[mkey][name].append(rec)

                for mkey, rf, rfb, rc, t_u, th_u, sh_u in [
                    ("ref2d_s4", refs0, refs0_b, comp0, t_r4, thr_r4, 4),
                    ("warp2d_s4", refs_w, refs_w_b, comp_w, t_w4, thr_w4, 4),
                    ("warp2d_s6", refs_w, refs_w_b, comp_w, t_w6, thr_w6, 6),
                    ("warp2d_percam", refs_w, refs_w_b, comp_w, t_wpc, thr_wpc, 2),
                    ("reflib_10", refs_lib, refs_lib_b, comp_lib, t_lib, thr_lib, 2),
                ]:
                    dm2 = diff_map_batch(imgs, rf, shift=sh_u)
                    masks, _, cl = eval_2d_from_dmap(obs_b, rfb, rc, dm2, t_u, th_u)
                    counts[mkey][name] += int(correct(verdict(cl), EXPECTED[name]))
                    iou, rec, fp = fast_metrics(masks, gts)
                    if name == "healthy_control":
                        fps[mkey].append(fp)
                    if name in TARGET:
                        ious[mkey][name].append(iou); recs[mkey][name].append(rec)

        print(f"delta {delta:g} ({time.time() - t_d:.1f}s)", flush=True)
        for m in methods:
            f_ok = sum(counts[m][s] for s in TARGET)
            summary.append({
                "delta": delta, "method": m, "tau_mean": round(st.mean(taus_rec[m]), 4),
                "faults": f_ok, "healthy": counts[m]["healthy_control"], "sun": counts[m]["sun_shift_control"],
                "by_scenario": counts[m],
                "iou": {s: round(st.mean(ious[m][s]), 4) for s in TARGET},
                "recall": {s: round(st.mean(recs[m][s]), 4) for s in TARGET},
                "healthy_fp_rate": round(st.mean(fps[m]), 5),
            })

    # Held-out faults & severity sweep
    cams0 = cams_at(0.0, S)
    with torch.no_grad():
        base_outs0 = [render(model, c) for c in cams0]
    base_rgbs0 = torch.stack([o["rgb"] for o in base_outs0])
    base_blur0 = _blur3_b(base_rgbs0.clamp(0, 1)).permute(0, 2, 3, 1)
    geom0_orig = prep_3dgs_geom(base_outs0, S, S, use_floor=False)
    geom0_flr = prep_3dgs_geom(base_outs0, S, S, use_floor=True)

    heldout_specs = [
        ("port_hinge_5deg", dict(fault="panel_hinge", hinge_deg=5.0), "GEOMETRIC", "solar_array_port"),
        ("port_hinge_10deg", dict(fault="panel_hinge", hinge_deg=10.0), "GEOMETRIC", "solar_array_port"),
        ("port_hinge_15deg", dict(fault="panel_hinge", hinge_deg=15.0), "GEOMETRIC", "solar_array_port"),
        ("port_hinge_22deg", dict(fault="panel_hinge", hinge_deg=22.0), "GEOMETRIC", "solar_array_port"),
        ("stbd_hinge_15deg", dict(fault="starboard_hinge", hinge_deg=15.0), "GEOMETRIC", "solar_array_starboard"),
        ("mli_1pct", dict(fault="mli_discoloration", patch_area_frac=0.01), "APPEARANCE", "bus"),
        ("mli_2pct", dict(fault="mli_discoloration", patch_area_frac=0.02), "APPEARANCE", "bus"),
        ("mli_3pct", dict(fault="mli_discoloration", patch_area_frac=0.03), "APPEARANCE", "bus"),
        ("mli_4.7pct", dict(fault="mli_discoloration", patch_area_frac=0.0472), "APPEARANCE", "bus"),
        ("thruster_missing", dict(fault="thruster_missing"), "GEOMETRIC", "thruster"),
        ("radiator_degraded", dict(fault="radiator_degraded"), "APPEARANCE", "bus"),
    ]
    cals = []
    for seed in range(10):
        gen = torch.Generator().manual_seed(500_000 + seed)
        cal = [torch.stack([capture(healthy, c, gen)[0] for c in cams0]) for _ in range(args.passes)]
        d_c = [diff_map_batch(p, base_rgbs0, shift=2) for p in cal]
        tau5 = max(0.04, exact_quantile(torch.cat([d.flatten() for d in d_c]), 0.995))
        thr_o = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom0_orig, d, tau5, min_votes=1)[2].items()} for d in d_c])
        thr_m = levels_from_passes([{n: c["fraction"] for n, c in vote_3dgs_from_dmap(comps, geom0_flr, d, tau5, min_votes=2)[2].items()} for d in d_c])
        cals.append((tau5, thr_o, thr_m))

    heldout_res = {}
    for label, kw, exp_type, exp_part in heldout_specs:
        sc = build_satellite(sun_azimuth_deg=68.0, **kw)
        ok_orig = ok_mv2 = det_orig = det_mv2 = 0
        for seed in range(10):
            tau5, thr_o, thr_m = cals[seed]
            gen = torch.Generator().manual_seed(600_000 + seed)
            imgs = torch.stack([capture(sc, c, gen)[0] for c in cams0])
            obs_b = _blur3_b(imgs).permute(0, 2, 3, 1)
            dm = diff_map_batch(imgs, base_rgbs0, shift=2)
            m_o, fl_o, cd_o = vote_3dgs_from_dmap(comps, geom0_orig, dm, tau5, min_votes=1, comp_thresholds=thr_o)
            c_o = classify_3dgs_fast(comps, geom0_orig, obs_b, base_blur0, m_o, fl_o, cd_o, use_true_median=False)
            v_o = verdict(c_o)
            det_orig += int(cd_o[exp_part]["changed"])
            ok_orig += int(v_o.startswith(exp_type) and exp_part in c_o)

            m_m, fl_m, cd_m = vote_3dgs_from_dmap(comps, geom0_flr, dm, tau5, min_votes=2, comp_thresholds=thr_m)
            c_m = classify_3dgs_fast(comps, geom0_flr, obs_b, base_blur0, m_m, fl_m, cd_m, use_true_median=True)
            v_m = verdict(c_m)
            det_mv2 += int(cd_m[exp_part]["changed"])
            ok_mv2 += int(v_m.startswith(exp_type) and exp_part in c_m)
        heldout_res[label] = {
            "expected": f"{exp_type}:{exp_part}",
            "orig_detected": det_orig, "orig_typed": ok_orig,
            "mv2_detected": det_mv2, "mv2_typed": ok_mv2,
            "last_orig_verdict": v_o, "last_mv2_verdict": v_m,
            "last_mv2_comp": cd_m[exp_part], "last_mv2_cls": c_m.get(exp_part),
        }

    out_path = out_dir / "audit_improvements_eval.json"
    out_path.write_text(json.dumps({"offsets": summary, "heldout": heldout_res, "seconds": round(time.time() - t_all, 1)}, indent=1))
    print(f"wrote {out_path} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
