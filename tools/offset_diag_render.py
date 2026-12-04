"""Per-camera, per-component and per-material rendering error of the 3DGS baseline across offsets.

    python tools/offset_diag_render.py [--baseline data/larissa_synth_v1/baseline_gaussians.pt]
                                       [--specular-scale 1.0] [--device cuda:0]
"""
import argparse
import sys

import torch

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
from ablation_reference import cams_at
from larissa.detect import difference_map
from larissa.gaussians import GaussianModel, render
from larissa.scene import COMPONENTS, MATERIAL_IDS, build_satellite, render_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data/larissa_synth_v1/baseline_gaussians.pt")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--specular-scale", type=float, default=1.0,
                    help="scale Blinn-Phong specular term (0.0 disables specular for causal ablation)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    model = GaussianModel.from_state_dict(torch.load(args.baseline, weights_only=True), dev)
    h = build_satellite(None, 68.0)
    id_to_mat = {v: k for k, v in MATERIAL_IDS.items()}
    for delta in (0, 5, 10, 20, 45):
        comp_hi, comp_n, mat_hi, mat_n, percam = {}, {}, {}, {}, []
        for c in cams_at(delta, 256):
            tr = render_scene(h, c, device=dev, specular_scale=args.specular_scale)
            with torch.no_grad():
                d = difference_map(tr["rgb"], render(model, c)["rgb"].clamp(0, 1))
            hi = d > 0.04
            percam.append(round(100 * float((hi & (tr["comp"] > 0)).sum()) / max(1, int((tr["comp"] > 0).sum())), 1))
            for cid, name in COMPONENTS.items():
                if cid:
                    s = tr["comp"] == cid
                    comp_n[name] = comp_n.get(name, 0) + int(s.sum())
                    comp_hi[name] = comp_hi.get(name, 0) + int((s & hi).sum())
            for mid in tr["material"].unique().tolist():
                if mid > 0:
                    s = tr["material"] == mid
                    mat_n[mid] = mat_n.get(mid, 0) + int(s.sum())
                    mat_hi[mid] = mat_hi.get(mid, 0) + int((s & hi).sum())
        print("delta", delta, "per camera %", percam)
        print("  by component %", {n: round(100 * comp_hi[n] / max(1, comp_n[n]), 1) for n in comp_n})
        print("  by material %", {id_to_mat.get(m, str(m)): round(100 * mat_hi[m] / mat_n[m], 1) for m in mat_n})


if __name__ == "__main__":
    main()
