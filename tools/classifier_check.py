"""Re-run detection and classification on the fault scenarios with a saved baseline.

Usage: python tools/classifier_check.py [--baseline data/larissa_synth_v1/baseline_gaussians.pt] [--device cuda:0]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from larissa.detect import (add_sensor_noise, calibrate_components, calibrate_threshold,  # noqa: E402
                            classify_components, detect, verdict)
from larissa.gaussians import GaussianModel  # noqa: E402
from larissa.scene import build_satellite, fibonacci_cameras, inspection_cameras, perturb, render_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data/larissa_synth_v1/baseline_gaussians.pt")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    dev = torch.device(args.device)
    S = 256
    m = GaussianModel.from_state_dict(torch.load(args.baseline, weights_only=True), dev)
    g = torch.Generator().manual_seed(args.seed)
    ic = inspection_cameras(S, S)
    hold = fibonacci_cameras(108, 9.0, S, S)[::9]

    def imgs(sc, cams):
        return [add_sensor_noise(render_scene(sc, perturb(c, 0.15, 0.01, g), device=dev)["rgb"].cpu(), g).to(dev)
                for c in cams]

    hi = imgs(build_satellite(None), hold)
    tau = calibrate_threshold(m, hi, hold)
    thr = calibrate_components(m, hi, hold, tau)
    for name, f, az in [("healthy", None, 68.0), ("mli", "mli_discoloration", 68.0), ("hinge", "panel_hinge", 68.0),
                        ("antenna", "antenna_missing", 68.0), ("sun", None, 98.0)]:
        im = imgs(build_satellite(f, az), ic)
        d = detect(m, im, ic, tau, comp_thresholds=thr)
        cl = classify_components(m, im, ic, d, log=lambda *a: None)
        print(name, "tau %.3f" % tau, {k: (v["fraction"], round(thr[k], 3)) for k, v in d.components.items() if v["flagged"] > 30})
        print("   ", verdict(cl),
              {k: (v["type"][:3], v["vanished_share"], v["inconsistent_share"], v["new_matter_fraction"], v["gaussians_tested"])
               for k, v in cl.items()}, flush=True)


if __name__ == "__main__":
    main()
