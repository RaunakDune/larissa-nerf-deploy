"""Antenna flag intermittency across 60 healthy passes at offsets 10, 5 and 0 degrees.

    python tools/offset_diag_healthy.py [--baseline data/larissa_synth_v1/baseline_gaussians.pt] [--device cuda:0]
"""
import argparse
import sys

import torch

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
from ablation_reference import cams_at
from larissa.detect import add_sensor_noise, detect
from larissa.gaussians import GaussianModel
from larissa.scene import build_satellite, perturb, render_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="data/larissa_synth_v1/baseline_gaussians.pt")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--min-votes", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device(args.device)
    model = GaussianModel.from_state_dict(torch.load(args.baseline, weights_only=True), dev)
    h = build_satellite(None, 68.0)
    for delta in (10.0, 5.0, 0.0):
        cams = cams_at(delta, 256)
        gen = torch.Generator().manual_seed(777 + int(delta))
        seq = []
        for _ in range(60):
            p = [add_sensor_noise(render_scene(h, perturb(c, 0.15, 0.01, gen), device=dev)["rgb"].cpu(), gen).to(dev) for c in cams]
            seq.append(detect(model, p, cams, 0.04, min_votes=args.min_votes).components["antenna"]["flagged"])
        print("delta", delta, "antenna flagged over 60 healthy passes:", seq, "zero share", sum(s == 0 for s in seq) / 60, flush=True)


if __name__ == "__main__":
    main()
