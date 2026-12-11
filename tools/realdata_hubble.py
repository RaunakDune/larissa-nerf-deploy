"""Larissa's 2D comparison on real on-orbit photographs of the Hubble Space Telescope.

The photographs (NASA, public domain) were taken from the Space Shuttle during
servicing mission 3B (STS-109, March 2002) and 4 (STS-125, May 2009). Camera poses
are not published, so no 3D baseline can be built. This script tests only the
image-space part of Larissa: register a reference photo to a new photo with a
homography from SIFT matches, then apply the misregistration-tolerant difference map
and threshold rule of larissa.detect.

    python tools/realdata_hubble.py --dir ../speedplus/hubble --out results_real/hubble

Pairs:
  no change: two photos taken seconds apart before capture (same arrays)
  change:    before capture (flexible arrays, 2002) against after release or the
             2009 rendezvous (rigid arrays installed in 2002)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from larissa.detect import binary_open, difference_map  # noqa: E402

PAIRS = [
    ("no change", "s109e5026", "s109e5031"),
    ("no change", "s109e5011", "s109e5014"),
    ("no change", "s109e5014", "s109e5018"),
    ("change", "s109e5018", "S109E5873"),
    ("change", "s109e5014", "S109E5872"),
    ("change", "s109e5011", "s125e006669"),
]


def load(d, name, width):
    p = next(Path(d).glob(name + ".*"))
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    s = width / im.shape[1]
    return cv2.resize(im, (width, int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)


def register(ref, new):
    sift = cv2.SIFT_create(nfeatures=8000)
    g1, g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(new, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return None, 0, 0
    m = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 8:
        return None, len(good), 0
    p1 = np.float32([k1[a.queryIdx].pt for a in good])
    p2 = np.float32([k2[a.trainIdx].pt for a in good])
    H, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    return H, len(good), int(inl.sum()) if inl is not None else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1024)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, a, b in PAIRS:
        ref, new = load(args.dir, a, args.width), load(args.dir, b, args.width)
        H, n_match, n_inl = register(ref, new)
        row = {"kind": kind, "reference": a, "new": b, "matches": n_match, "inliers": n_inl}
        if H is None or n_inl < 15:
            row["registered"] = False
            rows.append(row)
            print(row, flush=True)
            continue
        h, w = new.shape[:2]
        warped = cv2.warpPerspective(ref, H, (w, h))
        valid = cv2.warpPerspective(np.ones(ref.shape[:2], np.uint8), H, (w, h)) > 0
        t = lambda x: torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)).float() / 255.0  # noqa: E731
        d = difference_map(t(new), t(warped))
        d[~torch.from_numpy(valid)] = 0
        # spacecraft region: pixels clearly brighter than the dark sky in either photo
        lum = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)  # noqa: E731
        obj = ((lum(new) > 60) | (lum(warped) > 60)) & valid
        row.update({"registered": True,
                    "inlier_share": n_inl / max(1, n_match),
                    "object_px": int(obj.sum()),
                    "median_d_object": float(d[torch.from_numpy(obj)].median()),
                    "share_object_above": {str(tau): float(binary_open(d > tau)[torch.from_numpy(obj)].float().mean())
                                           for tau in (0.04, 0.08, 0.16, 0.32)}})
        rows.append(row)
        print(row, flush=True)
        m = binary_open(d > 0.08).numpy()
        over = (new * 0.55).astype(np.uint8)
        over[m] = (0.35 * over[m] + 0.65 * np.array([40, 40, 255])).astype(np.uint8)
        cv2.imwrite(str(out / f"{kind.replace(' ', '_')}_{a}_vs_{b}.jpg"),
                    np.concatenate([warped, new, over], 1), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
