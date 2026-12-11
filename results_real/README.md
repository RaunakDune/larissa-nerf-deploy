# Larissa on real photographs

Two tests of the detector on real camera images, run on joshi on 11 December 2026.
Scripts are in `tools/`; the numbers below come from the JSON files in this folder.

## 1. SPEED+ hardware-in-the-loop photos

Scripts: `tools/realdata_speedplus.py`, `tools/realdata_separability.py`, `tools/remote_zip.py`.

SPEED+ (Park et al. 2021, Stanford SLAB and ESA, CC BY-NC-SA 4.0,
doi:10.25740/wv398fc4383) contains real photographs of a half-scale Tango spacecraft
mockup with exact camera poses. A robot arm turns the mockup to a random orientation
for every photo while the lamp (sunlamp domain) or the lightboxes (lightbox domain)
stay fixed, so the lighting on the mockup differs from photo to photo. Only the needed
files were fetched from the 17 GB archive with `tools/remote_zip.py` (all 2,791 sunlamp
photos and every fifth lightbox photo, 1,200). The photos, the trained baselines and
any images derived from them are not redistributed here because of the dataset's
non-commercial licence.

A 3DGS baseline (degree-3 colour, random initialization in a 1.2 m box, 6000 steps at
480 × 300 px after undistortion) was trained on every second photo and tested on unseen
photos of the same, unchanged mockup. Each photo gets one exposure gain, and the render
is composited over the photo's own background level, estimated from its border. The
rendered geometry lines up with the photos; the lighting does not.

| | Lightbox | Sunlamp | Synthetic study, for comparison |
|---|---|---|---|
| Photos used (train / unseen), range under 8 m | 462 / 462 | 600 / 1,577 | 96 / 8 per pass |
| PSNR on unseen photos | 23.0 dB | 21.5 dB | 39.3 dB |
| Spacecraft pixels with d > 0.04 on the unchanged mockup | 58% | 77% | about 0.5% |
| Calibrated threshold τ | 0.56 | 0.35 | 0.040 |
| False alarms in 30 healthy groups of 8 photos | 1 | 1 | |
| Painted patch (50% darker, about 4% of the model) detected | 0 of 30 (the one alarm is the same group as the false alarm) | 1 of 30 outside the false-alarm group | |

Threshold-free check on spacecraft pixels only: the probability that a patch pixel
scores higher than an unchanged spacecraft pixel (AUC; 0.5 is chance).

| Patch brightness | Lightbox AUC | Sunlamp AUC |
|---|---|---|
| 50% | 0.59 | 0.61 |
| 25% | 0.66 | 0.72 |
| 0% (black) | 0.73 | 0.82 |

A threshold set on spacecraft pixels alone (99.5th percentile of the unchanged
mockup) is 0.86 for lightbox and 0.60 for sunlamp, and marks none of the patch. At
τ = 0.04 the patch is marked (63% to 97% of its pixels), but so are 49% (lightbox) and
65% (sunlamp) of the unchanged spacecraft pixels.

An earlier run fitted a free per-photo offset as well as a gain; on the lightbox photos
training used the offset to explain each photo and pruned 98% of the Gaussians. That
run was discarded and both domains were rerun with the scheme above.

## 2. Hubble Space Telescope photographs, STS-109 (2002) and STS-125 (2009)

Script: `tools/realdata_hubble.py`.

NASA photographs (public domain) taken from the Space Shuttle. The 2002 servicing
mission replaced Hubble's flexible solar arrays with rigid ones, a real geometric
change. Camera poses are not published, so no 3D baseline can be built; only Larissa's
image comparison was tested, after aligning each pair with a homography from SIFT
matches.

- Two photo pairs with no change, taken seconds apart: 79% and 90% of the spacecraft
  pixels were marked at τ = 0.04 (61% and 84% at 0.08). The arrays shift against the
  body between the two viewpoints (parallax), and the lens flare differs.
- Before/after pairs: no reliable alignment was possible (5 to 7 consistent matches),
  or the alignment was a false match between two unrelated close-ups
  (`change_s109e5018_vs_S109E5873.jpg`), so its marked share means nothing.

## Reading

On these real photographs the baseline's own error under changing light is larger
than a moderate appearance fault, so the detector either marks most of the spacecraft
or, once calibrated, marks almost nothing. This is the illumination limitation stated
in the paper, measured on real images. It does not test the method under constant
lighting, which SPEED+ does not provide; a real inspection camera that revisits the
same Sun geometry, or a baseline that models lighting, is needed for that.
