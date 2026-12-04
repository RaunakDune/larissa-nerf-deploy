"""Figure for the camera-offset comparison (Figure 3 of the paper).

    python tools/offset_figure.py audit/ablation_offsets.json paper_figures/fig_offsets.png
    python tools/offset_figure.py audit/ablation_offsets.json paper_figures/fig_offsets.png \
        --sh3 audit/sh3_offsets_eval.json
"""
import argparse
import json
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"]})
FAULTS = ("panel_hinge", "antenna_missing", "mli_discoloration")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ablation_json")
    ap.add_argument("out_png")
    ap.add_argument("--sh3", default=None, help="optional audit/sh3_offsets_eval.json for fixed SH-3 + min_votes=2 curve")
    args = ap.parse_args()

    R = json.load(open(args.ablation_json))
    runs = R["runs"]
    deltas = sorted({r["delta"] for r in runs})
    x = list(range(len(deltas)))

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.85), dpi=300)

    if args.sh3:
        S3 = json.load(open(args.sh3))
        sh3_by_d = {row["delta"]: row for row in S3["offsets"] if row["method"] == "sh3_mv2"}
        sh3_faults = [100.0 * sh3_by_d[d]["faults"] / 60.0 for d in deltas]
        sh3_recall = [st.mean(sh3_by_d[d]["recall"][s] for s in FAULTS) for d in deltas]
        kw_sh3 = dict(color="#1f63b8", marker="o", ls="-", lw=2.2, ms=6,
                      markeredgecolor="white", markeredgewidth=0.8,
                      label="3DGS (SH-3, min_votes=2)", clip_on=False, zorder=5)
        ax[0].plot(x, sh3_faults, **kw_sh3)
        ax[1].plot(x, sh3_recall, **kw_sh3)
        series = [("3dgs", "3DGS (SH-1, initial)", "#7aaee8", "D", ":"),
                  ("warp2d", "Reference image, warped", "#1baf7a", "^", "-."),
                  ("ref2d", "Reference image", "#eb6834", "s", "--")]
        ncol = 2
    else:
        series = [("3dgs", "3DGS baseline", "#2a78d6", "o", "-"),
                  ("warp2d", "Reference image, warped", "#1baf7a", "^", "-."),
                  ("ref2d", "Reference image", "#eb6834", "s", "--")]
        ncol = 3

    for key, label, col, mk, ls in series:
        faults, recall = [], []
        for d in deltas:
            rs = [r for r in runs if r["delta"] == d]
            faults.append(100 * sum(r[key][s]["correct"] for r in rs for s in FAULTS) / (len(rs) * len(FAULTS)))
            recall.append(st.mean(r[key][s]["recall"] for r in rs for s in FAULTS))
        kw = dict(color=col, marker=mk, ls=ls, lw=1.9, ms=5.5, markeredgecolor="white", markeredgewidth=0.8,
                  label=label, clip_on=False)
        ax[0].plot(x, faults, **kw)
        ax[1].plot(x, recall, **kw)

    for a, t, yl in ((ax[0], "(a) Faults correctly reported", "% of 60 fault passes"),
                     (ax[1], "(b) Changed pixels recalled", "Mean pixel recall")):
        a.set_title(t, fontsize=10, loc="left")
        a.set_xticks(x)
        a.set_xticklabels([f"{d:g}" for d in deltas])
        a.set_xlabel("Camera offset from reference pose (degrees)")
        a.set_ylabel(yl)
        a.grid(axis="y", color="#e3e3e0", lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax[0].set_ylim(0, 105)
    ax[1].set_ylim(0, 1.05)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=ncol, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=(0, 0.13 if args.sh3 else 0.09, 1, 1), w_pad=2.0)
    fig.savefig(args.out_png, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
