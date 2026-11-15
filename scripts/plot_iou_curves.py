#!/usr/bin/env python3
"""
Plot the 4 IoU curves requested for fdGP Requested change critical 1:

  "I would also report variation across multiple interaction traces...
   An IoU-versus-click or IoU-versus-processed-view curve would be
   considerably more informative than a single final IoU."

One line per scene (mean over that scene's 3 blinded trials), one
figure per (dataset, x-axis) combination -> 4 PNGs:

  iou_vs_views_llff.png       iou_vs_clicks_llff.png
  iou_vs_views_mip360.png     iou_vs_clicks_mip360.png

Saved to torch-ngp/DivAS_GS_TMLR/reviews/response_data/, filenames
carry the dataset name as requested.

Reads only the *_mean_curve.csv files build_mean_curves.py already
produced -- no new computation, just plotting.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_curve_sweep import CONFIG, ckptRoot  # noqa: E402

OUT_DIR = "/media/HDD/ayushp/3D_Segmentation/torch-ngp/DivAS_GS_TMLR/reviews/response_data"

DISPLAY_NAME = {
    "garden_with_vase": "Garden (with vase)", "garden": "Garden (no vase)",
    "counter_flowerpot": "Counter (flowerpot)", "room_chair": "Room (chair)",
    "horns_center": "Horns (center)", "horns_left": "Horns (left)",
    "bonsai": "Bonsai", "kitchen": "Kitchen",
    "fern": "Fern", "flower": "Flower", "fortress": "Fortress",
    "leaves": "Leaves", "orchids": "Orchids", "trex": "Trex",
}

LLFF_ORDER = ["fern", "flower", "fortress", "horns_center", "horns_left",
              "leaves", "orchids", "trex"]
MIP360_ORDER = ["bonsai", "garden", "garden_with_vase", "kitchen",
                "counter_flowerpot", "room_chair"]

# distinct, colorblind-safe-ish qualitative palette (Tableau 10 order),
# assigned by object so a scene keeps the same color across all 4 plots
PALETTE = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
           "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"]


def loadCurve(obj):
    cfg = CONFIG[obj]
    path = os.path.join(ckptRoot(cfg), f"{obj}_mean_curve.csv")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def plotOne(objOrder, xKey, xLabel, yLabel, title, outPath, colorMap):
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)

    for obj in objOrder:
        rows = loadCurve(obj)
        if not rows:
            print(f"  WARNING: no curve for {obj}, skipped")
            continue
        xs = [float(r[xKey]) for r in rows]
        ys = [float(r["meanIoU"]) for r in rows]
        nRuns = [int(r["nRuns"]) for r in rows]

        color = colorMap[obj]
        ax.plot(xs, ys, "-o", color=color, linewidth=1.8, markersize=4,
                label=DISPLAY_NAME[obj])

        # mark points averaged over fewer than 3 trials (thinning tail)
        thin = [(x, y) for x, y, n in zip(xs, ys, nRuns) if n < 3]
        if thin:
            tx, ty = zip(*thin)
            ax.plot(tx, ty, "o", color=color, markersize=7,
                    markerfacecolor="none", markeredgewidth=1.5)

    ax.set_xlabel(xLabel, fontsize=11)
    ax.set_ylabel(yLabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9,
              ncol=2 if len(objOrder) > 6 else 1)

    fig.tight_layout()
    fig.savefig(outPath, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {outPath}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    llffColors = {o: PALETTE[i] for i, o in enumerate(LLFF_ORDER)}
    mipColors = {o: PALETTE[i] for i, o in enumerate(MIP360_ORDER)}

    print("LLFF dataset:")
    plotOne(LLFF_ORDER, "viewIdx", "Number of processed centroid views",
            "IoU", "IoU vs. processed views -- LLFF (NVOS, single-view IoU)",
            os.path.join(OUT_DIR, "iou_vs_views_llff.png"), llffColors)
    plotOne(LLFF_ORDER, "meanTotalClicks", "Number of clicks (anchor + positive + negative)",
            "IoU", "IoU vs. clicks -- LLFF (NVOS, single-view IoU)",
            os.path.join(OUT_DIR, "iou_vs_clicks_llff.png"), llffColors)

    print("Mip-NeRF 360 dataset:")
    plotOne(MIP360_ORDER, "viewIdx", "Number of processed centroid views",
            "mIoU", "mIoU vs. processed views -- Mip-NeRF 360",
            os.path.join(OUT_DIR, "iou_vs_views_mip360.png"), mipColors)
    plotOne(MIP360_ORDER, "meanTotalClicks", "Number of clicks (anchor + positive + negative)",
            "mIoU", "mIoU vs. clicks -- Mip-NeRF 360",
            os.path.join(OUT_DIR, "iou_vs_clicks_mip360.png"), mipColors)


if __name__ == "__main__":
    main()
