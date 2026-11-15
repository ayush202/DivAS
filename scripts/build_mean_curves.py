#!/usr/bin/env python3
"""
Average each scene's per-run iou_curve.csv into one mean curve table.

Mean at view k is taken over whichever runs still have view k (no
carry-forward), per the agreed convention, so nRuns shows where the
average thins out.

Runs without a timing log (no anchorClicks) are excluded -- currently
only garden 20260920-230750.

Writes <ckptRoot>/<object>_mean_curve.csv, one level above the run
folders.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_curve_sweep import CONFIG, ckptRoot, findRuns  # noqa: E402

FIELDS = ["viewIdx", "meanIoU", "stdIoU", "meanTotalClicks",
          "meanPosClicks", "meanNegClicks", "nRuns"]


def meanStd(vals):
    n = len(vals)
    m = sum(vals) / n
    sd = (sum((x - m) ** 2 for x in vals) / n) ** 0.5
    return m, sd


def main():
    summary = []
    for obj, cfg in CONFIG.items():
        byView = defaultdict(list)
        used = 0
        for runDir in findRuns(cfg):
            csvPath = os.path.join(runDir, "iou_curve.csv")
            if not os.path.exists(csvPath):
                continue
            rows = list(csv.DictReader(open(csvPath)))
            if not rows or any(r["totalClicks"] == "" for r in rows):
                print(f"  skip {obj}/{os.path.basename(runDir)} "
                      f"(no anchorClicks -> not a counted run)")
                continue
            used += 1
            for r in rows:
                byView[int(r["viewIdx"])].append(r)

        if not byView:
            print(f"  {obj}: no usable runs")
            continue

        out = []
        for v in sorted(byView):
            rs = byView[v]
            mI, sI = meanStd([float(r["meanIoU"]) for r in rs])
            mT, _ = meanStd([float(r["totalClicks"]) for r in rs])
            mP, _ = meanStd([float(r["posUser"]) for r in rs])
            mN, _ = meanStd([float(r["negUser"]) for r in rs])
            out.append({
                "viewIdx": v,
                "meanIoU": f"{mI:.6f}", "stdIoU": f"{sI:.6f}",
                "meanTotalClicks": f"{mT:.2f}",
                "meanPosClicks": f"{mP:.2f}",
                "meanNegClicks": f"{mN:.2f}",
                "nRuns": len(rs),
            })

        outPath = os.path.join(ckptRoot(cfg), f"{obj}_mean_curve.csv")
        with open(outPath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(out)
        last = out[-1]
        summary.append((cfg["ds"], obj, used, len(out),
                        last["meanIoU"], last["meanTotalClicks"]))
        print(f"  {obj:20s} runs={used} views={len(out):>3} "
              f"finalIoU={last['meanIoU']} clicks={last['meanTotalClicks']}")

    print()
    print(f"{'dataset':<14}{'object':<20}{'runs':>5}{'views':>7}"
          f"{'final mean IoU':>16}{'final clicks':>14}")
    for ds, obj, runs, nv, iou, clk in sorted(summary):
        print(f"{ds:<14}{obj:<20}{runs:>5}{nv:>7}{iou:>16}{clk:>14}")


if __name__ == "__main__":
    main()
