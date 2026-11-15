#!/usr/bin/env python3
"""
Score every intermediate checkpoint of every counted interaction run,
and build the per-run / per-scene curve and timing tables.

Run from the torch-ngp root:
    python3 scripts/run_curve_sweep.py                 # full sweep
    python3 scripts/run_curve_sweep.py --dry-run       # 2 objects only
    python3 scripts/run_curve_sweep.py --objects fern bonsai
    python3 scripts/run_curve_sweep.py --timing-only   # no GPU, tables only

Per checkpoint it renders masks with evaluation.py, scores them with
evaluate_multiview.py, extracts Mean IoU, and appends a row -- in that
order, so the IoU is captured before the next checkpoint overwrites
<workspace>/results/.

Resumable: rows already present in iou_curve.csv are skipped.
Fail-fast: if a scene's first checkpoint fails, that scene is aborted
rather than producing a file full of broken rows.
"""
import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import torch
from PIL import Image

ROOT = "/media/HDD/ayushp/3D_Segmentation"
OUT = os.path.join(ROOT, "2d-gaussian-splatting/output")
NVOS = os.path.join(ROOT, "datasets/nvos-data/llff/masks")
EVAL_MASKS = os.path.join(ROOT, "datasets/360_scenes/eval_masks")
LLFF_DATA = os.path.join(ROOT, "datasets/nerf_llff_data")
M360_DATA = os.path.join(ROOT, "datasets/360_scenes")

EVALUATION_PY = "files/code_files/evaluation.py"
EVALUATE_MULTIVIEW_PY = "files/code_files/evaluate_multiview.py"
MASK_THRESHOLD = "0.1"
TMP_SEG = "_tmp_seg_eval.pt"

# object -> config.  H/W are the GT mask dimensions (confirmed by
# traversing the GT files), so evaluate_multiview never resizes.
CONFIG = {
    # ---- LLFF (single NVOS target view per scene -> IoU) ----
    "fern":         dict(ds="LLFF", data=f"{LLFF_DATA}/fern_undistorted",
                         ws=f"{OUT}/llff/fern",     H=2988, W=3985,
                         gt=f"{NVOS}/fern",         ckpt_sub=""),
    "flower":       dict(ds="LLFF", data=f"{LLFF_DATA}/flower_undistorted",
                         ws=f"{OUT}/llff/flower",   H=2986, W=3982,
                         gt=f"{NVOS}/flower",       ckpt_sub=""),
    "fortress":     dict(ds="LLFF", data=f"{LLFF_DATA}/fortress_undistorted",
                         ws=f"{OUT}/llff/fortress", H=3010, W=4014,
                         gt=f"{NVOS}/fortress",     ckpt_sub=""),
    "horns_center": dict(ds="LLFF", data=f"{LLFF_DATA}/horns_undistorted",
                         ws=f"{OUT}/llff/horns",    H=3002, W=4003,
                         gt=f"{NVOS}/horns_center", ckpt_sub="horns_center"),
    "horns_left":   dict(ds="LLFF", data=f"{LLFF_DATA}/horns_undistorted",
                         ws=f"{OUT}/llff/horns",    H=3002, W=4003,
                         gt=f"{NVOS}/horns_left",   ckpt_sub="horns_left"),
    "leaves":       dict(ds="LLFF", data=f"{LLFF_DATA}/leaves_undistorted",
                         ws=f"{OUT}/llff/leaves",   H=2965, W=3954,
                         gt=f"{NVOS}/leaves",       ckpt_sub=""),
    "orchids":      dict(ds="LLFF", data=f"{LLFF_DATA}/orchids_undistorted",
                         ws=f"{OUT}/llff/orchids",  H=2961, W=3949,
                         gt=f"{NVOS}/orchids",      ckpt_sub=""),
    "trex":         dict(ds="LLFF", data=f"{LLFF_DATA}/trex_undistorted",
                         ws=f"{OUT}/llff/trex",     H=3001, W=4002,
                         gt=f"{NVOS}/trex",         ckpt_sub=""),
    # ---- Mip-NeRF 360 (16-20 GT views -> mIoU) ----
    "bonsai":            dict(ds="Mip-NeRF 360", data=f"{M360_DATA}/bonsai",
                              ws=f"{OUT}/360_scenes/bonsai", H=2078, W=3118,
                              gt=f"{EVAL_MASKS}/bonsai/vase", ckpt_sub=""),
    "garden":            dict(ds="Mip-NeRF 360", data=f"{M360_DATA}/garden",
                              ws=f"{OUT}/360_scenes/garden", H=3361, W=5187,
                              gt=f"{EVAL_MASKS}/garden/table_without_vase",
                              ckpt_sub=""),
    "garden_with_vase":  dict(ds="Mip-NeRF 360", data=f"{M360_DATA}/garden",
                              ws=f"{OUT}/360_scenes/garden_with_vase",
                              H=3361, W=5187,
                              gt=f"{EVAL_MASKS}/garden/table_with_vase",
                              ckpt_sub=""),
    "kitchen":           dict(ds="Mip-NeRF 360", data=f"{M360_DATA}/kitchen",
                              ws=f"{OUT}/360_scenes/kitchen", H=2078, W=3115,
                              gt=f"{EVAL_MASKS}/kitchen/lego", ckpt_sub=""),
    "counter_flowerpot": dict(ds="Mip-NeRF 360", data=f"{M360_DATA}/counter",
                              ws=f"{OUT}/360_scenes/counter_flowerpot",
                              H=2076, W=3115,
                              gt=f"{EVAL_MASKS}/counter/flowerpot",
                              ckpt_sub=""),
    "room_chair":        dict(ds="Mip-NeRF 360", data=f"{M360_DATA}/room",
                              ws=f"{OUT}/360_scenes/room_chair",
                              H=2075, W=3114,
                              gt=f"{EVAL_MASKS}/room/chair", ckpt_sub=""),
}

CURVE_FIELDS = ["viewIdx", "meanIoU", "posUser", "negUser", "anchorClicks",
                "totalClicks", "posProj", "negProj", "nSegmented",
                "checkpoint"]

TIMING_COMPONENTS = ["render", "depth_weight", "fusion_bundle",
                     "voxel_to_surfel", "sam_preview", "sam_final",
                     "clickToFeedback", "humanInteraction"]


# ----------------------------------------------------------------- utils
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def subEnv():
    """evaluation.py does `from files.utils import *`, so the torch-ngp
    root must be importable. Python only puts the script's own dir on
    sys.path, not the cwd, so pass it explicitly."""
    env = os.environ.copy()
    here = os.path.abspath(os.getcwd())
    env["PYTHONPATH"] = here + os.pathsep + env.get("PYTHONPATH", "")
    return env


def ckptRoot(cfg):
    base = os.path.join(cfg["ws"], "intermediate_checkpoints")
    return os.path.join(base, cfg["ckpt_sub"]) if cfg["ckpt_sub"] else base


def findRuns(cfg):
    """Run folders holding obj*_view*.pt, sorted by runId."""
    root = ckptRoot(cfg)
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "obj*_view*.pt")):
            runs.append(d)
    return runs


def findTimingLogs(cfg):
    """All timing logs for this object, deduped, preferring the
    subfolder copy when a top-level duplicate exists."""
    searchRoot = cfg["ws"]
    if cfg["ckpt_sub"]:
        # horns: logs live in <ws>/<obj>_timing_logs/
        cand = os.path.join(searchRoot, f"{cfg['ckpt_sub']}_timing_logs")
        if os.path.isdir(cand):
            searchRoot = cand
    logs = []
    for r, _, fs in os.walk(searchRoot):
        for f in fs:
            if f.startswith("_divas_timing_") and f.endswith(".log"):
                logs.append(os.path.join(r, f))
    return logs


def convertCheckpoint(ckptPath, tmpPath):
    """Rebuild global_segmented_mask in the shape evaluation.py reads."""
    ck = torch.load(ckptPath, map_location="cpu", weights_only=False)
    if ck.get("backbone") != "2dgs":
        raise ValueError(f"{os.path.basename(ckptPath)} backbone="
                         f"{ck.get('backbone')}, expected 2dgs")
    nTotal = int(ck["nTotal"])
    mask = torch.zeros(nTotal, dtype=torch.float32)
    idx = ck["segGaussianIdx"].long()
    if idx.numel():
        mask[idx] = 1.0
    torch.save({
        "global_segmented_mask": mask
    }, tmpPath)
    return ck


def parseMeanIoU(text):
    m = re.search(r"Mean IoU:\s+([0-9.]+)", text)
    return float(m.group(1)) if m else None


def checkMaskDims(resultsDir, expectH, expectW):
    """Assert rendered masks match GT dims, so scoring never resizes."""
    fs = sorted(glob.glob(os.path.join(resultsDir, "*_mask.png")))
    if not fs:
        return "no *_mask.png produced"
    with Image.open(fs[0]) as im:
        w, h = im.size
    if (h, w) != (expectH, expectW):
        return (f"rendered {w}x{h} (WxH) but GT is {expectW}x{expectH}; "
                f"evaluate_multiview would resize")
    return None


def loadDoneRows(csvPath):
    if not os.path.exists(csvPath):
        return {}
    done = {}
    with open(csvPath) as f:
        for row in csv.DictReader(f):
            done[row["checkpoint"]] = row
    return done


# ------------------------------------------------------- timing tables
def parseTimingForObject(cfg):
    """runId -> {viewIdx -> {component -> ms}} plus run-level extras."""
    perRun = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    runMeta = defaultdict(dict)
    for logPath in findTimingLogs(cfg):
        for line in open(logPath):
            if line.startswith("[TIMING]"):
                rid = re.search(r"runId=(\S+)", line)
                v = re.search(r"view=(-?\d+)", line)
                c = re.search(r"component=(\S+)", line)
                dt = re.search(r"dt_ms=([0-9.]+)", line)
                if not (rid and v and c and dt):
                    continue
                perRun[rid.group(1)][int(v.group(1))][c.group(1)] += float(dt.group(1))
            elif line.startswith("[TIMING-SUMMARY]") and "nAnchorClicks=" in line:
                rid = re.search(r"runId=(\S+)", line)
                if not rid:
                    continue
                d = dict(re.findall(r"(\w+)=(\S+)", line))
                runMeta[rid.group(1)] = d
    return perRun, runMeta


def writeTimingTables(objName, cfg):
    perRun, runMeta = parseTimingForObject(cfg)
    runDirs = {os.path.basename(d): d for d in findRuns(cfg)}
    written = []

    for runId, views in sorted(perRun.items()):
        if runId not in runDirs:
            continue  # orphan run with no checkpoints
        meta = runMeta.get(runId, {})
        rows = []
        # view -1 is real work: the initial view's render plus any SAM
        # previews before the first commit. Keep it as a PRE row so the
        # TOTAL is complete. Setup components are excluded here and
        # reported separately in the prep columns.
        # Note: _view_idx advances at commit, so a sam_preview logged
        # under view k happened in the human window preceding commit
        # k+1. Rows are left as measured rather than shifted.
        setupKeys = {"setup_sam_init", "setup_voxel_grid",
                     "setup_fibonacci_anchors", "setup_wall_parallel",
                     "setup_wall_serial_eq", "_marker_hp_snapshot",
                     "ckptDump", "slider_resegment"}
        nCommitted = len([k for k in views if k >= 0])
        for v in sorted(views):
            d = {k: val for k, val in views[v].items() if k not in setupKeys}
            if v < 0 and not d:
                continue
            pipeline = sum(d.get(c, 0.0) for c in
                           ("render", "depth_weight", "fusion_bundle",
                            "voxel_to_surfel"))
            samTotal = d.get("sam_preview", 0.0) + d.get("sam_final", 0.0)
            rows.append({
                "viewIdx": "PRE" if v < 0 else v,
                "render_ms": f"{d.get('render', 0.0):.3f}",
                "depthWeight_ms": f"{d.get('depth_weight', 0.0):.3f}",
                "fusionBundle_ms": f"{d.get('fusion_bundle', 0.0):.3f}",
                "voxelToSurfel_ms": f"{d.get('voxel_to_surfel', 0.0):.3f}",
                "pipeline_ms": f"{pipeline:.3f}",
                "samPreview_ms": f"{d.get('sam_preview', 0.0):.3f}",
                "samFinal_ms": f"{d.get('sam_final', 0.0):.3f}",
                "samTotal_ms": f"{samTotal:.3f}",
                "gpuTotal_ms": f"{pipeline + samTotal:.3f}",
                "clickToFeedback_ms": f"{d.get('clickToFeedback', 0.0):.3f}",
                "renderWait_ms": f"{d.get('renderWait', 0.0):.3f}",
                "humanInteraction_ms": f"{d.get('humanInteraction', 0.0):.3f}",
                "prepWall_s": "", "prepSamInit_s": "",
                "prepVoxelGrid_s": "", "prepAnchors_s": "",
                "instrumentation_ms": "",
            })
        if not rows:
            continue

        def col(name):
            return sum(float(r[name]) for r in rows)

        # MEAN is per committed view, so the PRE row does not inflate
        # the denominator.
        nV = max(nCommitted, 1)
        totals = {"viewIdx": "TOTAL"}
        means = {"viewIdx": f"MEAN (n={nV} views)"}
        for k in rows[0]:
            if k == "viewIdx" or k.startswith("prep") or k == "instrumentation_ms":
                continue
            s = col(k)
            totals[k] = f"{s:.3f}"
            means[k] = f"{s / nV:.3f}"

        def g(key, scale=1.0):
            try:
                return f"{float(meta.get(key, 0.0)) * scale:.3f}"
            except (TypeError, ValueError):
                return ""

        totals["prepWall_s"] = g("sum_setup_wall_parallel_ms", 1e-3)
        totals["prepSamInit_s"] = g("sum_setup_sam_init_ms", 1e-3)
        totals["prepVoxelGrid_s"] = g("sum_setup_voxel_grid_ms", 1e-3)
        totals["prepAnchors_s"] = g("sum_setup_fibonacci_anchors_ms", 1e-3)
        totals["instrumentation_ms"] = g("sum_instrumentation_ms")
        for k in ("prepWall_s", "prepSamInit_s", "prepVoxelGrid_s",
                  "prepAnchors_s", "instrumentation_ms"):
            means[k] = ""

        rows.append(totals)
        rows.append(means)

        outPath = os.path.join(runDirs[runId], "timing_breakdown.csv")
        with open(outPath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        written.append((runId, outPath, totals))

    # ---- per-scene mean timing, one level above the run folders ----
    if written:
        outPath = os.path.join(ckptRoot(cfg), f"{objName}_mean_timing.csv")
        numeric = [k for k in written[0][2]
                   if k != "viewIdx" and written[0][2].get(k) not in ("",)]
        rows = []
        for i, (runId, _, tot) in enumerate(written, 1):
            r = {"row": f"Trial {i}", "runId": runId}
            r.update({k: tot.get(k, "") for k in numeric})
            rows.append(r)

        def ms(vals):
            vals = [float(v) for v in vals if v not in ("", None)]
            if not vals:
                return "", ""
            m = sum(vals) / len(vals)
            sd = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5
            return m, sd

        meanRow = {"row": f"Mean +/- Std (n={len(written)})", "runId": ""}
        for k in numeric:
            m, sd = ms([r.get(k, "") for r in rows])
            meanRow[k] = f"{m:.3f} +/- {sd:.3f}" if m != "" else ""
        rows.append(meanRow)

        with open(outPath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["row", "runId"] + numeric)
            w.writeheader()
            w.writerows(rows)
        log(f"    timing tables: {len(written)} runs -> "
            f"{os.path.basename(outPath)}")


# --------------------------------------------------------- curve sweep
def sweepObject(objName, cfg, args):
    log(f"=== {objName} [{cfg['ds']}] ===")
    if not os.path.isdir(cfg["gt"]):
        log(f"    ABORT: GT dir missing: {cfg['gt']}")
        return False
    runs = findRuns(cfg)
    if not runs:
        log(f"    ABORT: no run folders under {ckptRoot(cfg)}")
        return False

    resultsDir = os.path.join(cfg["ws"], "results")
    tmpPath = os.path.join(ckptRoot(cfg), TMP_SEG)
    okAll = True

    for runDir in runs:
        runId = os.path.basename(runDir)
        ckpts = sorted(glob.glob(os.path.join(runDir, "obj*_view*.pt")))
        csvPath = os.path.join(runDir, "iou_curve.csv")
        done = {} if getattr(args, "force", False) else loadDoneRows(csvPath)
        todo = [c for c in ckpts if os.path.basename(c) not in done]
        log(f"  {runId}: {len(ckpts)} checkpoints, {len(todo)} to score")
        if not todo:
            continue

        rows = list(done.values())
        firstOfRun = True
        try:
            for ckptPath in todo:
                name = os.path.basename(ckptPath)
                ck = convertCheckpoint(ckptPath, tmpPath)

                r = subprocess.run(
                    [sys.executable, EVALUATION_PY, cfg["data"],
                     "--workspace", cfg["ws"], "--backbone", "2dgs",
                     "--seg_checkpoint", tmpPath,
                     "--mask_threshold", MASK_THRESHOLD,
                     "--H", str(cfg["H"]), "--W", str(cfg["W"])],
                    capture_output=True, text=True, env=subEnv())
                if r.returncode != 0:
                    log(f"    FAIL render {name}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
                    okAll = False
                    break

                if firstOfRun:
                    problem = checkMaskDims(resultsDir, cfg["H"], cfg["W"])
                    if problem:
                        log(f"    ABORT {objName}: {problem}")
                        return False

                r = subprocess.run(
                    [sys.executable, EVALUATE_MULTIVIEW_PY,
                     "--pred_dir", resultsDir + "/", "--gt_dir", cfg["gt"]],
                    capture_output=True, text=True, env=subEnv())
                if r.returncode != 0:
                    log(f"    FAIL score {name}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
                    okAll = False
                    break

                iou = parseMeanIoU(r.stdout)
                if iou is None or not (0.0 <= iou <= 1.0):
                    log(f"    FAIL parse {name}: IoU={iou}\n{r.stdout[-1500:]}")
                    okAll = False
                    break

                pos = int(ck.get("cumPosUser", 0))
                neg = int(ck.get("cumNegUser", 0))
                anc = int(ck.get("cumAnchorClicks", 0)) or None
                rows.append({
                    "viewIdx": int(ck.get("viewIdx", -1)),
                    "meanIoU": f"{iou:.6f}",
                    "posUser": pos, "negUser": neg,
                    "anchorClicks": "", "totalClicks": "",
                    "posProj": int(ck.get("cumPosProj", 0)),
                    "negProj": int(ck.get("cumNegProj", 0)),
                    "nSegmented": int(ck.get("nSegmented", 0)),
                    "checkpoint": name,
                })
                rows.sort(key=lambda x: int(x["viewIdx"]))
                with open(csvPath, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                log(f"    view {rows[-1]['viewIdx']:>3}  IoU={iou:.4f}  ({name})")
                firstOfRun = False
        finally:
            if os.path.exists(tmpPath):
                os.remove(tmpPath)

        if not okAll:
            break

    writeTimingTables(objName, cfg)
    return okAll


def fillAnchorClicks(objName, cfg):
    """anchorClicks comes from the log, not the checkpoint, so fill it
    in afterwards and compute totalClicks."""
    _, runMeta = parseTimingForObject(cfg)
    for runDir in findRuns(cfg):
        runId = os.path.basename(runDir)
        csvPath = os.path.join(runDir, "iou_curve.csv")
        if not os.path.exists(csvPath):
            continue
        anc = runMeta.get(runId, {}).get("nAnchorClicks")
        if anc is None:
            continue
        anc = int(anc)
        with open(csvPath) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r["anchorClicks"] = anc
            r["totalClicks"] = int(r["posUser"]) + int(r["negUser"]) + anc
        with open(csvPath, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="only fern (LLFF) and bonsai (Mip-360)")
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--timing-only", action="store_true",
                    help="rebuild timing tables, no GPU work")
    ap.add_argument("--force", action="store_true",
                    help="re-score checkpoints even if already in "
                         "iou_curve.csv (use when H/W or threshold changed)")
    args = ap.parse_args()

    if args.objects:
        names = args.objects
    elif args.dry_run:
        names = ["fern", "bonsai"]
    else:
        names = list(CONFIG.keys())

    bad = [n for n in names if n not in CONFIG]
    if bad:
        sys.exit(f"unknown object(s): {bad}")

    t0 = time.time()
    failed = []
    for n in names:
        cfg = CONFIG[n]
        if args.timing_only:
            log(f"=== {n} (timing only) ===")
            writeTimingTables(n, cfg)
            continue
        ok = sweepObject(n, cfg, args)
        fillAnchorClicks(n, cfg)
        if not ok:
            failed.append(n)
            log(f"    {n} INCOMPLETE")

    mins = (time.time() - t0) / 60.0
    log(f"done in {mins:.1f} min; objects={len(names)} failed={failed}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
