#!/usr/bin/env python3
"""
Worker for eval_intermediate.sh.

For every intermediate checkpoint in a run folder:
  1. convert it into the structure evaluation.py expects
  2. call scripts/eval.py with --seg_checkpoint to render binary masks
  3. call scripts/evaluate_seg.sh and parse the mean IoU

Finally write one CSV row per checkpoint, giving the IoU-vs-view and
IoU-vs-clicks curves from a single interactive run.

Run from the torch-ngp root.
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys

import torch

TMP_NAME = '_tmp_seg_eval.pt'


def readConfigValue(path, key):
    """Pull KEY="value" out of a config-at-top script. None if absent."""
    try:
        with open(path) as f:
            m = re.search(rf'^{key}\s*=\s*["\']([^"\']+)["\']', f.read(), re.M)
        return m.group(1) if m else None
    except OSError:
        return None


def guardConfigs(workspace, scene):
    """Fail loudly rather than silently scoring against the wrong scene."""
    gsWs = readConfigValue(os.path.join('scripts', 'eval.py'), 'GS_WORKSPACE')
    if gsWs and os.path.normpath(gsWs) != os.path.normpath(workspace):
        sys.exit(f"[ABORT] scripts/eval.py GS_WORKSPACE is '{gsWs}' but this "
                 f"run targets '{workspace}'. Fix eval.py first.")

    evalScene = readConfigValue(os.path.join('scripts', 'evaluate_seg.sh'),
                                'DATASET_SCENE')
    if evalScene and evalScene != scene:
        sys.exit(f"[ABORT] scripts/evaluate_seg.sh DATASET_SCENE is "
                 f"'{evalScene}' but this run targets '{scene}'. "
                 f"Fix evaluate_seg.sh first.")


def parseAnchorClicks(workspace, scene, runId):
    """Read nAnchorClicks from the TIMING-SUMMARY line of this run."""
    logPath = os.path.join(workspace, f'_divas_timing_{scene}.log')
    if not os.path.exists(logPath):
        print(f"[WARN] timing log not found at {logPath}")
        return None

    pattern = re.compile(rf'runId={re.escape(runId)}(?:\s|$)')
    with open(logPath) as f:
        for line in f:
            if not line.startswith('[TIMING-SUMMARY]'):
                continue
            if not pattern.search(line):
                continue
            m = re.search(r'nAnchorClicks=(\d+)', line)
            if m:
                return int(m.group(1))

    print(f"[WARN] no TIMING-SUMMARY with runId={runId} and nAnchorClicks "
          f"in {logPath}")
    return None


def convertCheckpoint(ckptPath, tmpPath):
    """Rebuild global_segmented_mask and write the .pt evaluation.py reads."""
    ck = torch.load(ckptPath, map_location='cpu')

    if ck.get('backbone') != '2dgs':
        raise ValueError(f"{os.path.basename(ckptPath)} has backbone "
                         f"'{ck.get('backbone')}'; only 2dgs is supported here.")

    nTotal = int(ck['nTotal'])
    mask = torch.zeros(nTotal, dtype=torch.float32)
    idx = ck['segGaussianIdx'].long()
    if idx.numel():
        mask[idx] = 1.0

    torch.save({
        'global_segmented_mask': mask
    }, tmpPath)
    return ck


def parseMeanIoU(text):
    m = re.search(r'Mean IoU:\s+([0-9.]+)', text)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(
        description="Score every intermediate checkpoint of one run.")
    ap.add_argument('--workspace', required=True)
    ap.add_argument('--run_id', required=True)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--backbone', default='2dgs')
    ap.add_argument('--out_csv', required=True)
    opt = ap.parse_args()

    guardConfigs(opt.workspace, opt.scene)

    runDir = os.path.join(opt.workspace, 'intermediate_checkpoints', opt.run_id)
    ckpts = sorted(glob.glob(os.path.join(runDir, 'obj*_view*.pt')))
    if not ckpts:
        sys.exit(f"[ABORT] no checkpoints matching obj*_view*.pt in {runDir}")

    anchorClicks = parseAnchorClicks(opt.workspace, opt.scene, opt.run_id)
    tmpPath = os.path.join(runDir, TMP_NAME)

    print(f"[*] {len(ckpts)} checkpoints in {runDir}")
    print(f"[*] anchor clicks = {anchorClicks}")

    rows = []
    try:
        for i, ckptPath in enumerate(ckpts, 1):
            name = os.path.basename(ckptPath)
            print(f"\n{'=' * 70}\n[{i}/{len(ckpts)}] {name}\n{'=' * 70}")

            ck = convertCheckpoint(ckptPath, tmpPath)

            r = subprocess.run(
                [sys.executable, os.path.join('scripts', 'eval.py'),
                 '--backbone', opt.backbone,
                 '--seg_checkpoint', tmpPath],
                capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:])
                print(r.stderr[-2000:])
                sys.exit(f"[ABORT] eval.py failed on {name}")

            r = subprocess.run(
                ['bash', os.path.join('scripts', 'evaluate_seg.sh')],
                capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-2000:])
                print(r.stderr[-2000:])
                sys.exit(f"[ABORT] evaluate_seg.sh failed on {name}")

            meanIoU = parseMeanIoU(r.stdout)
            if meanIoU is None:
                print(r.stdout[-2000:])
                sys.exit(f"[ABORT] could not parse Mean IoU for {name}")

            posUser = int(ck.get('cumPosUser', 0))
            negUser = int(ck.get('cumNegUser', 0))
            anchors = anchorClicks if anchorClicks is not None else 0

            rows.append({
                'viewIdx'      : int(ck.get('viewIdx', -1)),
                'posUser'      : posUser,
                'negUser'      : negUser,
                'anchorClicks' : anchors,
                'totalClicks'  : posUser + negUser + anchors,
                'meanIoU'      : f"{meanIoU:.6f}",
                'posProj'      : int(ck.get('cumPosProj', 0)),
                'negProj'      : int(ck.get('cumNegProj', 0)),
                'nSegmented'   : int(ck.get('nSegmented', 0)),
                'checkpoint'   : name,
            })
            print(f"[OK] view {rows[-1]['viewIdx']:>3}  "
                  f"clicks={rows[-1]['totalClicks']:>3}  "
                  f"meanIoU={meanIoU:.4f}")
    finally:
        if os.path.exists(tmpPath):
            os.remove(tmpPath)
            print(f"\n[*] removed {TMP_NAME}")

    os.makedirs(os.path.dirname(os.path.abspath(opt.out_csv)), exist_ok=True)
    with open(opt.out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n[DONE] {len(rows)} rows -> {opt.out_csv}")
    print(f"       IoU {rows[0]['meanIoU']} -> {rows[-1]['meanIoU']}")


if __name__ == '__main__':
    main()
