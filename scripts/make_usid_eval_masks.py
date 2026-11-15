#!/usr/bin/env python3
"""
Build datasets/360-USID/eval_masks/ in the same layout as
datasets/360_scenes/eval_masks/, using the held-out views already chosen in
each scene's example_test_views.json.

Target layout. One level per scene, because each 360-USID scene holds exactly
one object, unlike 360_scenes where a scene such as room carries chair, piano
and slippers and therefore needs the extra level:

    360-USID/eval_masks/<scene>/<NAME>.png        RGB
    360-USID/eval_masks/<scene>/<NAME>_mask.png   binary, {0, 255}

evaluate_multiview.py takes --gt_dir as an explicit path and globs *_mask*
inside it, so it is indifferent to the depth. Point it at
360-USID/eval_masks/<scene> directly.

Two conversions happen on the way, both needed to match the 360_scenes
convention rather than to change the data:

  1. JPEG to PNG. The 360-USID release stores images and object masks as
     .jpg; every file under 360_scenes/eval_masks is .png. The RGB is
     re-encoded losslessly from the decoded pixels, so nothing is lost
     beyond what the shipped JPEG already lost.

  2. Mask binarisation. The shipped object masks are lossy JPEG, so they
     carry ringing: carton has 67 distinct grey levels and plant has 256,
     with up to 0.9% of pixels strictly between 10 and 245. Every mask
     under 360_scenes/eval_masks is exactly {0, 255}. The threshold used
     here is the same predicate evaluate_multiview.py applies at line 51,
     `> 128`, so binarising changes no evaluation outcome, it only stops
     the stored file from depending on that predicate.

The ground-truth masks in <scene>/object_masks are read, never written.

Usage (from the torch-ngp root):
    python3 scripts/make_usid_eval_masks.py --dry-run
    python3 scripts/make_usid_eval_masks.py
    python3 scripts/make_usid_eval_masks.py --scenes carton plant
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

USID = "/media/HDD/ayushp/3D_Segmentation/datasets/360-USID"
OUT_ROOT = os.path.join(USID, "eval_masks")

# Threshold matching evaluate_multiview.py:51 (`gt_mask = gt_img > 128`).
MASK_THRESH = 128


def processScene(scene, dryRun):
    root = os.path.join(USID, scene)
    splitPath = os.path.join(root, "example_test_views.json")
    imgDir = os.path.join(root, "images")
    maskDir = os.path.join(root, "object_masks")

    for p in (splitPath, imgDir, maskDir):
        if not os.path.exists(p):
            print(f"  {scene:11s} [skip] missing {os.path.relpath(p, USID)}")
            return 0

    with open(splitPath) as f:
        stems = json.load(f)["test_view_list"]

    outDir = os.path.join(OUT_ROOT, scene)
    if not dryRun:
        os.makedirs(outDir, exist_ok=True)

    imgByStem = {os.path.splitext(f)[0]: f for f in os.listdir(imgDir)
                 if not f.startswith(".")}
    maskByStem = {os.path.splitext(f)[0]: f for f in os.listdir(maskDir)
                  if not f.startswith(".")}

    written, problems = 0, []
    fgFractions = []
    for stem in stems:
        if stem not in imgByStem:
            problems.append(f"{stem}: no image")
            continue
        if stem not in maskByStem:
            problems.append(f"{stem}: no object mask")
            continue

        with Image.open(os.path.join(imgDir, imgByStem[stem])) as im:
            rgb = im.convert("RGB")
            rgbSize = rgb.size
            with Image.open(os.path.join(maskDir, maskByStem[stem])) as mk:
                maskArr = np.asarray(mk.convert("L"))
                maskSize = mk.size

            if rgbSize != maskSize:
                problems.append(f"{stem}: rgb {rgbSize} != mask {maskSize}")
                continue

            binArr = np.where(maskArr > MASK_THRESH, 255, 0).astype(np.uint8)
            fg = float((binArr > 0).mean())
            if fg == 0.0:
                problems.append(f"{stem}: mask is empty after threshold")
                continue
            fgFractions.append(fg)

            if not dryRun:
                rgb.save(os.path.join(outDir, f"{stem}.png"))
                Image.fromarray(binArr, mode="L").save(
                    os.path.join(outDir, f"{stem}_mask.png"))
            written += 1

    rel = os.path.relpath(outDir, USID)
    fgLo = min(fgFractions) if fgFractions else 0.0
    fgHi = max(fgFractions) if fgFractions else 0.0
    print(f"  {scene:11s} {written:2d}/{len(stems)} pairs -> {rel}"
          f"   fg area {fgLo * 100:.2f}-{fgHi * 100:.2f}%")
    for p in problems:
        print(f"              [warn] {p}")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scenes", nargs="*", default=None)
    args = ap.parse_args()

    # Only real scene folders, so an existing eval_masks/ is never treated as
    # a scene.
    scenes = args.scenes or sorted(
        d for d in os.listdir(USID)
        if os.path.isdir(os.path.join(USID, d, "images")))

    print(f"360-USID eval_masks: {len(scenes)} scene(s)"
          f"{'  [dry run]' if args.dry_run else ''}")
    total = sum(processScene(s, args.dry_run) for s in scenes)
    print(f"total pairs: {total}")
    if not args.dry_run:
        print(f"root: {OUT_ROOT}")


if __name__ == "__main__":
    main()
