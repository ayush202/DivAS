#!/usr/bin/env python3
"""
Write example_test_views.json for every 360-USID scene from the evaluation
masks (step 2 of the 360-USID section of the README).

For each test view, eval_masks/<scene>/ holds the image <view>.png and the
reference mask <view>_mask.png. The test views are the mask file names
without "_mask" and the extension. They are held out from training and used
for the evaluation.

Usage (from the repository root):
    python scripts/make_usid_test_views.py ../datasets/360-USID
    python scripts/make_usid_test_views.py ../datasets/360-USID --masks <folder>/eval_masks
"""
import argparse
import json
import os
import sys


def testViewNames(maskDir):
    """Test views of one scene, from the <view>_mask.<ext> files."""
    views = set()
    for name in os.listdir(maskDir):
        stem = os.path.splitext(name)[0]
        if stem.endswith("_mask"):
            views.add(stem[:-len("_mask")])
    return sorted(views)


def main():
    parser = argparse.ArgumentParser(description="Build example_test_views.json for the 360-USID scenes from eval_masks.")
    parser.add_argument("root", nargs="?", default="../datasets/360-USID",
                        help="360-USID root folder that holds one folder per scene (default: ../datasets/360-USID)")
    parser.add_argument("--masks", default=None, help="eval_masks folder (default: <root>/eval_masks)")
    args = parser.parse_args()

    masksRoot = args.masks if args.masks else os.path.join(args.root, "eval_masks")
    if not os.path.isdir(masksRoot):
        sys.exit(f"[make_usid_test_views] {masksRoot} not found. Download eval_masks first (see the README).")

    scenes = sorted(d for d in os.listdir(masksRoot) if os.path.isdir(os.path.join(masksRoot, d)))
    if not scenes:
        sys.exit(f"[make_usid_test_views] {masksRoot} has no scene folders.")

    for scene in scenes:
        imagesDir = os.path.join(args.root, scene, "images")
        if not os.path.isdir(imagesDir):
            sys.exit(f"[make_usid_test_views] {imagesDir} not found. Download the 360-USID scenes first.")
        views = testViewNames(os.path.join(masksRoot, scene))
        if not views:
            sys.exit(f"[make_usid_test_views] {scene}: no *_mask files in {os.path.join(masksRoot, scene)}")

        # Every test view must be a training image of the scene, or it could not be held out.
        imageStems = {os.path.splitext(name)[0] for name in os.listdir(imagesDir)}
        missing = [view for view in views if view not in imageStems]
        if missing:
            sys.exit(f"[make_usid_test_views] {scene}: test views not found in {imagesDir}: {missing}")

        path = os.path.join(args.root, scene, "example_test_views.json")
        with open(path, "w") as f:
            json.dump({"test_view_list": views}, f, indent=4)
        print(f"[make_usid_test_views] {scene}: wrote {path} with {len(views)} test views")


if __name__ == "__main__":
    main()
