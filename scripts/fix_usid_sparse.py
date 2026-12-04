#!/usr/bin/env python3
"""
Prepare the 360-USID COLMAP models for the 2DGS backbone (step 1 of the
360-USID section of the README).

The sparse/0 model of each 360-USID scene registers two captures in one
coordinate frame: the views in images/ (the scene with the object) and the
views in test_images/ (the same scene after the object was removed). The
2DGS COLMAP reader opens images/<name> for every registered view, so the
first test_images/ view raises FileNotFoundError and training never starts.

This script rewrites sparse/0/images.bin so that it keeps only the views
whose file is in images/. cameras.bin and points3D.bin keep their original
bytes, and the images are left as downloaded. The original model is copied
to sparse/0_orig before anything is written. An existing sparse/0_orig is
never overwritten and is always used as the input, so the script is safe to
re-run.

Usage (from the repository root):
    python scripts/fix_usid_sparse.py ../datasets/360-USID --dry-run
    python scripts/fix_usid_sparse.py ../datasets/360-USID
    python scripts/fix_usid_sparse.py ../datasets/360-USID --scenes plant carton
"""
import argparse
import os
import shutil
import struct
import sys


def readImages(path):
    """Return a list of [imageId, qvec, tvec, cameraId, name, points2DBlob]."""
    out = []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            imgId = struct.unpack("<i", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            camId = struct.unpack("<i", f.read(4))[0]
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            nPts = struct.unpack("<Q", f.read(8))[0]
            blob = f.read(24 * nPts)
            out.append([imgId, qvec, tvec, camId, name.decode(), blob])
    return out


def writeImages(path, images):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for imgId, qvec, tvec, camId, name, blob in images:
            f.write(struct.pack("<i", imgId))
            f.write(struct.pack("<4d", *qvec))
            f.write(struct.pack("<3d", *tvec))
            f.write(struct.pack("<i", camId))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", len(blob) // 24))
            f.write(blob)


def processScene(root, scene, dryRun):
    sceneDir = os.path.join(root, scene)
    src = os.path.join(sceneDir, "sparse", "0")
    backup = os.path.join(sceneDir, "sparse", "0_orig")
    imgDir = os.path.join(sceneDir, "images")
    testDir = os.path.join(sceneDir, "test_images")
    if not os.path.isdir(src) or not os.path.isdir(imgDir):
        sys.exit(f"[fix_usid_sparse] {scene}: sparse/0 or images/ not found under {sceneDir}")

    # Always read from the pristine copy once one exists, so a re-run gives the same result.
    readFrom = backup if os.path.isdir(backup) else src
    images = readImages(os.path.join(readFrom, "images.bin"))

    present = {f for f in os.listdir(imgDir) if not f.startswith(".")}
    kept, dropped = [], []
    for rec in images:
        (kept if os.path.basename(rec[4]) in present else dropped).append(rec)

    testNames = set(os.listdir(testDir)) if os.path.isdir(testDir) else set()
    droppedInTest = sum(os.path.basename(rec[4]) in testNames for rec in dropped)
    print(f"  {scene:11s} views {len(images)} -> {len(kept)} "
          f"(dropped {len(dropped)}, of which {droppedInTest} are in test_images/)")
    if not kept:
        sys.exit(f"[fix_usid_sparse] {scene}: no registered view is in images/, aborting")
    if dryRun:
        return

    if not os.path.isdir(backup):
        shutil.copytree(src, backup)
        print(f"              backup -> {backup}")
    # Restore the original cameras and points, then write the filtered view list.
    for name in ("cameras.bin", "points3D.bin"):
        shutil.copy2(os.path.join(backup, name), os.path.join(src, name))
    writeImages(os.path.join(src, "images.bin"), kept)

    # Read back and confirm that every kept view has its file in images/.
    missing = [rec[4] for rec in readImages(os.path.join(src, "images.bin"))
               if os.path.basename(rec[4]) not in present]
    print(f"              verify: {len(kept)} views written, {len(missing)} without a file in images/")
    if missing:
        sys.exit(f"[fix_usid_sparse] {scene}: verification failed")


def main():
    parser = argparse.ArgumentParser(description="Keep only the images/ views in the 360-USID sparse/0 models.")
    parser.add_argument("root", nargs="?", default="../datasets/360-USID",
                        help="360-USID root folder that holds one folder per scene (default: ../datasets/360-USID)")
    parser.add_argument("--dry-run", action="store_true", help="only report what would change")
    parser.add_argument("--scenes", nargs="*", default=None, help="scenes to process (default: every scene in root)")
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        sys.exit(f"[fix_usid_sparse] {args.root} not found")
    scenes = args.scenes or sorted(
        d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d, "sparse", "0")))
    print(f"360-USID: {len(scenes)} scene(s){'  [dry run]' if args.dry_run else ''}")
    for scene in scenes:
        processScene(args.root, scene, args.dry_run)


if __name__ == "__main__":
    main()
