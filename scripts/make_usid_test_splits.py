#!/usr/bin/env python3
"""
Generate example_test_views.json for every 360-USID scene.

Selection follows the stated criterion: a held-out view must not carry
unique detail of the masked object that no remaining training view
covers. Two filters implement that:

  1. Mask-area filter. Views whose object mask is unusually large are
     the closest / most detailed views and are the most likely to hold
     detail seen nowhere else, so they stay in training. Views whose
     mask is unusually small give a weak evaluation signal, so they are
     dropped too. Keep the middle band.

  2. Azimuth spread. The survivors are sorted by azimuth around the
     capture circle and picked evenly, so no angular sector of the
     object is removed from training wholesale. A minimum angular gap
     stops two near-duplicate frames being held out together.

Only views in <scene>/images are eligible. The sparse model also
registers <scene>/test_images (post-removal captures used by
AuraFusion360 for inpainting) and those are never candidates.

Usage (from the torch-ngp root):
    python3 scripts/make_usid_test_splits.py            # write files
    python3 scripts/make_usid_test_splits.py --dry-run  # report only
"""
import argparse
import json
import os
import struct

import numpy as np
from PIL import Image

USID = "/media/HDD/ayushp/3D_Segmentation/datasets/360-USID"
N_TEST = 10                 # target held-out views per scene
AREA_LO, AREA_HI = 20, 80   # keep this percentile band of mask area
MIN_GAP_DEG = 12.0          # minimum azimuth separation between picks

NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4}


def readImagesBin(path):
    """Return {stem: (qvec, tvec)} from a COLMAP images.bin."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                                   # image_id
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            f.read(4)                                   # camera_id
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            nPts = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * nPts)                           # skip points2D
            stem = os.path.splitext(os.path.basename(name.decode()))[0]
            out[stem] = (np.array(q), np.array(t))
    return out


def qvecToRot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y],
    ])


def cameraCenter(q, t):
    return -qvecToRot(q).T @ t


def maskAreaFraction(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L"))
    return float((a > 127).mean())


def azimuths(centers):
    """Azimuth of each camera about the capture circle's normal."""
    mid = centers.mean(axis=0)
    rel = centers - mid
    # smallest-variance direction of the camera ring is the up axis
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    up = vt[2]
    e1 = vt[0]
    e2 = np.cross(up, e1)
    return np.degrees(np.arctan2(rel @ e2, rel @ e1)) % 360.0, up


def pickSpread(cands, nWant, minGap):
    """Pick nWant entries spread evenly in azimuth, honouring minGap."""
    cands = sorted(cands, key=lambda c: c["az"])
    if not cands:
        return []
    picked = []
    for target in np.linspace(0.0, 360.0, nWant, endpoint=False):
        best, bestD = None, None
        for c in cands:
            if c in picked:
                continue
            if any(min(abs(c["az"] - p["az"]),
                       360 - abs(c["az"] - p["az"])) < minGap for p in picked):
                continue
            d = min(abs(c["az"] - target), 360 - abs(c["az"] - target))
            if bestD is None or d < bestD:
                best, bestD = c, d
        if best is not None:
            picked.append(best)
    return sorted(picked, key=lambda c: c["stem"])


def processScene(scene, dryRun):
    root = os.path.join(USID, scene)
    imgDir, maskDir = os.path.join(root, "images"), os.path.join(root, "object_masks")
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(imgDir)
                   if not f.startswith("."))

    poses = readImagesBin(os.path.join(root, "sparse", "0", "images.bin"))
    usable = [s for s in stems if s in poses]
    if len(usable) < len(stems):
        print(f"  [warn] {len(stems) - len(usable)} view(s) absent from the "
              f"sparse model, skipped")

    ext = os.path.splitext(os.listdir(maskDir)[0])[1]
    centers = np.array([cameraCenter(*poses[s]) for s in usable])
    az, _ = azimuths(centers)
    areas = np.array([maskAreaFraction(os.path.join(maskDir, s + ext))
                      for s in usable])

    lo, hi = np.percentile(areas, [AREA_LO, AREA_HI])
    cands = [{"stem": s, "az": float(a), "area": float(ar)}
             for s, a, ar in zip(usable, az, areas) if lo <= ar <= hi]

    picked = pickSpread(cands, N_TEST, MIN_GAP_DEG)
    if len(picked) < N_TEST:          # relax the gap rather than under-fill
        picked = pickSpread(cands, N_TEST, MIN_GAP_DEG * 0.5)

    names = [p["stem"] for p in picked]
    gaps = sorted(p["az"] for p in picked)
    minSep = min((gaps[i + 1] - gaps[i]) for i in range(len(gaps) - 1)) if len(gaps) > 1 else 0

    print(f"  {scene:11s} views={len(usable):3d}  held out={len(names):2d}  "
          f"area band=[{lo:.3f},{hi:.3f}]  "
          f"picked area={min(p['area'] for p in picked):.3f}-"
          f"{max(p['area'] for p in picked):.3f}  minAzGap={minSep:.1f}deg")
    print(f"              {names}")

    if not dryRun:
        outPath = os.path.join(root, "example_test_views.json")
        with open(outPath, "w") as f:
            json.dump({"test_view_list": names}, f, indent=4)
        print(f"              -> {outPath}")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scenes = sorted(d for d in os.listdir(USID)
                    if os.path.isdir(os.path.join(USID, d)))
    print(f"360-USID scenes: {len(scenes)}")
    for s in scenes:
        processScene(s, args.dry_run)


if __name__ == "__main__":
    main()
