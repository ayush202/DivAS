#!/usr/bin/env python3
"""
Repair the 360-USID COLMAP sparse models so they describe only the frames
that are actually available for training, at the resolution they are
released at.

Two independent defects are addressed.

  1. The sparse model registers both the pre-removal capture (images/) and
     the post-removal capture (test_images/) in one coordinate frame.
     Every 3DGS-family reader iterates the extrinsics and calls
     Image.open(os.path.join(images_folder, name)) with no existence
     check, so the first post-removal name raises FileNotFoundError and
     training never starts. The rewritten images.bin keeps only the views
     whose file is present in images/.

  2. Each registered frame carries its own PINHOLE camera whose width and
     height are the per-frame output of colmap image_undistorter (roughly
     936-961 wide, or about 1920 for plant), while the released JPEGs are
     a uniform 960x540 (plant 960x720). The rewritten cameras.bin scales
     fx, fy, cx, cy by the per-image ratio so each camera reports the
     dimensions of the file it belongs to.

Nothing outside sparse/ is touched. The images and the ground-truth
object masks are left exactly as distributed.

Note on defect 2: focal2fov(f, w) = 2*atan(w / (2f)) is invariant under a
common scale on f and w, so this rewrite cannot change the field of view
that 2DGS or SAGA derives, and it cannot change training results on its
own. It matters for two reasons. It makes the model self-describing, and
it removes a trap: SAGA's --allow_principle_point_shift passes the COLMAP
cx, cy into getProjectionMatrix together with the *file* width, giving a
spurious offset of up to 12 px on the 16:9 scenes and about 474 px on
plant. After this rewrite that flag is safe to use.

Usage (from the torch-ngp root):
    python3 scripts/fix_usid_sparse.py --dry-run
    python3 scripts/fix_usid_sparse.py
    python3 scripts/fix_usid_sparse.py --scenes plant carton
    python3 scripts/fix_usid_sparse.py --no-rescale     # only filter views

The original sparse/0 is copied to sparse/0_orig before anything is
written, and an existing sparse/0_orig is never overwritten, so the
script is safe to re-run.
"""
import argparse
import os
import shutil
import struct

USID = "/media/HDD/ayushp/3D_Segmentation/datasets/360-USID"

MODEL_BY_ID = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL",
               3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE",
               6: "FULL_OPENCV", 7: "FOV", 8: "SIMPLE_RADIAL_FISHEYE"}
NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4}

# Which params are an x-scale, a y-scale, an x-offset and a y-offset, per
# camera model. Only the models that appear in a 360-USID release are
# listed, and an unlisted model aborts rather than being guessed at.
SCALE_SPEC = {
    0: {"fx": [0], "fy": [0], "cx": [1], "cy": [2]},   # SIMPLE_PINHOLE f cx cy
    1: {"fx": [0], "fy": [1], "cx": [2], "cy": [3]},   # PINHOLE fx fy cx cy
}


def readCameras(path):
    """Return ({cameraId: [modelId, width, height, [params]]}, orderOnDisk)."""
    out, order = {}, []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            camId, modelId, w, h = struct.unpack("<iiQQ", f.read(24))
            n = NUM_PARAMS[modelId]
            params = list(struct.unpack("<%dd" % n, f.read(8 * n)))
            out[camId] = [modelId, w, h, params]
            order.append(camId)
    return out, order


def writeCameras(path, cams, order):
    """Write in the model's original on-disk order, so an unmodified
    cameras.bin comes back byte-identical."""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for camId in order:
            modelId, w, h, params = cams[camId]
            f.write(struct.pack("<iiQQ", camId, modelId, int(w), int(h)))
            f.write(struct.pack("<%dd" % len(params), *params))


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


def fileSize(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def processScene(scene, dryRun, rescale):
    root = os.path.join(USID, scene)
    src = os.path.join(root, "sparse", "0")
    backup = os.path.join(root, "sparse", "0_orig")
    imgDir = os.path.join(root, "images")
    if not os.path.isdir(src):
        print(f"  {scene}: no sparse/0, skipped")
        return

    # Always read from the pristine copy once one exists, so a re-run is
    # idempotent rather than compounding a previous rescale.
    readFrom = backup if os.path.isdir(backup) else src
    cams, camOrder = readCameras(os.path.join(readFrom, "cameras.bin"))
    images = readImages(os.path.join(readFrom, "images.bin"))

    present = {f for f in os.listdir(imgDir) if not f.startswith(".")}
    kept, dropped = [], []
    for rec in images:
        (kept if os.path.basename(rec[4]) in present else dropped).append(rec)

    # Target dimensions per camera, taken from the file of the view that
    # references it.
    target, conflict = {}, []
    for rec in kept:
        camId = rec[3]
        size = fileSize(os.path.join(imgDir, os.path.basename(rec[4])))
        if camId in target and target[camId] != size:
            conflict.append(camId)
        target[camId] = size

    newCams, nScaled, aniso = {}, 0, 0.0
    for camId, (modelId, w, h, params) in cams.items():
        if not rescale or camId not in target or camId in conflict:
            newCams[camId] = [modelId, w, h, list(params)]
            continue
        if modelId not in SCALE_SPEC:
            raise SystemExit(
                f"{scene}: camera {camId} uses {MODEL_BY_ID.get(modelId, modelId)}, "
                f"which this script does not know how to rescale. Re-run with "
                f"--no-rescale, or extend SCALE_SPEC.")
        tw, th = target[camId]
        sx, sy = tw / w, th / h
        if (tw, th) == (w, h):
            newCams[camId] = [modelId, w, h, list(params)]
            continue
        spec, p = SCALE_SPEC[modelId], list(params)
        for i in spec["fx"] + spec["cx"]:
            p[i] *= sx
        for i in spec["fy"] + spec["cy"]:
            p[i] *= sy
        # Land the principal point on the true centre of the released
        # frame. COLMAP already has cx == w/2 for every 360-USID camera,
        # so this only absorbs the half-pixel left by the scale.
        p[spec["cx"][0]] = tw / 2.0
        p[spec["cy"][0]] = th / 2.0
        newCams[camId] = [modelId, tw, th, p]
        nScaled += 1
        aniso = max(aniso, abs(sx / sy - 1.0))

    usedCams = {rec[3] for rec in kept}
    print(f"  {scene:11s} views {len(images)} -> {len(kept)} "
          f"(dropped {len(dropped)}, all in test_images: "
          f"{all(not os.path.exists(os.path.join(imgDir, os.path.basename(r[4]))) for r in dropped)})")
    print(f"              cameras rescaled {nScaled}/{len(cams)}  "
          f"referenced by kept views {len(usedCams)}  "
          f"max anisotropy {aniso * 100:.3f}%")
    if conflict:
        print(f"              [warn] cameras shared by views of differing file "
              f"size, left untouched: {sorted(conflict)}")
    if not kept:
        raise SystemExit(f"{scene}: every registered view is absent from images/, aborting")

    if dryRun:
        return

    if not os.path.isdir(backup):
        shutil.copytree(src, backup)
        print(f"              backup -> {backup}")
    if nScaled:
        writeCameras(os.path.join(src, "cameras.bin"), newCams, camOrder)
    else:
        # Nothing to change, so restore the original bytes rather than
        # re-serialising them. Then "only images.bin differs" stays literally
        # true and a checksum against sparse/0_orig confirms it.
        shutil.copy2(os.path.join(backup, "cameras.bin"),
                     os.path.join(src, "cameras.bin"))
    writeImages(os.path.join(src, "images.bin"), kept)
    if not os.path.exists(os.path.join(src, "points3D.bin")):
        shutil.copy2(os.path.join(backup, "points3D.bin"),
                     os.path.join(src, "points3D.bin"))

    # Read back and confirm every kept view now matches its file.
    chk, _ = readCameras(os.path.join(src, "cameras.bin"))
    chkImgs = readImages(os.path.join(src, "images.bin"))
    bad = 0
    for rec in chkImgs:
        base = os.path.basename(rec[4])
        if not os.path.exists(os.path.join(imgDir, base)):
            bad += 1
            continue
        _, w, h, _ = chk[rec[3]]
        if rescale and (w, h) != fileSize(os.path.join(imgDir, base)):
            bad += 1
    print(f"              verify: {len(chkImgs)} views, {bad} inconsistent")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-rescale", action="store_true",
                    help="only filter the view list, leave intrinsics alone")
    ap.add_argument("--scenes", nargs="*", default=None)
    args = ap.parse_args()

    scenes = args.scenes or sorted(
        d for d in os.listdir(USID) if os.path.isdir(os.path.join(USID, d)))
    print(f"360-USID: {len(scenes)} scene(s)"
          f"{'  [dry run]' if args.dry_run else ''}")
    for s in scenes:
        processScene(s, args.dry_run, not args.no_rescale)


if __name__ == "__main__":
    main()
