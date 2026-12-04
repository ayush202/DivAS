#!/usr/bin/env python3
"""
Prepare an LLFF scene for the DivAS NeRF backbone (steps 1 and 3 of the README).

Why this script is needed
-------------------------
The NVOS benchmark provides a ground-truth mask for one view of each LLFF scene.
The mask is named after the original image file, for example fern/IMG_4027_mask.png.
The NeRF loader picks the held-out view by this name (example_test_views.json), and
the evaluation matches predicted and ground-truth masks by name as well.

In the released nerf_llff_data, the images_4/ folder of fern, flower, fortress, leaves
and orchids is renamed to image000.png, image001.png, ... and has no EXIF data, so its
names no longer match the NVOS ground-truth masks. We therefore build images_4/ again
from the full-resolution (4032 x 3024) images/ folder: downsample by 4 (Lanczos,
1008 x 756) and keep the original file names and the EXIF data. COLMAP reads its
initial focal length from the EXIF data. For horns and trex, the released images_4/
already uses the original names (DJI_*.png), so it is copied as is.

The output goes into a new folder <scene>1 next to the original one, which is not changed:
    <scene>1/images_4/                 1008 x 756 images with the original names
    <scene>1/example_test_views.json   the NVOS view, held out from training

Usage (from the repository root):
    python scripts/process_llff_data.py ../datasets/nerf_llff_data/fern

Step 2: COLMAP and transforms.json
----------------------------------
Run scripts/colmap2nerf.py, an unchanged copy of the Instant-NGP script (commit
66562143d03d4c921c1e592170eccaf19f27da90), inside the new folder, because it writes
its outputs to the current directory:
    DIVAS=$(pwd)                        # repository root
    cd ../datasets/nerf_llff_data/fern1
    python $DIVAS/scripts/colmap2nerf.py \\
        --images images_4 --run_colmap --colmap_matcher exhaustive \\
        --aabb_scale 2 --overwrite      # per-scene value, see the README table
    cd $DIVAS

The script runs these COLMAP steps:
    1. feature_extractor with a single shared OPENCV camera, affine shape estimation
       and domain size pooling.
    2. exhaustive_matcher with guided matching.
    3. mapper.
    4. bundle_adjuster with principal point refinement.
    5. model_converter to text.
It then writes colmap.db, colmap_sparse/0/, colmap_text/ and transforms.json. Each
frame's file_path in transforms.json is ./images_4/<name>, relative to the scene folder.

Keep every frame in transforms.json. At load time, the NeRF loader removes the views
named in example_test_views.json from the training set and uses only them for
validation. Training stops with an error if example_test_views.json is missing or
names a view that transforms.json does not contain.

Pass --colmap_matcher exhaustive explicitly, because colmap2nerf.py defaults to
sequential, which is meant for video. transforms.json also stores the distortion
coefficients, but the NeRF loader uses only the pinhole intrinsics. COLMAP is not fully
deterministic, so a new run gives slightly different poses from ours.

Step 3: transforms_val.json
---------------------------
The evaluation reads the pose and the intrinsics of the held-out view from
transforms_val.json. Write it from transforms.json in the NeRF folder of step 2:
    python scripts/process_llff_data.py ../datasets/nerf_llff_data/fern1 --only val
It copies the camera fields of transforms.json and keeps only the held-out frames.
transforms.json is not changed.

Other option
------------
    --only views    only write example_test_views.json into --out. The 2DGS
                    preprocessing uses it for the <scene>_undistorted folder.
"""
import argparse
import json
import os
import shutil
import sys

from PIL import Image

# The one view per scene with an NVOS ground-truth mask (datasets/nvos-data/llff/masks/<scene>/).
# horns_center and horns_left share the same view.
NVOS_TEST_VIEWS = {
    "fern": "IMG_4027",
    "flower": "IMG_2962",
    "fortress": "IMG_1800",
    "horns": "DJI_20200223_163024_597",
    "leaves": "IMG_2997",
    "orchids": "IMG_4480",
    "trex": "DJI_20200223_163619_411",
}

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def listImages(folder):
    """Sorted image file names in a folder (empty list if the folder does not exist)."""
    if not os.path.isdir(folder):
        return []
    return sorted(n for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXTS))


def namesMatch(imagesDir, images4Dir):
    """True if the released images_4/ uses the same file names (without extension) as images/."""
    stems = lambda names: {os.path.splitext(n)[0] for n in names}
    released = listImages(images4Dir)
    return len(released) > 0 and stems(released) == stems(listImages(imagesDir))


def downsample(srcDir, dstDir, factor):
    """Downsample every image by `factor` with Lanczos, keeping the file name and the EXIF data."""
    for name in listImages(srcDir):
        with Image.open(os.path.join(srcDir, name)) as img:
            exif = img.info.get("exif")
            small = img.resize((img.width // factor, img.height // factor), Image.LANCZOS)
            small.save(os.path.join(dstDir, name), **({"exif": exif} if exif else {}))
        print(f"[process_llff_data] {name}: {img.width}x{img.height} -> {small.width}x{small.height}")


def writeTestViews(outDir, viewName):
    """Write example_test_views.json with the held-out view (file name without extension)."""
    path = os.path.join(outDir, "example_test_views.json")
    with open(path, "w") as f:
        json.dump({"test_view_list": [viewName]}, f, indent=4)
    print(f"[process_llff_data] Wrote {path} with test view {viewName}")


def frameStem(frame):
    """Image file name of a transforms.json frame, without folder and extension."""
    return os.path.splitext(os.path.basename(frame["file_path"]))[0]


def writeValTransforms(outDir):
    """Write transforms_val.json with the camera fields of transforms.json and only the held-out frames."""
    transformsPath = os.path.join(outDir, "transforms.json")
    viewsPath = os.path.join(outDir, "example_test_views.json")
    for path in (transformsPath, viewsPath):
        if not os.path.exists(path):
            sys.exit(f"[process_llff_data] {path} not found. Pass the NeRF folder that holds transforms.json, "
                     f"e.g. ../datasets/nerf_llff_data/fern1, after running steps 1 and 2 (see the header of this script).")
    with open(transformsPath) as f:
        transforms = json.load(f)
    with open(viewsPath) as f:
        testViews = set(json.load(f)["test_view_list"])

    valFrames = [frame for frame in transforms["frames"] if frameStem(frame) in testViews]
    missing = sorted(testViews - {frameStem(frame) for frame in valFrames})
    if missing:
        sys.exit(f"[process_llff_data] {transformsPath} has no frame for the test views {missing}. "
                 f"Keep every frame in transforms.json and check that images_4/ uses the original names.")

    valTransforms = {key: value for key, value in transforms.items() if key != "frames"}
    valTransforms["frames"] = valFrames
    path = os.path.join(outDir, "transforms_val.json")
    with open(path, "w") as f:
        json.dump(valTransforms, f, indent=2)
    print(f"[process_llff_data] Wrote {path} with {len(valFrames)} held-out frame(s). transforms.json is unchanged.")


def main():
    parser = argparse.ArgumentParser(description="Build images_4/ and example_test_views.json for an LLFF scene.")
    parser.add_argument("scene_dir", type=str, help="original LLFF scene folder, e.g. ../datasets/nerf_llff_data/fern. "
                        "With --only val: the NeRF folder that holds transforms.json, e.g. ../datasets/nerf_llff_data/fern1")
    parser.add_argument("--out", type=str, default=None, help="output folder (default: <scene_dir>1)")
    parser.add_argument("--factor", type=int, default=4, help="downsampling factor (default: 4)")
    parser.add_argument("--test_view", type=str, default=None, help="held-out view name without extension (default: the NVOS view)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing <out>/images_4")
    parser.add_argument("--only", choices=["views", "val"], default=None,
                        help="views: only write example_test_views.json. val: only write transforms_val.json (step 3)")
    args = parser.parse_args()

    sceneDir = os.path.normpath(args.scene_dir)
    sceneName = os.path.basename(sceneDir)
    outDir = args.out if args.out else sceneDir + "1"
    imagesDir = os.path.join(sceneDir, "images")
    released4Dir = os.path.join(sceneDir, f"images_{args.factor}")
    out4Dir = os.path.join(outDir, f"images_{args.factor}")
    testView = args.test_view if args.test_view else NVOS_TEST_VIEWS.get(sceneName)

    if args.only == "val":
        # Step 3 runs on the NeRF folder itself, so no "1" is appended here.
        writeValTransforms(args.out if args.out else sceneDir)
        return
    if args.only == "views":
        if testView is None:
            sys.exit(f"[process_llff_data] No NVOS view known for '{sceneName}'. Pass --test_view.")
        os.makedirs(outDir, exist_ok=True)
        writeTestViews(outDir, testView)
        return

    if not listImages(imagesDir):
        sys.exit(f"[process_llff_data] No images found in {imagesDir}")
    if listImages(out4Dir):
        if not args.overwrite:
            sys.exit(f"[process_llff_data] {out4Dir} is not empty. Pass --overwrite to replace it.")
        shutil.rmtree(out4Dir)

    os.makedirs(outDir, exist_ok=True)
    if namesMatch(imagesDir, released4Dir):
        print(f"[process_llff_data] {released4Dir} already uses the original names, copying it.")
        shutil.copytree(released4Dir, out4Dir)
    else:
        print(f"[process_llff_data] Downsampling {imagesDir} by {args.factor} into {out4Dir}.")
        os.makedirs(out4Dir, exist_ok=True)
        downsample(imagesDir, out4Dir, args.factor)

    if testView is None:
        print(f"[process_llff_data] WARNING: no NVOS view known for '{sceneName}'. "
              f"Pass --test_view to write example_test_views.json.")
    else:
        writeTestViews(outDir, testView)


if __name__ == "__main__":
    main()
