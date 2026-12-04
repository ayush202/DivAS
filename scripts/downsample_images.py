#!/usr/bin/env python3
"""
Make the downsampled image folders (images_2/, images_4/, ...) of a scene with Pillow.

This is a pure Python replacement for the ImageMagick commands
    cp images/* images_2/ && mogrify -resize 50% images_2/*
    cp images/* images_4/ && mogrify -resize 25% images_4/*
for machines where ImageMagick is not installed and cannot be installed without root.
It follows what mogrify does by default when it shrinks a photo:
    * Lanczos filter (support 3), applied to the stored pixel values,
    * output size rounded half up, e.g. 50% of 2965 rows gives 1483 rows,
    * a JPEG keeps the quantization tables and chroma subsampling of its source,
      so its quality does not change,
    * EXIF data is kept, and the file names and formats are unchanged.
The result is close to the mogrify output but not byte identical, since the two
libraries implement the filter differently (see the README).

Usage (from the repository root):
    python scripts/downsample_images.py ../datasets/nerf_llff_data/fern_undistorted
    python scripts/downsample_images.py <scene> --factors 2 4 8 --out <other folder>
"""
import argparse
import math
import os
import sys

from PIL import Image, JpegImagePlugin

imageExtensions = (".jpg", ".jpeg", ".png")


def roundHalfUp(x):
    return int(math.floor(x + 0.5))


def downsampleImage(srcPath, dstPath, factor):
    with Image.open(srcPath) as src:
        width, height = src.size
        size = (max(1, roundHalfUp(width / factor)), max(1, roundHalfUp(height / factor)))
        small = src.convert("RGB") if src.mode not in ("RGB", "RGBA", "L") else src
        small = small.resize(size, Image.LANCZOS)
        saveArgs = {}
        if src.info.get("exif"):
            saveArgs["exif"] = src.info["exif"]
        if src.format == "JPEG":
            saveArgs["qtables"] = src.quantization
            saveArgs["subsampling"] = JpegImagePlugin.get_sampling(src)
        small.save(dstPath, format=src.format, **saveArgs)
    return size


def downsampleFolder(srcDir, dstDir, factor, overwrite):
    names = sorted(n for n in os.listdir(srcDir) if n.lower().endswith(imageExtensions))
    if not names:
        sys.exit(f"No images found in {srcDir}")
    if os.path.isdir(dstDir) and os.listdir(dstDir) and not overwrite:
        sys.exit(f"{dstDir} is not empty. Pass --overwrite to replace its images.")
    os.makedirs(dstDir, exist_ok=True)
    for name in names:
        size = downsampleImage(os.path.join(srcDir, name), os.path.join(dstDir, name), factor)
    print(f"{dstDir}: {len(names)} images, {size[0]} x {size[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", help="scene folder that contains the full-resolution images")
    parser.add_argument("--images", default="images", help="name of the full-resolution folder (default: images)")
    parser.add_argument("--factors", type=int, nargs="+", default=[2, 4], help="downsampling factors (default: 2 4)")
    parser.add_argument("--out", default=None, help="parent folder of the outputs (default: the scene folder)")
    parser.add_argument("--overwrite", action="store_true", help="replace the images of existing output folders")
    args = parser.parse_args()

    srcDir = os.path.join(args.scene, args.images)
    if not os.path.isdir(srcDir):
        sys.exit(f"{srcDir} does not exist")
    outRoot = args.out or args.scene
    for factor in args.factors:
        downsampleFolder(srcDir, os.path.join(outRoot, f"images_{factor}"), factor, args.overwrite)


if __name__ == "__main__":
    main()
