#! /bin/bash
# Train the 2DGS backbone on one scene. Run from the repository root: bash scripts/train_gs.sh

# ---------------- User settings ----------------
DATASET_FOLDER_ROOT="../datasets/360_scenes"   # ../datasets/nerf_llff_data, ../datasets/360_scenes or ../datasets/360-USID
DATASET_SCENE="bonsai"                   # LLFF: the <scene>_undistorted folder. Mip-NeRF 360 and 360-USID: the scene folder
IMAGES="images_4"                                  # images_4 for LLFF and Mip-NeRF 360, images for 360-USID (full resolution)
TEST_VIEWS="example_test_views.json"               # held-out views in the scene folder, never used for training
OUTPUT_DIR="./2d-gaussian-splatting/output/360_scenes/bonsai"
# -----------------------------------------------

mkdir -p "${OUTPUT_DIR}"

chmod +x ./scripts/gpu_logger.sh
./scripts/gpu_logger.sh "${OUTPUT_DIR}" &  # Run in background
PID=$!                                     # Save Process ID

# The same flags are used for every data type. Only the image folder differs.
time python 2d-gaussian-splatting/train.py \
-s ${DATASET_FOLDER_ROOT}/${DATASET_SCENE} \
-m ${OUTPUT_DIR} \
--images ${IMAGES} \
--eval \
--test_split_json ${TEST_VIEWS}

kill $PID                                  # Stop logging when training finishes
