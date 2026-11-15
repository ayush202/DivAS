chmod +x ./scripts/gpu_logger.sh
SCENE='leaves'
DATASET_FOLDER_ROOT="../datasets/nerf_llff_data"
DATASET_SCENE="leaves_undistorted"
OUTPUT_DIR="../2d-gaussian-splatting/output/llff/$SCENE"

mkdir -p "$OUTPUT_DIR"

./scripts/gpu_logger.sh ${OUTPUT_DIR} &  # Run in background
PID=$!             # Save Process ID

time python ../2d-gaussian-splatting/train.py \
-s ${DATASET_FOLDER_ROOT}/${DATASET_SCENE} \
-m ${OUTPUT_DIR} \
--images images_4 \
--eval \
--test_split_json example_test_views.json


kill $PID          # Stop logging when training finishes