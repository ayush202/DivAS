#! /bin/bash
# Train the NeRF backbone on one scene. Run from the repository root: bash scripts/train_nerf.sh

# ---------------- User settings ----------------
DATA_TYPE="mip"       # llff (forward-facing LLFF scenes) or mip (Mip-NeRF 360 scenes)
LLFF_BOUND=32           # llff only, the scene's --aabb_scale. {fern: 2, fortress: 4, horns: 8, orchids: 4, trex: 32}

EXPERIMENT_FOLDER="experiments/360_scenes/garden/exp_1"
DATASET_FOLDER_ROOT="../datasets/360_scenes"
DATASET_SCENE="garden"                  # LLFF: the <scene>1 folder from the README pre-processing
TEST_VIEWS="example_test_views.json"   # held-out views in the scene folder, never used for training
# -----------------------------------------------

INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/${DATASET_SCENE}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The data type decides which hash grid encoder is loaded and which scene flags are used.
case "${DATA_TYPE}" in
    llff)
        ENCODER_DIR="LLFF_encoder"
        DATA_FLAGS=(--data_type llff --bound ${LLFF_BOUND} --downscale 1 --cuda_ray --fp16 --iters 25000)
        ;;
    mip)
        ENCODER_DIR="MIP_encoder"
        # --enable_cam_center is needed for advanced pose normalization
        DATA_FLAGS=(--data_type mip --contract --bound 128 --downscale 4 --enable_cam_center --iters 20000)
        ;;
    *)
        echo "Unknown DATA_TYPE '${DATA_TYPE}'. Set it to llff or mip at the top of this script."
        exit 1
        ;;
esac

# Repository root makes `files.*` importable. The encoder folder (first on the path) provides the
# gridencoder wrapper and its prebuilt kernel, so both variants must be built once (see README).
export PYTHONPATH="${REPO_ROOT}/${ENCODER_DIR}:${REPO_ROOT}/${ENCODER_DIR}/gridencoder:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "${EXPERIMENT_FOLDER}"
./scripts/gpu_logger.sh "${EXPERIMENT_FOLDER}" &  # Run in background
PID=$!                                            # Save Process ID

OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0 python main_nerf.py ${INSTASEG_DATA_PATH} \
--workspace ${EXPERIMENT_FOLDER} \
--test_view_path "${INSTASEG_DATA_PATH}/${TEST_VIEWS}" \
"${DATA_FLAGS[@]}"

kill $PID                                         # Stop logging when training finishes
