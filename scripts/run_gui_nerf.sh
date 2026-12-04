#! /bin/bash
# Launch the DivAS GUI on a trained NeRF. Run from the repository root: bash scripts/run_gui_nerf.sh

# ---------------- User settings ----------------
DATA_TYPE="mip"        # llff (forward-facing LLFF scenes) or mip (Mip-NeRF 360 scenes)
LLFF_BOUND=32           # llff only. {trex: 32, fern: 2, fortress: 4, orchids: 4, horns: 8}

EXPERIMENT_FOLDER="experiments/360_scenes/garden/exp_1"
DATASET_FOLDER_ROOT="../datasets/360_scenes"
DATASET_SCENE="garden" #1 suffix for llff scenes in case of NeRF e.g. horns1, trex1
# -----------------------------------------------

INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/${DATASET_SCENE}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The data type decides which hash grid encoder is loaded and which scene flags are used.
case "${DATA_TYPE}" in
    llff)
        ENCODER_DIR="LLFF_encoder"
        DATA_FLAGS=(--data_type llff --bound ${LLFF_BOUND} --downscale 1 --cuda_ray --fp16)
        ;;
    mip)
        ENCODER_DIR="MIP_encoder"
        # --enable_cam_center is needed for advanced pose normalization
        DATA_FLAGS=(--data_type mip --contract --bound 128 --downscale 4 --enable_cam_center --enable_fibonacci_sphere)
        ;;
    *)
        echo "Unknown DATA_TYPE '${DATA_TYPE}'. Set it to llff or mip at the top of this script."
        exit 1
        ;;
esac

# Repository root makes `files.*` importable. The encoder folder (first on the path) provides the
# gridencoder wrapper and its prebuilt kernel, so both variants must be built once (see README).
export PYTHONPATH="${REPO_ROOT}/${ENCODER_DIR}:${REPO_ROOT}/${ENCODER_DIR}/gridencoder:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

./scripts/gpu_logger.sh . &  # Run in background
PID=$!                       # Save Process ID

CUDA_VISIBLE_DEVICES=0 python files/code_files/mygui.py ${INSTASEG_DATA_PATH} \
--workspace ${EXPERIMENT_FOLDER} \
--freeze_nerf \
--enable_centroid \
--test_view_path "${INSTASEG_DATA_PATH}/example_test_views.json" \
"${DATA_FLAGS[@]}" > log.txt

kill $PID                    # Stop logging when the GUI closes

#--cumulative_weight  0.75\ for ablation
