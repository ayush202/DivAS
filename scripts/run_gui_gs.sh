#! /bin/bash
# Launch the DivAS GUI on a trained 2DGS model. Run from the repository root: bash scripts/run_gui_gs.sh

# ---------------- User settings ----------------
DATA_TYPE="mip"        # llff (forward-facing LLFF scenes) or mip (Mip-NeRF 360 scenes)

EXPERIMENT_FOLDER="./2d-gaussian-splatting/output/360_scenes/bonsai"
DATASET_FOLDER_ROOT="../datasets/360_scenes"
DATASET_SCENE="bonsai"
# -----------------------------------------------

INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/${DATASET_SCENE}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The data type decides the scene flags. The GUI also imports the NeRF code at startup,
# so a grid encoder must be on the path even for 2DGS. Either variant works for 2DGS.
case "${DATA_TYPE}" in
    llff)
        ENCODER_DIR="LLFF_encoder"
        DATA_FLAGS=(--data_type llff --enable_centroid)
        ;;
    mip)
        ENCODER_DIR="MIP_encoder"
        DATA_FLAGS=(--data_type mip --enable_fibonacci_sphere --enable_centroid)
        ;;
    *)
        echo "Unknown DATA_TYPE '${DATA_TYPE}'. Set it to llff or mip at the top of this script."
        exit 1
        ;;
esac

# Repository root makes `files.*` importable. The encoder folder provides the gridencoder
# wrapper and its prebuilt kernel (see README). The 2DGS code is found by files/gsroot.py.
export PYTHONPATH="${REPO_ROOT}/${ENCODER_DIR}:${REPO_ROOT}/${ENCODER_DIR}/gridencoder:${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

./scripts/gpu_logger.sh . &  # Run in background
PID=$!                       # Save Process ID

CUDA_VISIBLE_DEVICES=0 python files/code_files/mygui.py ${INSTASEG_DATA_PATH} \
--workspace ${EXPERIMENT_FOLDER} \
--backbone 2dgs \
"${DATA_FLAGS[@]}" > ${EXPERIMENT_FOLDER}/log_${DATASET_SCENE}.txt

kill $PID                    # Stop logging when the GUI closes

#--cumulative_weight 0.75 for ablation
