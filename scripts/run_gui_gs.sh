#! /bin/bash

EXPERIMENT_FOLDER="../3D_Segmentation/2d-gaussian-splatting/output/360_scenes/garden"
DATASET_FOLDER_ROOT="../3D_Segmentation/datasets/360_scenes"
DATASET_SCENE="garden"

INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/${DATASET_SCENE}"

./scripts/gpu_logger.sh . &  # Run in background
PID=$!             # Save Process ID

CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0 python files/code_files/mygui.py ${INSTASEG_DATA_PATH} \
--workspace ${EXPERIMENT_FOLDER} \
--backbone 2dgs \
--data_type mip \
--enable_fibonacci_sphere \
--enable_centroid > ${EXPERIMENT_FOLDER}/log_${DATASET_SCENE}.txt

#--enable_fibonacci_sphere \
kill $PID          # Stop logging when training finishes


#MIP Configs
#--data_type mip \
#--enable_fibonacci_sphere \
#--enable_centroid \

#LLFF Configs
#--data_type llff \
#--enable_centroid \


#--cumulative_weight  0.75\ for ablation