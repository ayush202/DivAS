EXPERIMENT_FOLDER="experiments/360_scenes/garden/exp_2"
DATASET_FOLDER_ROOT="../datasets/360_scenes"
DATASET_SCENE="garden"
INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/${DATASET_SCENE}"

CUDA_VISIBLE_DEVICES=0 python files/code_files/evaluation.py ${INSTASEG_DATA_PATH} \
--workspace ${EXPERIMENT_FOLDER} \
--H 2078 \
--W 3118


#--H 3001 \
#--W 4002

#--H 2988 \
#--W 3985

#--H 2078 \
#--W 3118
#--render_trajectory ./trajectory_files/trajectory.json \