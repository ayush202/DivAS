EXPERIMENT_FOLDER="experiments/360_scenes/bonsai/exp_4"
DATASET_FOLDER_ROOT="../datasets/360_scenes"
DATASET_SCENE="bonsai"
INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/${DATASET_SCENE}"

CUDA_VISIBLE_DEVICES=2 python files/code_files/evaluation.py ${INSTASEG_DATA_PATH} \
--workspace ${EXPERIMENT_FOLDER} \
--render_trajectory "./trajectory_files/trajectory.json" \
--H 520 \
--W 780