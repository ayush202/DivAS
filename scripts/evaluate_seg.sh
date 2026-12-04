#EXPERIMENT_FOLDER="../3D_Segmentation/torch-ngp/experiments/360_scenes/garden/exp_2"
DATASET_FOLDER_ROOT="../datasets/360_scenes"
DATASET_SCENE="garden"
INSTASEG_DATA_PATH="${DATASET_FOLDER_ROOT}/eval_masks/${DATASET_SCENE}"
#EXPERIMENT_FOLDER="../SANeRF-HQ/experiments/360_scenes/workspace_garden/obj_nerf/${DATASET_SCENE}"
#EXPERIMENT_FOLDER="../SegmentAnythingin3D/logs/nerf_unbounded/${DATASET_SCENE}_chair"
#EXPERIMENT_FOLDER="../isrf_code/logs/nerf_unbounded/${DATASET_SCENE}_piano"
#EXPERIMENT_FOLDER="../gaussian-grouping/output/360_scenes/${DATASET_SCENE}_chair/test/ours_30000/binary_masks"
#EXPERIMENT_FOLDER="../SegAnyGAussians/output/360_usid/${DATASET_SCENE}"
#EXPERIMENT_FOLDER="../SA3D-GS/output/360_scenes/${DATASET_SCENE}"
#EXPERIMENT_FOLDER="../3D_Segmentation/2d-gaussian-splatting/output/360_scenes/${DATASET_SCENE}"
#EXPERIMENT_FOLDER="../2d-gaussian-splatting/output/360_usid/${DATASET_SCENE}"
EXPERIMENT_FOLDER="experiments/360_scenes/${DATASET_SCENE}/exp_1"
CUDA_VISIBLE_DEVICES=0 python files/code_files/evaluate_multiview.py \
--pred_dir "${EXPERIMENT_FOLDER}/results/" \
--gt_dir "${INSTASEG_DATA_PATH}/table_without_vase/" \
#--down #if evaluating at training resolution