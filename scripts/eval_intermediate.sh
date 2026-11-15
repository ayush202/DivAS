#!/usr/bin/env bash
# ================================================================
#  Intermediate-checkpoint IoU sweep
#  Run from the torch-ngp root:   bash scripts/eval_intermediate.sh
#
#  Walks every intermediate checkpoint of one interactive run,
#  renders its binary masks through scripts/eval.py, scores them
#  through scripts/evaluate_seg.sh, and writes one CSV row per
#  processed view (clicks + mean IoU) for the IoU-vs-view and
#  IoU-vs-clicks curves.
#
#  Assumes scripts/eval.py and scripts/evaluate_seg.sh are ALREADY
#  configured for the scene named below. The worker aborts if they
#  disagree with SCENE / WORKSPACE rather than scoring the wrong
#  ground truth.
# ================================================================

# --- Which run to evaluate ---
SCENE="room_chair"
WORKSPACE="../2d-gaussian-splatting/output/360_scenes/${SCENE}"
RUN_ID="20260920-213624"

# --- Backbone passed through to eval.py ("2dgs" or "nerf") ---
BACKBONE="2dgs"

# --- Output ---
OUT_CSV="${WORKSPACE}/intermediate_checkpoints/${RUN_ID}/iou_curve.csv"
# ================================================================

set -e

python scripts/_eval_intermediate_core.py \
    --workspace "${WORKSPACE}" \
    --run_id    "${RUN_ID}" \
    --scene     "${SCENE}" \
    --backbone  "${BACKBONE}" \
    --out_csv   "${OUT_CSV}"
