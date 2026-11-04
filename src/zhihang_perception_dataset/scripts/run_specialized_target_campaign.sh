#!/usr/bin/env bash
# Five independent real-flight collection runs.  Each run is a separate scene
# seed and is retained independently; no neighbouring frames are split apart.
set -Eeuo pipefail

TEAM_WS=/home/exusiai/Desktop/zhihang_team_ws
FRAMES_PER_RUN=${1:-200}
RUNS=${2:-5}
[[ "$FRAMES_PER_RUN" =~ ^[1-9][0-9]*$ && "$RUNS" =~ ^[1-9][0-9]*$ ]] || {
  echo "usage: $0 [frames_per_run] [runs]" >&2; exit 2; }
(( RUNS <= 10 )) || { echo "runs must not exceed 10" >&2; exit 2; }

for index in $(seq 1 "$RUNS"); do
  run_id="suv_red_real_${index}_$(date -u +%Y%m%dT%H%M%SZ)"
  echo "=== specialized real-view run $index/$RUNS: $run_id ==="
  "$TEAM_WS/src/zhihang_perception_dataset/scripts/run_specialized_target_collection.sh" \
    suv_red_near "$FRAMES_PER_RUN" "$run_id" "$index"
done
echo "campaign complete: $RUNS runs x $FRAMES_PER_RUN frames"
