#!/usr/bin/env bash
set -Eeuo pipefail

TEAM_WS=/home/exusiai/Desktop/zhihang_team_ws
PKG="$TEAM_WS/src/zhihang_perception_dataset"
ROOT="$TEAM_WS/output/datasets/zhihang_v1"
LOG_ROOT="$TEAM_WS/output/datasets/pipeline_logs"
TOKEN=GENERATE_DATASET_ONLY
mkdir -p "$LOG_ROOT"

count_controlled() {
  find "$ROOT/metadata/records" -maxdepth 1 -type f -name 'controlled_*.json' 2>/dev/null | wc -l
}

source /opt/ros/noetic/setup.bash
source "$TEAM_WS/devel/setup.bash"

while (( $(count_controlled) < 9600 )); do
  if pgrep -u "$UID" -f 'controlled_collection.launch.*target_count:=9600' >/dev/null; then
    sleep 30
    continue
  fi
  roslaunch zhihang_perception_dataset controlled_collection.launch \
    gui:=false target_count:=9600 output_root:="$ROOT" \
    offline_truth_authorization:="$TOKEN" \
    >>"$LOG_ROOT/controlled.log" 2>&1
done

while pgrep -u "$UID" -f 'controlled_collection.launch.*target_count:=9600' >/dev/null; do
  sleep 5
done

"$PKG/scripts/run_four_flight_passes.sh" >>"$LOG_ROOT/flight.log" 2>&1

python3 "$PKG/scripts/finalize_dataset.py" "$ROOT" >"$LOG_ROOT/finalize.json"
python3 "$PKG/scripts/validate_dataset.py" "$ROOT" \
  --expected 12000 --class-balance-tolerance 0.05 >"$LOG_ROOT/validation.json"
python3 "$PKG/scripts/build_audit_subset.py" "$ROOT" \
  --per-class 50 --negatives 100 >"$LOG_ROOT/audit_subset.json"
python3 "$PKG/scripts/package_training_handoff.py" "$ROOT" \
  --output "$TEAM_WS/output/datasets/handoff/zhihang_v1.tar.gz" \
  >"$LOG_ROOT/handoff.json"
date --iso-8601=seconds >"$LOG_ROOT/PIPELINE_AUTOMATION_COMPLETE"
