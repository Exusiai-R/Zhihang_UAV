#!/usr/bin/env bash
# Collect a close-range, team-clone-only training supplement.  This script
# never moves official Gazebo models and never invokes scoring topics.
set -Eeuo pipefail

TEAM_WS=/home/exusiai/Desktop/zhihang_team_ws
DEPLOY=/home/exusiai/Desktop/deploy_zhihang.sh
PROFILE=${1:-suv_red_near}
TARGET_COUNT=${2:-240}
RUN_ID=${3:-"${PROFILE}_$(date -u +%Y%m%dT%H%M%SZ)"}
LAYOUT_ATTEMPT=${4:-0}
DATASET_ROOT=${DATASET_ROOT:-"$TEAM_WS/output/dataset_specialized/$RUN_ID"}
LOG_ROOT="$DATASET_ROOT/logs"
MISSION_CONFIG="$TEAM_WS/src/zhihang_perception_dataset/config/specialized_suv_red_mission.yaml"
TOKEN=GENERATE_DATASET_ONLY

case "$PROFILE" in
  suv_near|person_red_near|suv_red_near) ;;
  *) echo "profile must be suv_near, person_red_near, or suv_red_near" >&2; exit 2 ;;
esac
[[ "$TARGET_COUNT" =~ ^[1-9][0-9]*$ ]] || { echo "target_count must be a positive integer" >&2; exit 2; }

mkdir -p "$LOG_ROOT"
available_kib=$(df -Pk "$TEAM_WS" | awk 'NR==2 {print $4}')
if (( available_kib < 16 * 1024 * 1024 )); then
  echo "refusing collection: less than 16 GiB free before takeoff" >&2
  exit 3
fi

source /opt/ros/noetic/setup.bash
source "$TEAM_WS/devel/setup.bash"

cleanup() {
  local code=$?
  if [[ -n ${collector_pid:-} ]]; then kill "$collector_pid" 2>/dev/null || true; fi
  if [[ -n ${motion_pid:-} ]]; then kill "$motion_pid" 2>/dev/null || true; fi
  if [[ -n ${mission_pid:-} ]]; then kill "$mission_pid" 2>/dev/null || true; fi
  if [[ -n ${watchdog_pid:-} ]]; then kill "$watchdog_pid" 2>/dev/null || true; fi
  wait ${collector_pid:-} ${motion_pid:-} ${mission_pid:-} ${watchdog_pid:-} 2>/dev/null || true
  "$DEPLOY" stop >/dev/null 2>&1 || true
  exit "$code"
}
trap cleanup EXIT INT TERM

completion_marker="$DATASET_ROOT/collector_success.json"
rm -f "$completion_marker"
"$DEPLOY" stop
"$DEPLOY" start

roslaunch zhihang_single_uav safety_watchdog.launch \
  enable_watchdog:=true watchdog_authorization:=GUARD_STANDARD_VTOL_0 \
  >"$LOG_ROOT/watchdog.log" 2>&1 & watchdog_pid=$!
roslaunch zhihang_single_uav single_uav.launch \
  config:="$MISSION_CONFIG" enable_control:=true allow_arm:=true \
  control_authorization:=ARM_STANDARD_VTOL_0 require_pipeline_health:=false \
  >"$LOG_ROOT/mission.log" 2>&1 & mission_pid=$!
roslaunch zhihang_perception_dataset flight_collection.launch \
  clone_profile:="$PROFILE" run_id:="$RUN_ID" target_count:="$TARGET_COUNT" \
  output_root:="$DATASET_ROOT" offline_truth_authorization:="$TOKEN" \
  minimum_free_gib:=16 require_visible_targets:=true minimum_target_pixels:=12 \
  layout_attempt:="$LAYOUT_ATTEMPT" \
  completion_marker:="$completion_marker" \
  >"$LOG_ROOT/collector.log" 2>&1 & collector_pid=$!
if [[ "$PROFILE" == "suv_red_near" ]]; then
  rosrun zhihang_perception_dataset move_specialized_targets.py \
    _dataset_motion_authorization:="$TOKEN" _motion_profile:=suv_red_patrol \
    >"$LOG_ROOT/motion.log" 2>&1 & motion_pid=$!
fi

python3 - <<'PY'
import json
import time
import rospy
from std_msgs.msg import Bool, String
rospy.init_node("specialized_collection_ready", anonymous=True, disable_signals=True)
deadline = time.monotonic() + 180
while time.monotonic() < deadline and not rospy.is_shutdown():
    try:
        watchdog = rospy.wait_for_message("/team/single_uav/watchdog/ready", Bool, timeout=2).data
        collector = rospy.wait_for_message("/team/dataset/flight_collector_ready", Bool, timeout=2).data
        status = json.loads(rospy.wait_for_message("/team/single_uav/status", String, timeout=2).data)
        if watchdog and collector and status.get("preflight_ready") and status.get("preflight_stable_sec", 0) >= 2:
            raise SystemExit(0)
    except (rospy.ROSException, ValueError):
        pass
raise SystemExit("specialized collection readiness timed out")
PY

response=$(rosservice call /team/single_uav/start)
grep -q 'success: True' <<<"$response" || { echo "$response" >&2; exit 4; }
wait "$collector_pid"; collector_pid=

python3 - "$completion_marker" "$RUN_ID" "$TARGET_COUNT" "$PROFILE" <<'PY'
import json
import sys
from pathlib import Path
path, run_id, target, profile = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
if not path.exists(): raise SystemExit("collector exited without success marker")
p = json.loads(path.read_text())
if (p.get("run_id") != run_id or p.get("target_count") != target or p.get("written") != target
        or p.get("mission_state") != "COMPLETE" or p.get("armed") or p.get("landed_state") != 1):
    raise SystemExit("invalid collection completion: " + repr(p))
Path(path.parent / "specialized_manifest.json").write_text(json.dumps({
    "run_id": run_id, "clone_profile": profile, "target_count": target,
    "authorization": "GENERATE_DATASET_ONLY", "formal_competition_use": False,
    "official_models_modified": False, "motion_profile": "suv_red_patrol",
    "status": "complete"}, indent=2) + "\n")
PY

echo "specialized collection complete: $DATASET_ROOT"
