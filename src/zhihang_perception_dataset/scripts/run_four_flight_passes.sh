#!/usr/bin/env bash
set -Eeuo pipefail

TEAM_WS=/home/exusiai/Desktop/zhihang_team_ws
DEPLOY=/home/exusiai/Desktop/deploy_zhihang.sh
DATASET="$TEAM_WS/output/datasets/zhihang_v1"
LOG_ROOT="$TEAM_WS/output/datasets/flight_logs"
TOKEN=GENERATE_DATASET_ONLY
START_RUN="${START_RUN:-0}"
END_RUN="${END_RUN:-3}"
TARGET_PER_RUN="${TARGET_PER_RUN:-600}"
MISSION_CONFIG="${MISSION_CONFIG:-$TEAM_WS/src/zhihang_perception_dataset/config/dataset_flight_mission.yaml}"
HEADLESS="${HEADLESS:-false}"
TERMINAL_TIMEOUT="${TERMINAL_TIMEOUT:-1200}"
LAYOUT_ATTEMPT="${LAYOUT_ATTEMPT:-0}"

mkdir -p "$LOG_ROOT"
source /opt/ros/noetic/setup.bash
source "$TEAM_WS/devel/setup.bash"

cleanup() {
  "$DEPLOY" stop >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

for ((run=START_RUN; run<=END_RUN; run++)); do
  run_id="run${run}"
  run_log="$LOG_ROOT/$run_id"
  mkdir -p "$run_log"
  completion_marker="$run_log/collector_success.json"
  rm -f "$completion_marker"
  "$DEPLOY" stop
  if [[ "$HEADLESS" == "true" ]]; then
    "$DEPLOY" start --headless
  else
    "$DEPLOY" start
  fi

  roslaunch zhihang_single_uav safety_watchdog.launch \
    enable_watchdog:=true watchdog_authorization:=GUARD_STANDARD_VTOL_0 \
    >"$run_log/watchdog.log" 2>&1 &
  watchdog_pid=$!
  roslaunch zhihang_single_uav single_uav.launch \
    config:="$MISSION_CONFIG" \
    enable_control:=true allow_arm:=true control_authorization:=ARM_STANDARD_VTOL_0 \
    >"$run_log/mission.log" 2>&1 &
  mission_pid=$!

  roslaunch zhihang_perception_dataset flight_collection.launch \
    run_id:="$run_id" target_count:="$TARGET_PER_RUN" output_root:="$DATASET" \
    offline_truth_authorization:="$TOKEN" terminal_timeout:="$TERMINAL_TIMEOUT" \
    layout_attempt:="$LAYOUT_ATTEMPT" \
    completion_marker:="$completion_marker" \
    >"$run_log/collector.log" 2>&1 &
  collector_pid=$!

  python3 - <<'PY'
import json
import time
import rospy
from std_msgs.msg import Bool, String
rospy.init_node("flight_pass_readiness_gate", anonymous=True, disable_signals=True)
deadline = time.monotonic() + 180.0
while time.monotonic() < deadline and not rospy.is_shutdown():
    try:
        ready = rospy.wait_for_message("/team/single_uav/watchdog/ready", Bool, timeout=2.0).data
        collector_ready = rospy.wait_for_message(
            "/team/dataset/flight_collector_ready", Bool, timeout=2.0).data
        status = json.loads(rospy.wait_for_message("/team/single_uav/status", String, timeout=2.0).data)
        if (ready and collector_ready and status.get("preflight_ready")
                and status.get("preflight_stable_sec", 0.0) >= 2.0):
            raise SystemExit(0)
    except (rospy.ROSException, ValueError):
        pass
raise SystemExit("flight readiness gate timed out")
PY

  response="$(rosservice call /team/single_uav/start)"
  grep -q 'success: True' <<<"$response" || {
    printf '%s\n' "$response" >&2
    exit 2
  }
  wait "$collector_pid"
  python3 - "$completion_marker" "$run_id" "$TARGET_PER_RUN" <<'PY'
import json
import sys
from pathlib import Path
path, run_id, target = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
if not path.exists():
    raise SystemExit("collector exited without a success marker")
payload = json.loads(path.read_text())
if (payload.get("run_id") != run_id or payload.get("target_count") != target
        or payload.get("written") != target or payload.get("mission_state") != "COMPLETE"
        or payload.get("armed") or payload.get("landed_state") != 1):
    raise SystemExit("invalid collector success marker: " + repr(payload))
PY
  kill "$mission_pid" "$watchdog_pid" 2>/dev/null || true
  wait "$mission_pid" "$watchdog_pid" 2>/dev/null || true
  "$DEPLOY" stop
done

trap - EXIT INT TERM
echo "selected flight-domain passes completed"
