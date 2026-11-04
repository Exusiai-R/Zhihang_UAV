#!/usr/bin/env bash
# Start only the team stack after the five official manual steps are ready.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="remote"
SERVER_URL="${ZH_REMOTE_INFERENCE_URL:-http://192.168.137.1:8765}"
RUNTIME_PYTHON="${ZH_RUNTIME_PYTHON:-$HOME/zhihang_envs/dataset_py38/bin/python3}"
MODEL="$ROOT/train_result/8.11/zhihang_model8_v2_realview_train_result_20260811/models/yolo26s_realview_v2_epoch60.onnx"
MODEL_NAME="yolo26s_realview_v2_epoch60.onnx"
MODEL_SHA="d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9"

usage() {
  printf '%s\n' \
    'Usage: ./scripts/start_team_competition.sh [--backend remote|local-cuda|local-cpu]' \
    '       [--server-url http://HOST:8765] [--python /path/to/python]'
}

while (($#)); do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --server-url) SERVER_URL="$2"; shift 2 ;;
    --python) RUNTIME_PYTHON="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done
case "$BACKEND" in remote|local-cuda|local-cpu) ;; *) usage; exit 2 ;; esac

source /opt/ros/noetic/setup.bash
source "$ROOT/devel/setup.bash"
[[ -x "$RUNTIME_PYTHON" ]] || { echo "Runtime Python is not executable: $RUNTIME_PYTHON" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "Model is missing: $MODEL" >&2; exit 1; }
[[ "$(sha256sum "$MODEL" | awk '{print $1}')" == "$MODEL_SHA" ]] || {
  echo "Model SHA256 mismatch" >&2; exit 1; }

for topic in /gazebo/model_states \
  /standard_vtol_0/mavros/state /standard_vtol_1/mavros/state /standard_vtol_2/mavros/state \
  /standard_vtol_0/mavros/vision_pose/pose /standard_vtol_1/mavros/vision_pose/pose \
  /standard_vtol_2/mavros/vision_pose/pose /gazebo/set_model_states; do
  timeout 5 rostopic echo -n 1 "$topic" >/dev/null 2>&1 || {
    echo "Official prerequisite topic is not live: $topic" >&2; exit 1; }
done
pgrep -af 'rosbag record.*score1' >/dev/null || {
  echo 'Official score1 rosbag recorder is not running; do not take off.' >&2; exit 1; }
if pgrep -af 'truth_sampler_node.py|zhihang_offline_truth_sampler' >/dev/null; then
  echo 'Development truth sampler is running; formal launch refused.' >&2
  exit 1
fi

PERCEPTION_BACKEND="local"
LOCAL_PROVIDER="cpu"
if [[ "$BACKEND" == "remote" ]]; then
  PERCEPTION_BACKEND="remote"
  "$ROOT/scripts/check_upper_host_interface.sh" "$SERVER_URL" >/dev/null
elif [[ "$BACKEND" == "local-cuda" ]]; then
  LOCAL_PROVIDER="cuda"
  "$RUNTIME_PYTHON" - <<'PY'
import onnxruntime as ort
providers = ort.get_available_providers()
if "CUDAExecutionProvider" not in providers:
    raise SystemExit("CUDAExecutionProvider unavailable: {}".format(providers))
print("local CUDA provider ready")
PY
fi

RUN_ID="$(date -u '+%Y%m%dT%H%M%SZ')"
RUN_DIR="$ROOT/output/formal_runs/$RUN_ID"
LATCH="$ROOT/output/score_latches/formal_${RUN_ID}.latch"
mkdir -p "$RUN_DIR" "$(dirname "$LATCH")"
[[ ! -e "$LATCH" ]] || { echo "Score latch already exists: $LATCH" >&2; exit 1; }

# Submission archives intentionally contain no .git directory. Integrity is
# provided by the package SHA256 manifest and the immutable model contract.
REQUIRE_CLEAN="false"

setsid roslaunch zhihang_single_uav three_uav_system.launch \
  python_executable:="$RUNTIME_PYTHON" \
  model_path:="$MODEL" \
  profile_config:="$ROOT/src/zhihang_single_uav/config/single_uav_competition_overrides.yaml" \
  fleet_authorization:=DISPATCH_STANDARD_VTOL_FLEET_012 \
  enable_control:=true allow_arm:=true require_clean_git_for_control:="$REQUIRE_CLEAN" \
  enable_watchdog:=true enable_fleet_interface:=true require_pipeline_health:=true \
  control_authorization_uav0:=ARM_STANDARD_VTOL_0 \
  control_authorization_uav1:=ARM_STANDARD_VTOL_1 \
  control_authorization_uav2:=ARM_STANDARD_VTOL_2 \
  watchdog_authorization_uav0:=GUARD_STANDARD_VTOL_0 \
  watchdog_authorization_uav1:=GUARD_STANDARD_VTOL_1 \
  watchdog_authorization_uav2:=GUARD_STANDARD_VTOL_2 \
  fleet_adapter_authorization_uav0:=ADAPT_STANDARD_VTOL_0 \
  fleet_adapter_authorization_uav1:=ADAPT_STANDARD_VTOL_1 \
  fleet_adapter_authorization_uav2:=ADAPT_STANDARD_VTOL_2 \
  perception_backend:="${PERCEPTION_BACKEND}" local_execution_provider:="${LOCAL_PROVIDER}" \
  remote_server_url:="$SERVER_URL" remote_model_name:="$MODEL_NAME" \
  remote_model_sha256:="$MODEL_SHA" expected_detection_model_sha256:="$MODEL_SHA" \
  enable_score_adapter:=true enable_score_completion_fallback:=false \
  enable_official_score_publish:=true \
  official_score_authorization:=PUBLISH_OFFICIAL_SCORE_ONCE \
  official_score_latch_path:="$LATCH" \
  publish_debug_image:=false record_dataset_images:=false \
  >"$RUN_DIR/team_stack.log" 2>&1 &
STACK_PID=$!

cleanup_grounded_failure() {
  kill -INT -- "-$STACK_PID" 2>/dev/null || true
  wait "$STACK_PID" 2>/dev/null || true
}
trap cleanup_grounded_failure ERR INT TERM

"$RUNTIME_PYTHON" "$ROOT/scripts/wait_fleet_condition.py" ready --timeout 300
response="$(timeout 65 rosservice call /team/fleet/start)"
printf '%s\n' "$response"
grep -Eq '^success:[[:space:]]+True$' <<<"$response" || exit 1

# From this point the aircraft may be airborne. Never auto-kill the control stack.
trap - ERR INT TERM
echo "Fleet dispatched with backend=$BACKEND; log=$RUN_DIR/team_stack.log"
if ! "$RUNTIME_PYTHON" "$ROOT/scripts/wait_fleet_condition.py" complete --timeout 21600; then
  echo 'Fleet did not prove COMPLETE; team stack remains running for manual recovery.' >&2
  exit 1
fi
timeout 30 rostopic echo -n 1 /zhihang2026/static_targets/pose >/dev/null
timeout 30 rostopic echo -n 1 /zhihang2026/dynamic_targets/pose >/dev/null
kill -INT -- "-$STACK_PID" 2>/dev/null || true
wait "$STACK_PID" 2>/dev/null || true
echo 'Team mission complete and score messages observed. Now stop the official environment to close score1.bag.'
