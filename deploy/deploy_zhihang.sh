#!/usr/bin/env bash
# 智航 2026 官方仿真环境一键启动器。
# 只在团队工作空间写入日志、PID 状态和可选 rosbag；不修改任何官方文件。
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PX4_ROOT="${PX4_ROOT:-$HOME/PX4_Firmware}"
XTDRONE_ROOT="${XTDRONE_ROOT:-$HOME/XTDrone}"
TEAM_WS="${TEAM_WS:-$HOME/Desktop/zhihang_team_ws}"
OUTPUT_ROOT="${ZH_OUTPUT_ROOT:-$TEAM_WS/output/simulation}"
TEAM_OUTPUT_ROOT="$TEAM_WS/output"
STATE_ROOT="$OUTPUT_ROOT/.runtime"

PX4_LAUNCH="$PX4_ROOT/launch/zhihang2026.launch"
PX4_WORLD="$PX4_ROOT/Tools/sitl_gazebo/worlds/zhihang2026.world"
DOCUMENTED_COMM_SCRIPT="$XTDRONE_ROOT/communication/multi_vehicle_commonication.sh"
INSTALLED_COMM_SCRIPT="$XTDRONE_ROOT/communication/multi_vehicle_communication.sh"
if [[ -f "$DOCUMENTED_COMM_SCRIPT" ]]; then
  COMM_SCRIPT="$DOCUMENTED_COMM_SCRIPT"
else
  # The PDF drops the second "u" in communication.  The official VM actually
  # provides multi_vehicle_communication.sh; do not rename the official file.
  COMM_SCRIPT="$INSTALLED_COMM_SCRIPT"
fi
POSE_SCRIPT="$XTDRONE_ROOT/sensing/pose_ground_truth/get_multi_vehcle_local_pose.sh"
TARGET_SCRIPT="$XTDRONE_ROOT/zhihang2026/model_state.py"
TEAM_SHADOW_LAUNCHER="$TEAM_WS/scripts/launch_team_shadow.sh"
RUNTIME_PYTHON="${ZH_RUNTIME_PYTHON:-$HOME/zhihang_envs/dataset_py38/bin/python3}"
PERCEPTION_MODEL="${ZH_PERCEPTION_MODEL:-$TEAM_WS/train_result/models/yolo26n_best_fp32_960.onnx}"
EXPECTED_MODEL_SHA256="82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b"

COMMAND="competition"
GUI="true"
RECORD_BAG="false"
ALLOW_LOW_DISK="false"
QUALIFICATION_RUN="${ZH_QUALIFICATION_RUN:-false}"
FORCE_STOP="false"
STARTING="false"
RUN_DIR=""
COMPONENTS_FILE="$STATE_ROOT/components.tsv"
CURRENT_RUN_FILE="$STATE_ROOT/current_run"

readonly -a SCORE_TOPICS=(
  /standard_vtol_0/mavros/state
  /standard_vtol_1/mavros/state
  /standard_vtol_2/mavros/state
  /gazebo/model_states
  /xtdrone/standard_vtol_0/cmd
  /xtdrone/standard_vtol_1/cmd
  /xtdrone/standard_vtol_2/cmd
  /zhihang2026/static_targets/pose
  /zhihang2026/dynamic_targets/pose
)

usage() {
  cat <<'EOF'
用法：
  ./deploy_zhihang.sh [competition]
  ./deploy_zhihang.sh start [--headless] [--record]   # 仅开发
  ./deploy_zhihang.sh team-shadow
  ./deploy_zhihang.sh stop
  ./deploy_zhihang.sh stop --force-stop
  ./deploy_zhihang.sh status
  ./deploy_zhihang.sh dry-run [--headless] [--record]

命令：
  competition  正式默认：严格按手册五步启动，并在起飞前录制 score1.bag
  start        仅开发：启动前四步；除非显式 --record，否则不录评分 bag
  team-shadow  在已启动仿真上清理旧感知线程并启动单机感知/定位 shadow
  stop         确认三机均上锁后，停止并清理所有残留比赛仿真进程
  status       只读显示比赛仿真进程、ROS 节点及最近一次日志目录
  dry-run      只做文件/环境预检并显示启动计划，不清理、不启动

选项：
  --headless       Gazebo 不启动 GUI（传给官方 launch 的 gui:=false）
  --record         start 模式也录制 score1.bag
  --allow-low-disk 仅允许 start --record 短测绕过 12 GiB 录包门限
  --force-stop     仿真卡死时跳过上锁确认；正常飞行严禁使用
  -h, --help       显示帮助

说明：
  运行日志只写入 zhihang_team_ws/output/simulation/。评分 bag 严格按手册写为
  ~/XTDrone/zhihang2026/score1.bag；脚本不会改动其他官方文件。
  不带参数时即为 competition。正式比赛不得使用普通 start。
  普通启动/team-shadow 需至少 8 GiB 可用空间；录包或
  ZH_QUALIFICATION_RUN=true 的资格飞行需至少 12 GiB。
EOF
}

log()  { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
ok()   { printf '[%s] [OK] %s\n' "$(date '+%H:%M:%S')" "$*"; }
warn() { printf '[%s] [WARN] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
fail() { printf '[%s] [FAIL] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; return 1; }

parse_args() {
  if (($#)) && [[ "$1" != -* ]]; then
    COMMAND="$1"
    shift
  fi

  case "$COMMAND" in
    start|stop|status|dry-run|team-shadow) ;;
    competition) RECORD_BAG="true" ;;
    help) usage; exit 0 ;;
    *) fail "未知命令：$COMMAND"; usage; exit 2 ;;
  esac

  while (($#)); do
    case "$1" in
      --headless) GUI="false" ;;
      --record) RECORD_BAG="true" ;;
      --allow-low-disk) ALLOW_LOW_DISK="true" ;;
      --force-stop) FORCE_STOP="true" ;;
      -h|--help) usage; exit 0 ;;
      *) fail "未知选项：$1"; usage; exit 2 ;;
    esac
    shift
  done
}

load_clean_environment() {
  # 避免调用者 shell 中损坏或重复的 overlay 污染官方仿真。
  unset ROS_PACKAGE_PATH CMAKE_PREFIX_PATH CATKIN_PREFIX_PATH || true
  unset ROSLISP_PACKAGE_DIRECTORIES PYTHONPATH || true
  unset GAZEBO_PLUGIN_PATH GAZEBO_MODEL_PATH GAZEBO_RESOURCE_PATH || true
  unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION ROS_HOSTNAME || true

  # ROS/PX4 官方 setup 脚本会直接读取尚未定义的环境变量；仅在 source
  # 它们时临时关闭 nounset，完成后立刻恢复本脚本的严格模式。
  set +u
  # shellcheck disable=SC1091
  source /opt/ros/noetic/setup.bash
  if [[ -f "$HOME/catkin_ws/devel/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/catkin_ws/devel/setup.bash"
  fi
  # shellcheck disable=SC1091
  source "$PX4_ROOT/Tools/setup_gazebo.bash" \
    "$PX4_ROOT" "$PX4_ROOT/build/px4_sitl_default" >/dev/null
  set -u

  export ROS_PACKAGE_PATH="$PX4_ROOT:$PX4_ROOT/Tools/sitl_gazebo:${ROS_PACKAGE_PATH:-}"
  export GAZEBO_MODEL_DATABASE_URI=""
  export GAZEBO_MODEL_PATH="$HOME/.gazebo/models:$PX4_ROOT/Tools/sitl_gazebo/models:/usr/share/gazebo-11/models:${GAZEBO_MODEL_PATH:-}"
  export ROS_MASTER_URI="http://127.0.0.1:11311"
  export GAZEBO_MASTER_URI="http://127.0.0.1:11345"
  export ROS_IP="127.0.0.1"
  export IGN_IP="127.0.0.1"
  export NO_PROXY="localhost,127.0.0.1"
  export no_proxy="$NO_PROXY"
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "缺少命令：$1"
}

validate_output_root() {
  local create="${1:-false}" team_ws_resolved allowed_expected allowed_resolved candidate
  require_command realpath
  [[ "$create" == "true" || "$create" == "false" ]] || fail "内部错误：无效输出路径校验模式"

  team_ws_resolved="$(realpath -m -- "$TEAM_WS")"
  allowed_expected="$team_ws_resolved/output"
  allowed_resolved="$(realpath -m -- "$TEAM_OUTPUT_ROOT")"
  [[ "$allowed_resolved" == "$allowed_expected" ]] || fail \
    "团队 output 根目录不得通过符号链接跳转：$TEAM_OUTPUT_ROOT -> $allowed_resolved"

  candidate="$(realpath -m -- "$OUTPUT_ROOT")"
  case "$candidate" in
    "$allowed_resolved"|"$allowed_resolved"/*) ;;
    *) fail "ZH_OUTPUT_ROOT 必须位于团队 output 目录内：$candidate" ;;
  esac

  if [[ "$create" == "true" ]]; then
    mkdir -p -- "$candidate"
    candidate="$(realpath -e -- "$candidate")"
    case "$candidate" in
      "$allowed_resolved"|"$allowed_resolved"/*) ;;
      *) fail "输出目录创建后解析到团队 output 之外：$candidate" ;;
    esac
    [[ -d "$candidate" && ! -L "$candidate" ]] || fail "输出根必须是真实目录：$candidate"
  fi

  OUTPUT_ROOT="$candidate"
  TEAM_OUTPUT_ROOT="$allowed_resolved"
  STATE_ROOT="$OUTPUT_ROOT/.runtime"
  COMPONENTS_FILE="$STATE_ROOT/components.tsv"
  CURRENT_RUN_FILE="$STATE_ROOT/current_run"
}

disk_requirement_gb() {
  local normal="${ZH_MIN_FREE_GB:-8}" recording="${ZH_MIN_RECORD_FREE_GB:-12}"
  [[ "$normal" =~ ^[1-9][0-9]*$ ]] || fail "ZH_MIN_FREE_GB 必须是正整数"
  [[ "$recording" =~ ^[1-9][0-9]*$ ]] || fail "ZH_MIN_RECORD_FREE_GB 必须是正整数"
  ((normal >= 8)) || normal=8
  ((recording >= 12)) || recording=12
  if [[ "$RECORD_BAG" == "true" || "$QUALIFICATION_RUN" == "true" ]]; then
    printf '%s\n' "$recording"
  else
    printf '%s\n' "$normal"
  fi
}

check_disk_capacity() {
  local available_kb minimum_gb minimum_kb
  minimum_gb="$(disk_requirement_gb)"
  available_kb="$(df -Pk "$OUTPUT_ROOT" | awk 'NR==2 {print $4}')"
  [[ "$available_kb" =~ ^[0-9]+$ ]] || fail "无法读取输出目录可用空间：$OUTPUT_ROOT"
  minimum_kb="$((minimum_gb * 1024 * 1024))"
  if ((available_kb < minimum_kb)); then
    if [[
      "$ALLOW_LOW_DISK" == "true"
      && "$COMMAND" == "start"
      && "$RECORD_BAG" == "true"
      && "$QUALIFICATION_RUN" != "true"
    ]]; then
      warn "短测绕过录包门限：可用 $((available_kb / 1024)) MiB，要求 $((minimum_kb / 1024)) MiB"
      return 0
    fi
    fail "磁盘空间不足：可用 $((available_kb / 1024)) MiB，本模式至少要求 $((minimum_kb / 1024)) MiB"
  fi
  ok "磁盘门限通过：可用 $((available_kb / 1024)) MiB，要求至少 ${minimum_gb} GiB"
}

preflight() {
  local path px4_found
  local -a required_files=(
    "$PX4_LAUNCH"
    "$PX4_WORLD"
    "$COMM_SCRIPT"
    "$POSE_SCRIPT"
    "$TARGET_SCRIPT"
  )

  for path in "${required_files[@]}"; do
    [[ -f "$path" ]] || fail "缺少官方文件：$path"
  done
  for path in roslaunch rosnode rostopic rosbag rospack timeout setsid pgrep ps ss flock python3; do
    require_command "$path"
  done

  px4_found="$(rospack find px4 2>/dev/null || true)"
  [[ "$px4_found" == "$PX4_ROOT" ]] || fail \
    "ROS 未解析到预期 PX4 包：期望 $PX4_ROOT，实际 ${px4_found:-空}"
  rospack find gazebo_ros >/dev/null 2>&1 || fail "ROS 无法解析 gazebo_ros"

  python3 - "$PX4_WORLD" <<'PY'
from pathlib import Path
import os
import re
import sys

world = Path(sys.argv[1])
text = world.read_text(encoding="utf-8", errors="ignore")
models = sorted(set(re.findall(r"model://([^/<\s]+)", text)))
roots = [Path(p) for p in os.environ.get("GAZEBO_MODEL_PATH", "").split(":") if p]
missing = [model for model in models if not any((root / model).exists() for root in roots)]
if missing:
    print("[FAIL] world 引用但本地找不到的模型：", ", ".join(missing), file=sys.stderr)
    raise SystemExit(2)
print(f"[OK] world 的 {len(models)} 个 model:// 引用均可本地解析")
PY

  check_disk_capacity
  ok "官方文件、ROS/PX4 包、模型路径和依赖预检通过"
}

# 这些名称/参数只覆盖本次比赛环境。不会清理日志、bag 或任何官方文件。
readonly -a SIM_PROCESS_NAMES=(
  gzserver gzclient px4 mavros_node rosmaster roscore rosout
  robot_state_publisher joint_state_publisher
)
readonly -a SIM_PROCESS_REGEXES=(
  '(^|/)(roslaunch|roscore)( |$)'
  'PX4_Firmware/.*/bin/px4( |$)'
  '(^|/)(gzserver|gzclient)( |$)'
  '(^|[[:space:]/])multi_vehicle_communication\.sh( |$)'
  '(^|[[:space:]/])(vtol_communication|vtol_communication_enhanced)\.py( |$)'
  '(^|[[:space:]/])get_multi_vehcle_local_pose\.sh( |$)'
  '(^|[[:space:]/])get_local_pose\.py( |$)'
  '(^|[[:space:]/])model_state\.py( |$)'
  '(^|/)rosbag/record( |$)'
  '(^|/)rosbag record( |$)'
  'single_uav_mission_node\.py( |$)'
  'safety_watchdog_node\.py( |$)'
  'interface_probe_node\.py( |$)'
  'perception_runtime_node\.py( |$)'
  'central_perception_runtime_node\.py( |$)'
  'remote_perception_runtime_node\.py( |$)'
  'pipeline_health_node\.py( |$)'
  'target_localizer_node\.py( |$)'
  'target_fusion_node\.py( |$)'
  'fleet_control_node\.py( |$)'
  'inference_frame_recorder_node\.py( |$)'
  'truth_sampler_node\.py( |$)'
)

collect_sim_pids() {
  local name regex pid state
  {
    for name in "${SIM_PROCESS_NAMES[@]}"; do
      pgrep -u "$UID" -x "$name" 2>/dev/null || true
    done
    for regex in "${SIM_PROCESS_REGEXES[@]}"; do
      pgrep -u "$UID" -f -- "$regex" 2>/dev/null || true
    done
  } | sort -nu | while read -r pid; do
    [[ -n "$pid" && "$pid" != "$$" && "$pid" != "$PPID" ]] || continue
    state="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    [[ -n "$state" && "$state" != Z* ]] || continue
    printf '%s\n' "$pid"
  done
}

signal_managed_groups() {
  local signal="$1" name pgid log_file member matched sim_pids
  [[ -f "$COMPONENTS_FILE" ]] || return 0
  sim_pids="$(collect_sim_pids)"
  while IFS=$'\t' read -r name pgid log_file; do
    [[ "$pgid" =~ ^[0-9]+$ && "$pgid" != "$$" ]] || continue
    matched="false"
    while read -r member; do
      [[ -n "$member" ]] || continue
      if grep -Fxq "$member" <<<"$sim_pids"; then
        matched="true"
        break
      fi
    done < <(pgrep -g "$pgid" 2>/dev/null || true)
    # 防止过期 PID 文件中的进程组号被系统复用后误伤无关进程。
    [[ "$matched" == "true" ]] && kill -"$signal" -- "-$pgid" 2>/dev/null || true
  done < "$COMPONENTS_FILE"
}

stop_all() {
  local pids="" deadline
  log "清理旧的比赛仿真进程（ROS → TERM → 必要时 KILL）"

  if timeout 2 rosnode list >/dev/null 2>&1; then
    timeout 5 rosnode kill -a >/dev/null 2>&1 || true
  fi

  signal_managed_groups TERM
  pids="$(collect_sim_pids)"
  if [[ -n "$pids" ]]; then
    # shellcheck disable=SC2086
    kill -TERM $pids 2>/dev/null || true
  fi

  deadline=$((SECONDS + 10))
  while ((SECONDS < deadline)); do
    pids="$(collect_sim_pids)"
    [[ -z "$pids" ]] && break
    sleep 0.25
  done

  pids="$(collect_sim_pids)"
  if [[ -n "$pids" ]]; then
    warn "以下残留进程未响应 TERM，将强制结束：$(tr '\n' ' ' <<<"$pids")"
    signal_managed_groups KILL
    # shellcheck disable=SC2086
    kill -KILL $pids 2>/dev/null || true
  fi

  deadline=$((SECONDS + 5))
  while ((SECONDS < deadline)); do
    [[ -z "$(collect_sim_pids)" ]] && break
    sleep 0.2
  done
  pids="$(collect_sim_pids)"
  [[ -z "$pids" ]] || fail "仍存在无法结束的仿真进程：$(tr '\n' ' ' <<<"$pids")"

  # 避免新 roscore/Gazebo master 误接入尚未释放的旧端口。
  deadline=$((SECONDS + 5))
  while ((SECONDS < deadline)); do
    if ! ss -ltn 2>/dev/null | grep -Eq ':(11311|11345)[[:space:]]'; then
      break
    fi
    sleep 0.2
  done
  if ss -ltn 2>/dev/null | grep -Eq ':(11311|11345)[[:space:]]'; then
    ss -ltnp 2>/dev/null | grep -E ':(11311|11345)[[:space:]]' >&2 || true
    fail "ROS/Gazebo master 端口仍被占用"
  fi

  rm -f "$COMPONENTS_FILE" "$CURRENT_RUN_FILE"
  ok "旧进程已清空，ROS/Gazebo master 端口可用"
}

start_component() {
  local name="$1" cwd="$2" log_file="$3" pid
  shift 3
  log "启动 $name；日志：$log_file"
  (
    # 子组件不能继承启动互斥锁，否则主脚本退出后 stop 会一直拿不到锁。
    exec 9>&-
    cd "$cwd"
    exec setsid "$@"
  ) >"$log_file" 2>&1 &
  pid=$!
  printf '%s\t%s\t%s\n' "$name" "$pid" "$log_file" >> "$COMPONENTS_FILE"
  sleep 0.4
  if ! kill -0 "$pid" 2>/dev/null && ! pgrep -g "$pid" >/dev/null 2>&1; then
    tail -n 40 "$log_file" >&2 || true
    fail "$name 启动后立即退出"
  fi
}

wait_for() {
  local timeout_seconds="$1" description="$2" deadline
  shift 2
  deadline=$((SECONDS + timeout_seconds))
  while ((SECONDS < deadline)); do
    if "$@"; then
      ok "$description"
      return 0
    fi
    sleep 1
  done
  fail "等待超时（${timeout_seconds}s）：$description"
}

ros_master_ready() { timeout 2 rosnode list >/dev/null 2>&1; }
topic_has_message() { timeout 3 rostopic echo -n 1 "$1" >/dev/null 2>&1; }
topic_has_message_slow() { timeout 15 rostopic echo -n 1 "$1" >/dev/null 2>&1; }

ensure_safe_to_stop() {
  local index output extended pids
  [[ "$FORCE_STOP" == "true" ]] && {
    warn "已显式启用 --force-stop，跳过三机上锁确认"
    return 0
  }
  pids="$(collect_sim_pids)"
  [[ -z "$pids" ]] && return 0
  ros_master_ready || fail \
    "存在仿真进程但 ROS master 不可查询，无法确认飞机已上锁；仿真确已卡死时使用 --force-stop"
  for index in 0 1 2; do
    output="$(timeout 3 rostopic echo -n 1 "/standard_vtol_${index}/mavros/state" 2>/dev/null || true)"
    [[ -n "$output" ]] || fail \
      "无法读取 standard_vtol_${index} 的 armed 状态；请先完成降落上锁，或仅在仿真卡死时使用 --force-stop"
    grep -Eq '^connected:[[:space:]]+True$' <<<"$output" || fail \
      "standard_vtol_${index} 未连接，无法可靠确认安全停机状态"
    grep -Eq '^armed:[[:space:]]+False$' <<<"$output" || fail \
      "standard_vtol_${index} 尚未上锁，拒绝清理飞控/仿真进程"
    extended="$(timeout 3 rostopic echo -n 1 "/standard_vtol_${index}/mavros/extended_state" 2>/dev/null || true)"
    grep -Eq '^landed_state:[[:space:]]+1$' <<<"$extended" || fail \
      "standard_vtol_${index} 未确认 ON_GROUND，拒绝清理飞控/仿真进程"
  done
  ok "三架无人机均已确认 connected=true、armed=false、ON_GROUND"
}

collect_team_shadow_pids() {
  local regex pid state
  for regex in \
    'perception_stack_uav0\.launch( |$)' \
    'perception_shadow_uav0\.launch( |$)' \
    'remote_runtime_three_uav\.launch( |$)' \
    'perception_runtime_node\.py( |$)' \
    'remote_perception_runtime_node\.py( |$)' \
    'pipeline_health_node\.py( |$)' \
    'target_localizer_node\.py( |$)' \
    'target_fusion_node\.py( |$)'; do
    pgrep -u "$UID" -f -- "$regex" 2>/dev/null || true
  done | sort -nu | while read -r pid; do
    [[ -n "$pid" && "$pid" != "$$" && "$pid" != "$PPID" ]] || continue
    state="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    [[ -n "$state" && "$state" != Z* ]] || continue
    printf '%s\n' "$pid"
  done
}

stop_team_shadow() {
  local pids deadline temporary
  log "清理旧的团队感知与定位线程"
  if ros_master_ready; then
    timeout 4 rosnode kill \
      /perception_runtime_uav0 /target_localizer_uav0 /target_fusion_uav0 \
      /zhihang_pipeline_health_uav0 \
      >/dev/null 2>&1 || true
  fi
  pids="$(collect_team_shadow_pids)"
  if [[ -n "$pids" ]]; then
    # shellcheck disable=SC2086
    kill -TERM $pids 2>/dev/null || true
  fi
  deadline=$((SECONDS + 5))
  while ((SECONDS < deadline)); do
    [[ -z "$(collect_team_shadow_pids)" ]] && break
    sleep 0.2
  done
  pids="$(collect_team_shadow_pids)"
  if [[ -n "$pids" ]]; then
    warn "旧感知线程未响应 TERM，将强制结束：$(tr '\n' ' ' <<<"$pids")"
    # shellcheck disable=SC2086
    kill -KILL $pids 2>/dev/null || true
  fi
  [[ -z "$(collect_team_shadow_pids)" ]] || fail "仍有团队感知线程无法结束"

  if [[ -f "$COMPONENTS_FILE" ]]; then
    temporary="${COMPONENTS_FILE}.tmp.$$"
    awk -F '\t' '$1 != "team_shadow"' "$COMPONENTS_FILE" > "$temporary"
    mv -f "$temporary" "$COMPONENTS_FILE"
  fi
  ok "旧团队感知与定位线程已清空"
}

all_uav_models_present() {
  local names index
  names="$(timeout 4 rostopic echo -n 1 /gazebo/model_states/name 2>/dev/null || true)"
  for index in 0 1 2; do
    grep -Fq "standard_vtol_${index}" <<<"$names" || return 1
  done
}

all_uav_states_connected() {
  local index output
  for index in 0 1 2; do
    output="$(timeout 2 rostopic echo -n 1 "/standard_vtol_${index}/mavros/state" 2>/dev/null || true)"
    grep -Eq '^connected:[[:space:]]+True$' <<<"$output" || return 1
  done
}

all_comm_nodes_ready() {
  local nodes index
  nodes="$(rosnode list 2>/dev/null || true)"
  for index in 0 1 2; do
    grep -Fxq "/standard_vtol_${index}_communication" <<<"$nodes" || return 1
    rostopic info "/xtdrone/standard_vtol_${index}/cmd" 2>/dev/null \
      | grep -Fq "/standard_vtol_${index}_communication" || return 1
  done
}

all_pose_bridges_ready() {
  local index
  for index in 0 1 2; do
    topic_has_message "/standard_vtol_${index}/mavros/vision_pose/pose" || return 1
  done
}

target_motion_ready() {
  local names
  rostopic info /gazebo/set_model_states 2>/dev/null | grep -Fq '/curve_follower_safe_' || return 1
  names="$(timeout 4 rostopic echo -n 1 /gazebo/set_model_states/name 2>/dev/null || true)"
  grep -Fq 'person_red' <<<"$names" \
    && grep -Fq 'suv_camo' <<<"$names" \
    && grep -Fq 'suv' <<<"$names"
}

bag_recorder_ready() {
  local active
  active="$(find "$XTDRONE_ROOT/zhihang2026" -maxdepth 1 -name 'score1.bag.active' -size +0c -print -quit 2>/dev/null || true)"
  [[ -n "$active" ]] && pgrep -g "$(awk -F '\t' '$1=="rosbag" {print $2}' "$COMPONENTS_FILE")" >/dev/null 2>&1
}

show_recent_logs() {
  local log_file
  [[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || return 0
  warn "启动失败；各组件日志末尾如下："
  for log_file in "$RUN_DIR"/*.log; do
    [[ -f "$log_file" ]] || continue
    printf '\n===== %s =====\n' "$log_file" >&2
    tail -n 35 "$log_file" >&2 || true
  done
}

cleanup_on_failure() {
  local status=$?
  trap - ERR INT TERM
  if [[ "$STARTING" == "true" ]]; then
    show_recent_logs
    stop_all || true
  fi
  exit "$status"
}

print_plan() {
  cat <<EOF
[DRY-RUN] 不会清理或启动任何进程。
1. roslaunch px4 zhihang2026.launch
2. (cd $XTDRONE_ROOT/communication && ./$(basename "$COMM_SCRIPT"))
3. (cd $(dirname "$POSE_SCRIPT") && ./$(basename "$POSE_SCRIPT"))
4. (cd $(dirname "$TARGET_SCRIPT") && python3 $(basename "$TARGET_SCRIPT"))
EOF
  if [[ "$RECORD_BAG" == "true" ]]; then
    printf '5. rosbag record -O score1'
    printf ' %s' "${SCORE_TOPICS[@]}"
    printf '\n'
  else
    printf '5. 不录包（正式比赛必须改用 competition 或 --record）\n'
  fi
}

team_shadow_preflight() {
  local actual_sha
  check_disk_capacity
  require_command sha256sum
  [[ -f "$CURRENT_RUN_FILE" ]] || fail \
    "没有由本脚本管理的仿真运行；请先执行 ./deploy_zhihang.sh start"
  RUN_DIR="$(<"$CURRENT_RUN_FILE")"
  [[ -d "$RUN_DIR" ]] || fail "当前运行目录不存在：$RUN_DIR"
  export ROS_HOME="$RUN_DIR/ros_home"
  mkdir -p "$ROS_HOME"
  [[ -f "$TEAM_WS/devel/setup.bash" ]] || fail \
    "团队工作空间尚未构建：缺少 $TEAM_WS/devel/setup.bash"
  [[ -x "$TEAM_SHADOW_LAUNCHER" ]] || fail "团队 shadow 启动器不可执行：$TEAM_SHADOW_LAUNCHER"
  [[ -x "$RUNTIME_PYTHON" ]] || fail "推理虚拟环境解释器不可执行：$RUNTIME_PYTHON"
  [[ -r "$PERCEPTION_MODEL" ]] || fail "感知模型不可读：$PERCEPTION_MODEL"
  "$RUNTIME_PYTHON" -c \
    'import rospy, cv_bridge, onnxruntime, cv2, numpy, psutil' \
    || fail "推理虚拟环境缺少 rospy/cv_bridge/onnxruntime/cv2/numpy/psutil"
  actual_sha="$(sha256sum "$PERCEPTION_MODEL" | awk '{print $1}')"
  [[ "$actual_sha" == "$EXPECTED_MODEL_SHA256" ]] || fail \
    "模型 SHA256 不匹配：期望 $EXPECTED_MODEL_SHA256，实际 $actual_sha"
  ros_master_ready || fail "ROS master 未运行"
  topic_has_message_slow /standard_vtol_0/camera/image_raw || fail "uav0 图像话题无数据"
  topic_has_message_slow /standard_vtol_0/camera/camera_info || fail "uav0 CameraInfo 无数据"
  topic_has_message_slow /standard_vtol_0/mavros/local_position/pose || fail "uav0 MAVROS 位姿无数据"
  ok "团队 overlay、推理环境、模型契约和单机输入话题预检通过"
}

cleanup_team_shadow_failure() {
  local status=$?
  trap - ERR INT TERM
  warn "团队 shadow 启动失败，只清理感知/定位组件，官方仿真与飞控保持运行"
  stop_team_shadow || true
  exit "$status"
}

perception_shadow_ready() {
  local output
  output="$(timeout 3 rostopic echo -n 1 /team/perception/uav0/ready 2>/dev/null || true)"
  grep -Eq '^data:[[:space:]]+True$' <<<"$output"
}

localizer_shadow_ready() {
  "$RUNTIME_PYTHON" - <<'PY' >/dev/null 2>&1
import json

import rospy
from std_msgs.msg import String

rospy.init_node("team_shadow_localizer_probe", anonymous=True, disable_signals=True)
try:
    message = rospy.wait_for_message(
        "/team/localization/uav0/status", String, timeout=5.0)
    payload = json.loads(message.data)
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if (
    payload.get("camera_ready") is True
    and payload.get("calibration_ready") is True
    and payload.get("sync_ready") is True
    and int(payload.get("pose_buffer_size", 0)) > 0
) else 1)
PY
}

fusion_shadow_ready() {
  "$RUNTIME_PYTHON" - <<'PY' >/dev/null 2>&1
import json

import rospy
from std_msgs.msg import String

rospy.init_node("team_shadow_fusion_probe", anonymous=True, disable_signals=True)
try:
    message = rospy.wait_for_message("/team/fusion/status", String, timeout=5.0)
    payload = json.loads(message.data)
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if int(payload.get("processed_batches", 0)) > 0 else 1)
PY
}

pipeline_health_alive() {
  # The launcher intentionally keeps the official environment free of the
  # team overlay.  Decode this team-defined message in a short-lived subshell
  # with the team workspace sourced, without polluting later official checks.
  (
    set +u
    # shellcheck disable=SC1091
    source "$TEAM_WS/devel/setup.bash"
    set -u
    topic_has_message /team/perception/uav0/pipeline_health
  )
}

start_team_shadow() {
  mkdir -p "$STATE_ROOT"
  exec 9>"$STATE_ROOT/deploy.lock"
  flock -n 9 || fail "另一启动/停止操作正在执行"
  team_shadow_preflight
  ensure_safe_to_stop
  stop_team_shadow
  trap cleanup_team_shadow_failure ERR INT TERM
  start_component team_shadow "$TEAM_WS" "$RUN_DIR/06_team_shadow.log" \
    env PYTHONUNBUFFERED=1 ZH_RUNTIME_PYTHON="$RUNTIME_PYTHON" \
    ZH_PERCEPTION_MODEL="$PERCEPTION_MODEL" \
    "$TEAM_SHADOW_LAUNCHER"
  wait_for 60 "ONNX 感知节点 ready=true" perception_shadow_ready
  wait_for 30 "定位节点已收到 CameraInfo 和 MAVROS 位姿" localizer_shadow_ready
  wait_for 40 "静态融合与动态跟踪节点已处理同步批次" fusion_shadow_ready
  wait_for 10 "感知管线健康聚合节点已发布 fail-closed 状态" pipeline_health_alive
  trap - ERR INT TERM
  ok "单机感知、定位、融合与健康门 shadow 已启动；不会发布控制或官方评分消息"
  printf '团队日志：%s/06_team_shadow.log\n' "$RUN_DIR"
}

start_environment() {
  local run_id
  mkdir -p "$STATE_ROOT"
  exec 9>"$STATE_ROOT/deploy.lock"
  flock -n 9 || fail "另一启动/停止操作正在执行"

  preflight
  STARTING="true"
  trap cleanup_on_failure ERR INT TERM

  # 强制顺序：任何新组件启动前先完成全量旧进程清理。
  ensure_safe_to_stop
  stop_all

  run_id="$(date '+%Y%m%d_%H%M%S')_$$"
  RUN_DIR="$OUTPUT_ROOT/runs/$run_id"
  mkdir -p "$RUN_DIR"
  # ROS/PX4 的运行日志和 SITL 工作目录也限定在团队输出目录。
  export ROS_HOME="$RUN_DIR/ros_home"
  mkdir -p "$ROS_HOME"
  : > "$COMPONENTS_FILE"
  printf '%s\n' "$RUN_DIR" > "$CURRENT_RUN_FILE"
  log "步骤 1/5：启动官方 PX4/Gazebo 三机场景"
  if [[ "$GUI" == "true" ]]; then
    start_component gazebo_px4 "$PX4_ROOT" "$RUN_DIR/01_gazebo_px4.log" \
      roslaunch px4 zhihang2026.launch
  else
    start_component gazebo_px4 "$PX4_ROOT" "$RUN_DIR/01_gazebo_px4.log" \
      roslaunch px4 zhihang2026.launch gui:=false
  fi
  wait_for 30 "ROS master 已就绪" ros_master_ready
  wait_for 150 "/clock 已发布" topic_has_message /clock
  wait_for 150 "/gazebo/model_states 已发布" topic_has_message /gazebo/model_states
  wait_for 150 "三架 standard_vtol 模型均已出现在 Gazebo" all_uav_models_present
  wait_for 150 "三架 standard_vtol 的 MAVROS 均已连接" all_uav_states_connected

  log "步骤 2/5：启动官方 XTDrone 三机通信脚本"
  start_component communication "$XTDRONE_ROOT/communication" "$RUN_DIR/02_communication.log" \
    "./$(basename "$COMM_SCRIPT")"
  wait_for 45 "三架无人机的通信节点和 /xtdrone/.../cmd 接口已就绪" all_comm_nodes_ready

  log "步骤 3/5：启动官方真值位姿桥"
  start_component pose_ground_truth "$(dirname "$POSE_SCRIPT")" "$RUN_DIR/03_pose_ground_truth.log" \
    "./$(basename "$POSE_SCRIPT")"
  wait_for 45 "三架无人机的 vision_pose/pose 均有数据" all_pose_bridges_ready

  log "步骤 4/5：启动官方目标运动脚本"
  start_component target_motion "$(dirname "$TARGET_SCRIPT")" "$RUN_DIR/04_target_motion.log" \
    python3 "$(basename "$TARGET_SCRIPT")"
  wait_for 30 "目标运动脚本已向 /gazebo/set_model_states 发布" target_motion_ready

  if [[ "$RECORD_BAG" == "true" ]]; then
    log "步骤 5/5：在飞行任务开始前录制手册规定的 9 个评分话题"
    [[ ! -e "$XTDRONE_ROOT/zhihang2026/score1.bag" \
       && ! -e "$XTDRONE_ROOT/zhihang2026/score1.bag.active" ]] || fail \
      "~/XTDrone/zhihang2026/ 已存在 score1.bag；请人工归档旧文件后重新开始，脚本拒绝覆盖"
    start_component rosbag "$XTDRONE_ROOT/zhihang2026" "$RUN_DIR/05_rosbag.log" \
      rosbag record -O score1 "${SCORE_TOPICS[@]}"
    wait_for 20 "score1.bag.active 已创建且正在写入" bag_recorder_ready
  else
    warn "步骤 5/5 未录包：当前仅适合开发联调；正式飞行请从干净环境使用 competition 启动"
  fi

  STARTING="false"
  trap - ERR INT TERM
  printf '\n'
  ok "官方仿真环境已按手册顺序启动完成"
  printf '运行目录：%s\n' "$RUN_DIR"
  printf '状态检查：%s status\n' "$SCRIPT_DIR/$(basename "$0")"
  printf '完整停止：%s stop\n' "$SCRIPT_DIR/$(basename "$0")"
  if [[ "$RECORD_BAG" == "true" ]]; then
    printf '评分 bag：%s/zhihang2026/score1.bag（停止后由 .active 定稿）\n' "$XTDRONE_ROOT"
  fi
  printf '\n现在才可启动团队任务节点；不要再次运行官方脚本或并行启动第二套控制器。\n'
}

show_status() {
  local pids nodes run="" available_kb active_requirement
  pids="$(collect_sim_pids)"
  if [[ -f "$CURRENT_RUN_FILE" ]]; then
    run="$(<"$CURRENT_RUN_FILE")"
  fi
  active_requirement="$(disk_requirement_gb)"
  available_kb="$(df -Pk "$OUTPUT_ROOT" 2>/dev/null | awk 'NR==2 {print $4}' || true)"
  printf '输出根目录：%s\n' "$OUTPUT_ROOT"
  if [[ "$available_kb" =~ ^[0-9]+$ ]]; then
    printf '磁盘可用：%s MiB\n' "$((available_kb / 1024))"
  else
    printf '磁盘可用：无法读取\n'
  fi
  printf '安全门限：普通/team-shadow >= 8 GiB，录包/资格 >= 12 GiB（本次参数 %s GiB）\n' \
    "$active_requirement"
  printf '最近运行目录：%s\n' "${run:-无}"
  if [[ -n "$pids" ]]; then
    printf '\n比赛仿真相关进程：\n'
    # shellcheck disable=SC2086
    ps -o pid,ppid,pgid,stat,etime,comm,args -p $pids
  else
    printf '\n比赛仿真相关进程：无\n'
  fi
  if ros_master_ready; then
    nodes="$(rosnode list 2>/dev/null || true)"
    printf '\nROS 节点：\n%s\n' "${nodes:-无}"
  else
    printf '\nROS master：未运行\n'
  fi
}

main() {
  parse_args "$@"
  [[ "$QUALIFICATION_RUN" == "true" || "$QUALIFICATION_RUN" == "false" ]] || fail \
    "ZH_QUALIFICATION_RUN 只能是 true 或 false"
  load_clean_environment

  case "$COMMAND" in
    start|competition|team-shadow|dry-run) validate_output_root true ;;
    status|stop) validate_output_root false ;;
  esac

  case "$COMMAND" in
    start|competition) start_environment ;;
    team-shadow) start_team_shadow ;;
    dry-run) preflight; print_plan ;;
    status) show_status ;;
    stop)
      mkdir -p "$STATE_ROOT"
      exec 9>"$STATE_ROOT/deploy.lock"
      flock -n 9 || fail "另一启动/停止操作正在执行"
      ensure_safe_to_stop
      stop_all
      ;;
  esac
}

main "$@"
