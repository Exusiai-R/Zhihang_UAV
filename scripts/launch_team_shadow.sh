#!/usr/bin/env bash
# Clean-shell launcher used by deploy_zhihang.sh.  It never sources ~/.bashrc.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TEAM_WS="$(cd -- "$SCRIPT_DIR/.." && pwd)"
RUNTIME_PYTHON="${ZH_RUNTIME_PYTHON:-/home/exusiai/zhihang_envs/dataset_py38/bin/python3}"
MODEL_PATH="${ZH_PERCEPTION_MODEL:-$TEAM_WS/train_result/models/yolo26n_best_fp32_960.onnx}"

set +u
# shellcheck disable=SC1091
source /opt/ros/noetic/setup.bash
# shellcheck disable=SC1091
source "$TEAM_WS/devel/setup.bash"
set -u

exec roslaunch zhihang_single_uav perception_stack_uav0.launch \
  python_executable:="$RUNTIME_PYTHON" \
  model_path:="$MODEL_PATH"
