#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/home/exusiai/Desktop/zhihang_team_ws"
PYTHON="${ZH_RUNTIME_PYTHON:-/home/exusiai/zhihang_envs/dataset_py38/bin/python3}"
SERVER_URL="${1:-${ZH_REMOTE_INFERENCE_URL:-}}"
IMAGE="${2:-${WORKSPACE}/train_result/examples/input/person_red_test_controlled_009717.jpg}"
MODEL_NAME="${ZH_REMOTE_MODEL_NAME:-yolo26s_realview_v2_epoch60.onnx}"
MODEL_SHA256="${ZH_REMOTE_MODEL_SHA256:-d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9}"

if [[ -z "${SERVER_URL}" ]]; then
  echo "用法: $0 http://<Windows_IP>:8765 [测试图片]" >&2
  exit 64
fi

source /opt/ros/noetic/setup.bash
source "${WORKSPACE}/devel/setup.bash"

exec "${PYTHON}" \
  "${WORKSPACE}/src/zhihang_perception_runtime/scripts/check_remote_inference.py" \
  --server-url "${SERVER_URL%/}" \
  --image "${IMAGE}" \
  --requests 10 \
  --timeout-sec 0.30 \
  --jpeg-quality 90 \
  --p95-limit-ms 100 \
  --model-name "${MODEL_NAME}" \
  --model-sha256 "${MODEL_SHA256}"
