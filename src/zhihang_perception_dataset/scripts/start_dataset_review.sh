#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE="${1:-/home/exusiai/Desktop/zhihang_team_ws/output/dataset_workspace}"
PYTHON="${ZH_DATASET_PYTHON:-/home/exusiai/zhihang_envs/dataset_py38/bin/python3}"

export PYTHONPATH="${PACKAGE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec "${PYTHON}" "${SCRIPT_DIR}/dataset_review_server.py" \
  --workspace "${WORKSPACE}" \
  --web-root "${PACKAGE_DIR}/web" \
  --host 127.0.0.1 \
  --port "${ZH_REVIEW_PORT:-8765}"
