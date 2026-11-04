#!/usr/bin/env bash
set -euo pipefail

ENV_DIR=/home/exusiai/zhihang_envs/dataset_py38
PACKAGE_DIR=/home/exusiai/Desktop/zhihang_team_ws/src/zhihang_perception_dataset

if ! python3 -m venv --system-site-packages "$ENV_DIR" 2>/dev/null; then
  python3 -m pip install --user 'virtualenv==20.26.6'
  python3 -m virtualenv --system-site-packages --python=python3 "$ENV_DIR"
fi
"$ENV_DIR/bin/python" -m pip install --upgrade 'pip<25' wheel setuptools
# Ubuntu 20.04 exposes an old importlib_metadata through system-site-packages;
# modern setuptools needs EntryPoints while building pycollada's source package.
"$ENV_DIR/bin/python" -m pip install 'importlib-metadata==8.5.0'
"$ENV_DIR/bin/python" -m pip install -r "$PACKAGE_DIR/requirements-collector.lock"
"$ENV_DIR/bin/python" -m pip freeze --local > "$ENV_DIR/collector-environment.freeze.txt"
"$ENV_DIR/bin/python" - <<'PY'
import collada, cv2, numpy, onnxruntime, rospy, trimesh
print("dataset environment imports: OK")
PY
