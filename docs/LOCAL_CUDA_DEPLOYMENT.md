# Local NVIDIA GPU deployment

Use this route only when the judging Ubuntu machine exposes an NVIDIA GPU to
the ROS environment. The formal launcher never silently falls back from CUDA
to CPU.

```bash
nvidia-smi
python3 -m venv --system-site-packages ~/zhihang_envs/local_cuda
~/zhihang_envs/local_cuda/bin/pip install -r \
  src/zhihang_perception_runtime/requirements-local-cuda.txt
~/zhihang_envs/local_cuda/bin/python -c \
  'import onnxruntime as o; print(o.get_available_providers())'
```

The provider list must contain `CUDAExecutionProvider`. After the five official
manual startup steps are complete, run:

```bash
./scripts/start_team_competition.sh \
  --backend local-cuda \
  --python ~/zhihang_envs/local_cuda/bin/python
```

One CUDA session serves all three latest-frame queues. If CUDA is absent or the
wheel/driver combination is incompatible, startup stops before arming. Use
`--backend remote` for the Windows upper-host route or `--backend local-cpu`
only as the low-rate fallback.
