#!/usr/bin/env bash
set -euo pipefail
cd /mnt/workspace/qwen-image-21
if [[ -f run/comfy.pid ]]; then
  comfy_pid=$(cat run/comfy.pid)
  if [[ -d "/proc/$comfy_pid" ]] && grep -aq 'main.py' "/proc/$comfy_pid/cmdline"; then
    echo "comfy_already_running=$comfy_pid"
    exit 0
  fi
fi
mkdir -p output user/default/workflows
export HF_ENDPOINT=https://hf-mirror.com
nohup venv/bin/python source/ComfyUI/main.py \
  --listen 127.0.0.1 --port 8188 --reserve-vram 1.0 \
  --disable-auto-launch --disable-api-nodes --disable-all-custom-nodes \
  --extra-model-paths-config /mnt/workspace/qwen-image-21/extra_model_paths.yaml \
  --output-directory /mnt/workspace/qwen-image-21/output \
  --user-directory /mnt/workspace/qwen-image-21/user \
  >logs/comfy.log 2>&1 </dev/null &
echo $! >run/comfy.pid
echo "comfy_started=$!"
