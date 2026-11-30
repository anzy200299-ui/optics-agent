#!/usr/bin/env bash
# Wait for a GPU to appear on this instance, then launch the v3 SFT run.
# The pod restarted without /dev/nvidia*; when the platform re-attaches the
# device this watcher starts training without manual intervention.
set -uo pipefail
ROOT="/mnt/oss/yanzhengan/optics-agent"
cd "$ROOT"
LOG="$ROOT/logs/sft/v3_gpu_watch.log"
note() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

note "watcher started pid=$$"
while true; do
  if ls /dev/nvidia0 >/dev/null 2>&1; then
    if /mnt/data/envs/ms-swift/bin/python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
      note "GPU visible; launching SFT"
      bash scripts/run_v3_converge.sh >> "$ROOT/logs/sft/v3_sft_run.log" 2>&1
      rc=$?
      note "SFT exited rc=${rc} best=$(cat sft/picbench_v3_visible/BEST 2>/dev/null)"
      exit "$rc"
    fi
  fi
  sleep 300
done
