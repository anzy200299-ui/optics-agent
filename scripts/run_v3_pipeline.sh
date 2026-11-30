#!/usr/bin/env bash
# Unattended v3 tail: retry failed rollouts -> SAX filter -> single-GPU SFT.
# Evaluation stays a separate, manual step so the checkpoint choice is audited.
set -uo pipefail
ROOT="/mnt/oss/yanzhengan/optics-agent"
cd "$ROOT"
PY="$ROOT/.venv-sax/bin/python"
LOG=/tmp/v3_pipeline.log
note() { printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"; }

note "pipeline watcher started"
# 1) Wait for the running rollout to exit.
while pgrep -f 'weakness_glm_rollout_v3.py' >/dev/null 2>&1; do
  sleep 120
done
note "main rollout exited; files=$(ls logs/sft/glm-5.3-v3/*.json 2>/dev/null | wc -l)"

# 2) Retry passes for transient 502 failures (script skips completed ids).
for pass in 1 2 3; do
  missing=$((1000 - $(ls logs/sft/glm-5.3-v3/*.json 2>/dev/null | wc -l)))
  if [[ "$missing" -le 0 ]]; then break; fi
  note "retry pass ${pass}: ${missing} missing"
  "$PY" scripts/weakness_glm_rollout_v3.py --endpoint fallback --workers 8 \
    >> /tmp/glm_v3_retry.log 2>&1
  sleep 60
done
note "rollout final files=$(ls logs/sft/glm-5.3-v3/*.json 2>/dev/null | wc -l)"

# 3) SAX spectrum filter -> visible/reference jsonl.
"$PY" scripts/filter_picbench_teacher_v3.py --workers 8 >> /tmp/v3_filter.log 2>&1
if [[ ! -s data/sft_v3/visible.jsonl ]]; then
  note "ERROR: filter produced no visible rows; stopping"
  exit 1
fi
note "filter kept $(wc -l < data/sft_v3/visible.jsonl) rows"

# 4) Single-GPU full-parameter SFT with the 2% loss stopping rule.
note "starting SFT"
bash scripts/run_v3_converge.sh >> /tmp/v3_sft.log 2>&1
rc=$?
note "SFT exited rc=${rc} best=$(cat sft/picbench_v3_visible/BEST 2>/dev/null)"
exit "$rc"
