#!/usr/bin/env bash
# v3 SFT of Qwen3.5-9B, single A100-80GB, full parameters, ZeRO-3 + CPU
# optimizer offload. Same objective as the Batch-1 trainer: last-round loss,
# thinking off, constant LR after warmup. Only the hardware layout differs
# (1 GPU instead of 4), so GRAD_ACCUM defaults to 8 to keep the effective
# batch at 8 sequences per optimizer step.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${ROOT}/models/Qwen3.5-9B}"
DATA_PATH="${DATA_PATH:?DATA_PATH must point at a v3 jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR required}"
LOGGING_DIR="${LOGGING_DIR:-${OUTPUT_DIR}/tensorboard}"
TRAIN_LOG="${TRAIN_LOG:-${OUTPUT_DIR}/train.log}"
SWIFT_BIN="/mnt/data/envs/ms-swift/bin"
SAX_PYTHON="${ROOT}/.venv-sax/bin/python"

export CUDA_HOME="${CUDA_HOME:-/mnt/data/cuda-12.8/usr/local/cuda-12.8}"
export PATH="${CUDA_HOME}/bin:${SWIFT_BIN}:${PATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export JAX_PLATFORMS=cpu
LOCAL_CACHE="/dev/shm/picbench_v3_sft"
export MODELSCOPE_CACHE="${LOCAL_CACHE}/modelscope"
export HF_HOME="${LOCAL_CACHE}/hf"
export HF_DATASETS_CACHE="${LOCAL_CACHE}/datasets"
export TRANSFORMERS_CACHE="${LOCAL_CACHE}/hf"
export XDG_CACHE_HOME="${LOCAL_CACHE}/xdg"
export TRITON_CACHE_DIR="${LOCAL_CACHE}/triton"
export TMPDIR="${LOCAL_CACHE}/tmp"
mkdir -p "${MODELSCOPE_CACHE}" "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TRITON_CACHE_DIR}" "${TMPDIR}"

EPOCHS="${EPOCHS:-1}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
LR_SCHEDULER="${LR_SCHEDULER:-constant}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
SEED="${SEED:-42}"
DEEPSPEED="${DEEPSPEED:-zero3_offload}"
LENGTH_FILE="${LENGTH_FILE:-${OUTPUT_DIR}/max_length.txt}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NPROC_PER_NODE=1
export MASTER_PORT="${MASTER_PORT:-29561}"

if [[ "${SKIP_MEASURE:-0}" == 1 ]]; then
  if [[ -z "${MAX_LENGTH:-}" ]]; then
    echo "ERROR: SKIP_MEASURE=1 requires MAX_LENGTH." >&2
    exit 2
  fi
  MEASURED="${MAX_LENGTH}"
else
  "${SWIFT_BIN}/python" -u "${ROOT}/scripts/measure_picbench_sft_length.py" \
    --jsonl "${DATA_PATH}" \
    --length-file "${LENGTH_FILE}"
  MEASURED="$(tr -d '[:space:]' < "${LENGTH_FILE}")"
  if [[ -z "${MAX_LENGTH:-}" ]]; then
    MAX_LENGTH="${MEASURED}"
  fi
fi
if (( MAX_LENGTH < MEASURED )); then
  echo "ERROR: MAX_LENGTH=${MAX_LENGTH} < longest kept trajectory (${MEASURED})." >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}" "${LOGGING_DIR}"
echo "model ${MODEL_PATH}"
echo "data ${DATA_PATH}"
echo "output ${OUTPUT_DIR}"
echo "max_length ${MAX_LENGTH} measured ${MEASURED}"
echo "epochs ${EPOCHS} lr ${LEARNING_RATE} warmup ${WARMUP_RATIO} grad_accum ${GRAD_ACCUM} deepspeed ${DEEPSPEED}"

swift sft \
  --model "${MODEL_PATH}" \
  --check_model false \
  --tuner_type full \
  --freeze_llm false \
  --freeze_vit true \
  --freeze_aligner true \
  --dataset "${DATA_PATH}" \
  --split_dataset_ratio 0 \
  --dataset_shuffle true \
  --train_dataloader_shuffle true \
  --group_by_length true \
  --loss_scale last_round \
  --use_liger_kernel true \
  --is_binary_loss_scale true \
  --use_chat_template true \
  --enable_thinking false \
  --add_non_thinking_prefix true \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --use_logits_to_keep false \
  --padding_free false \
  --packing false \
  --sequence_parallel_size 1 \
  --deepspeed "${DEEPSPEED}" \
  --gradient_checkpointing true \
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE}" \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --max_length "${MAX_LENGTH}" \
  --truncation_strategy delete \
  --learning_rate "${LEARNING_RATE}" \
  --optim adamw_torch \
  --lr_scheduler_type "${LR_SCHEDULER}" \
  --warmup_ratio "${WARMUP_RATIO}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --num_train_epochs "${EPOCHS}" \
  --eval_strategy no \
  --save_strategy epoch \
  --save_total_limit 1 \
  --save_only_model true \
  --logging_steps 1 \
  --logging_first_step true \
  --logging_dir "${LOGGING_DIR}" \
  --report_to none \
  --dataset_num_proc 4 \
  --dataloader_num_workers 2 \
  --seed "${SEED}" \
  --data_seed "${SEED}" \
  --output_dir "${OUTPUT_DIR}" \
  --add_version false \
  2>&1 | tee -a "${TRAIN_LOG}"

echo "Training finished. max_length=${MAX_LENGTH}"
