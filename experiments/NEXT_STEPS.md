# Follow-up Experiment Plan & Deployment Guide

Everything needed to resume the v3 experiment on a different dev machine.
Data and code are in this repo; model weights and Python environments are not.

## 1. State at hand-off (2026-12-01)

| Step | Status |
|---|---|
| v3 question bank (1000) | done — `experiments/v3/questions.jsonl.gz`, audited |
| GLM-5.3 teacher rollout (1000) | done — `experiments/weakness_glm/glm53_v3_trajectories.tar.gz` |
| SAX filter | done — 978 kept; `experiments/v3/sft_visible.jsonl.gz`, `sft_reference.jsonl.gz` |
| v3 visible SFT | **not started** — the origin host lost its GPU after a pod restart |
| v3 reference SFT | not started (optional second arm, mirrors v1 protocol) |
| PICBench 24x5 eval of v3 checkpoints | pending training |
| v1 vs v3 comparison report | pending eval |

Baselines to compare against (already in `experiments/picbench_eval/`):
v1 visible epoch-8 func@1 **4/120**, design coverage **2/24**;
v1 reference epoch-8 func@1 10/120, coverage 2/24 (see score summaries).

## 2. Hardware & environments

Training host used for v1: 4x A100-80GB. The v3 scripts target **1x A100-80GB**
(ZeRO-3 + CPU optimizer offload, grad_accum 8). Any >=80GB NVIDIA GPU works;
40GB cards need LoRA instead of full parameters (not yet scripted).

Two Python environments (versions pinned from the origin host):

**SAX env** (question generation, filtering, scoring):
```
sax==0.13.3  jax==0.4.34  jaxlib==0.4.34  klujax==0.2.10
numpy==2.5.4  jaxtyping==0.3.11
```
CPU-only jax is fine (`JAX_PLATFORMS=cpu` is set by the scripts).

**Training env** (ms-swift):
```
ms-swift==4.5.3  torch==2.11.0+cu128  transformers==5.16.1
flash-attn==2.8.3.post1  deepspeed==0.19.7  liger-kernel==0.8.4
accelerate==1.15.0  peft==0.20.0  trl==0.29.1
CUDA 12.8 toolkit (nvcc needed for flash-attn / deepspeed JIT)
```

**Model weights**: Qwen3.5-9B base (~19 GB), public download. Place at
`models/Qwen3.5-9B/` (the path `scripts/repo_paths.py` resolves).

## 3. Path layout to fix on the new machine

`scripts/repo_paths.py` hard-codes two origin-host locations; edit them:
```python
SWIFT_BIN   = Path("/mnt/data/envs/ms-swift/bin")          # training env bin/
CUDA_HOME   = Path("/mnt/data/cuda-12.8/usr/local/cuda-12.8")
SAX_PYTHON  = Path("/mnt/data/optics-agent/.venv-sax/bin/python")  # some legacy scripts
```
The v3 scripts mostly use relative paths; also check the shebang-level
constants in `scripts/train_qwen35_v3_sft.sh` (`SWIFT_BIN`, `CUDA_HOME`)
and `scripts/run_v3_converge.sh` (`PATH` export). `SFT_WORK`/`SFT_CACHE`
point at `/tmp` and `/dev/shm`; keep them on local disk, never on ossfs
(safetensors save fails on network FS with EOPNOTSUPP).

Credentials: `cp configs/api.env.example configs/api.env` and fill in.
Only needed if you re-run teacher rollouts; training/eval need no API.

## 4. Resume commands (in order)

```bash
# 0) unpack data
mkdir -p data/sft_v3 logs/sft
gunzip -c experiments/v3/sft_visible.jsonl.gz   > data/sft_v3/visible.jsonl
gunzip -c experiments/v3/sft_reference.jsonl.gz > data/sft_v3/reference.jsonl
tar -xzf experiments/weakness_glm/glm53_v3_trajectories.tar.gz -C logs/sft/
gunzip -c experiments/v3/questions.jsonl.gz > /tmp/v3_questions.jsonl
mkdir -p data/weakness_questions_v3 && mv /tmp/v3_questions.jsonl data/weakness_questions_v3/questions.jsonl
cp experiments/v3/questions_manifest.json data/weakness_questions_v3/manifest.json
tar -xzf experiments/picbench_eval/picbench_eval_logs.tar.gz -C logs/  # baselines for comparison

# 1) visible-arm SFT from the base model, 2% loss stopping rule, cap 8 epochs
bash scripts/run_v3_converge.sh
#    -> checkpoints copy to sft/picbench_v3_visible/{epochN,best}, BEST file names the pick

# 2) evaluate the selected checkpoint: 24 designs x 5 samples, temp 1, thinking off
#    (single GPU: one shard; four GPUs: run shards 0..3 in parallel)
PY=<training-env>/bin/python
$PY scripts/picbench_qwen_zero.py --gpu 0 --nshards 1 --samples 5 \
    --max-new-tokens 32768 --model sft/picbench_v3_visible/best \
    --out logs/picbench/qwen35-9b-v3-visible-best
$PY scripts/picbench_score.py --model qwen35-9b-v3-visible-best

# 3) optional reference arm (same recipe as v1 reference)
DATA_PATH=data/sft_v3/reference.jsonl bash scripts/run_v3_converge.sh   # edit OSS_ROOT first

# 4) comparison: func@1 and design coverage vs the v1 epoch-8 summaries in
#    logs/picbench/qwen35-9b-visible-sft-epoch8/summary.json
```

Selection rule (identical to v1, do not pick epochs by test score): stop when
a new epoch's last-40-step mean loss is not >=2% below the previous epoch;
BEST is the last kept epoch; epoch cap 8.

## 5. Open experiment questions after the first v3 result

1. **Naming ablation**: split the 978 rows by `naming` (789 explicit /
   189 noname in the kept set) and train explicit-only vs mixed to isolate
   the effect of function-only prompts.
2. **Width transfer**: audit v3 eval failures on the width-4/8 meshes
   (Clements/Benes/Reck/Crossbar/Spanke 4x4, 8x8) against v1's 45/60
   extraction/parse failures there — the unlocked-width hypothesis.
3. **Ports locus**: compare per-design port-binding failures; v3 raised the
   ports quota 80->240 and kept 239/240 teacher rows.
4. **Reference arm**: v1 showed reference-target SFT beats visible-target
   (10/120 vs 4/120 func@1). Run the v3 reference arm to see whether the
   strategy gain composes with the target-format gain.
5. If v3 visible does not beat 4/120, inspect the 21 spectrum-mismatch
   teacher rows (`experiments/v3/filter_report.json`) for systematic
   template issues before scaling the bank further.

## 6. What is NOT in the repo

- Qwen3.5-9B weights (public) and all SFT checkpoints (~19 GB each; on the
  origin host under `sft/picbench_visible/`, `sft/picbench_reference/`).
- Python environments (rebuild from the pins above).
- `configs/api.env` (credentials; use the `.example` template).
- NetlistBench / ceviche third-party trees (unrelated to this experiment).
