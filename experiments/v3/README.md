# v3 Question-Strategy Experiment

Optimized synthetic question generation for PIC netlist SFT, targeting the
measured failure distribution of the Batch-1 (v1) pipeline. This directory
holds the key data artifacts; the code lives in `scripts/` (files ending
`_v3` plus `run_v3_converge.sh`).

## What changed vs Batch 1

| Axis | v1 (Batch 1) | v3 |
|---|---|---|
| Locus quotas | ellipsis 280, wrong_model 280, comment 160, functional 120, ports 80, graft 80 | **ports 240, functional 200**, ellipsis 200, comment 120, wrong_model 120, graft 120 |
| Mesh widths | 4 and 8 banned entirely | **4 and 8 allowed** (190 items); decontamination by exact graph fingerprint against all 24 expert references instead of a width ban |
| Structural diversity | 87 distinct fingerprints / 1000 | **128 distinct fingerprints / 1000** (mixed-device fabrics, ring banks with per-ring feed delays, per-mode input delays) |
| Device naming | every prompt names the SAX id | **210 items name devices by function only**; the id appears only in the reference |
| Constraint types | single-parameter shifts | adds **joint 4-parameter arms** (`joint_arms`) and **count targets** (`count_rows`, k-of-m switch lanes) |

Rationale: ports produced 24/120 (DeepSeek-V4-Pro) and 54/120
(DeepSeek-V4.1-Flash) test failures but received only 80/1000 training
questions; test mesh failures cluster on widths 4/8, which v1 never trained.

Unchanged guarantees: no JSON in the question text, 8-word shingle ban
against the 24 test descriptions and the in-context example, banned test
parameter signatures, finite 8-wavelength SAX probe on every reference.

## Pipeline and results so far

1. **Generation** — `scripts/build_weakness_questions_v3.py`, seed 20261128.
   1000/1000 items built and SAX-checked; 0 fingerprint collisions with the
   test set. Independent audit: 60-item stratified SAX re-check (0 non-finite),
   full fingerprint re-check (0 collisions), id uniqueness, no JSON leakage.
2. **Teacher rollout** — `scripts/weakness_glm_rollout_v3.py`, model
   `glm-5.3` on the gravarc endpoint (the primary shouyun endpoint was
   unreachable from this host; provenance recorded in the run logs).
   Temperature 0, duplicated user turn, published in-context example,
   max_tokens 131072. 1000/1000 trajectories collected. One item (q0208)
   exhausted the full 131072-token budget inside teacher reasoning without
   emitting a result; it is kept in the rollout log and rejected by the filter.
3. **SAX filter** — `scripts/filter_picbench_teacher_v3.py`. Same judge as
   Batch 1: 1000 wavelengths (1.51–1.59 um), |S|^2 rounded to 10 decimals,
   identity-model repair only. **978/1000 kept (97.8%)**: 973 exact +
   5 repaired; 21 spectrum mismatches + 1 bad JSON rejected.

Kept by locus: ports 239/240, ellipsis 200/200, wrong_model 120/120,
comment 120/120, graft 120/120, functional 179/200. The new joint-constraint
functional items are the hardest for the teacher (89.5% keep rate), which is
the intended filtering signal. Kept by naming: explicit 789, noname 189
(noname keep rate 90%).

4. **SFT** — `scripts/run_v3_converge.sh` + `scripts/train_qwen35_v3_sft.sh`.
   Qwen3.5-9B full-parameter, single A100-80GB, ZeRO-3 + CPU optimizer
   offload, grad_accum 8, constant LR 5e-6, same 2% last-40-loss stopping
   rule and epoch cap 8 as the v1 run. **Status: pending GPU** — the instance
   restarted without its GPU device; `scripts/watch_gpu_train_v3.sh` launches
   training automatically when the device returns.
5. **Evaluation** — planned: PICBench 24 designs x 5 samples, temperature 1,
   thinking off, identical prompt to the published runs. Baseline to beat:
   v1 epoch-8 visible SFT, func@1 4/120, design coverage 2/24.

## Files

| File | Content |
|---|---|
| `questions_manifest.json` | generator manifest: quotas, widths, fingerprints, rejection counts |
| `questions.jsonl.gz` | all 1000 v3 questions with SAX-checked reference netlists (2.1 MB raw) |
| `filter_report.json` | per-id teacher verdicts (1000 rows), kept ids, locus/naming breakdowns |
| `sft_visible.jsonl.gz` | 978 training rows, teacher visible reply as target (11 MB raw) |
| `sft_reference.jsonl.gz` | 978 training rows, reference JSON as target, same prompts (8.5 MB raw) |

Raw teacher trajectories (50 MB) stay on the experiment host under
`logs/sft/glm-5.3-v3/`; the filter report references them by id.

## Reproduction

```bash
# 1. regenerate the question bank (SAX env)
.venv-sax/bin/python scripts/build_weakness_questions_v3.py

# 2. teacher rollout (needs GLM credentials in configs/api.env, not committed)
.venv-sax/bin/python scripts/weakness_glm_rollout_v3.py --endpoint fallback --workers 16

# 3. filter to training rows
.venv-sax/bin/python scripts/filter_picbench_teacher_v3.py --workers 8

# 4. single-GPU SFT with the 2% loss stopping rule
bash scripts/run_v3_converge.sh
```

To train directly from the committed data, decompress
`sft_visible.jsonl.gz` and point `DATA_PATH` at it.
