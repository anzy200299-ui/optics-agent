# Experiment Data Archive

All key data behind the paper and the v3 question-strategy experiment.
Model weights are not included (Qwen3.5-9B base is public; SFT checkpoints
stay on the experiment host). No API credentials are present in any file.

## Directory map

| Directory | Contents | Raw size |
|---|---|---|
| `weakness_glm/` | **Weakness-extraction teacher (GLM-5.3) data.** v1: 1000 raw shouyun trajectories on the Batch-1 weakness questions + prefix score + 985-row filter report + reference manifest + both 985-row SFT jsonl files. v3: 1000 raw glm-5.3 trajectories on the v3 questions. | ~100 MB |
| `v3/` | v3 question bank (1000 items, SAX-checked references), generator manifest, 1000-row filter report, both 978-row SFT jsonl files, and the v3 experiment README. | ~22 MB |
| `question_banks/` | Batch-1 question bank (1000), the noname variant (1000), and Batch-2 (1000), each with manifest and SAX-checked references. | ~6 MB |
| `picbench_eval/` | Every PICBench evaluation: 24 designs x 5 samples per model — Qwen3.5-9B zero-shot, GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, Qwen3.6-27B, both SFT arms (all saved epochs), plus score summaries, failure audit, mismatch taxonomy, structure-overlap audit, case studies, and paired bootstrap stats. | ~40 MB |
| `ablation/` | All ablation training sets (drop-locus, random-count matched, exact901, matched901, noname, reweight, random_legal) in visible/reference pairs, with the manifest. | ~229 MB |
| `sft_runs/` | SFT run metadata: RUN.txt protocols, BEST selections, per-epoch last-40 loss traces, per-epoch training args, and the full v1 visible training log. | ~2 MB |

## Provenance notes

- v1 teacher: `glm-5.3-shouyun`, temperature 0, max_tokens 131072, on the
  1000 Batch-1 weakness questions. 985/1000 kept by the SAX judge
  (1000 wavelengths, 10-decimal |S|^2 equality, identity-model repair only).
- v3 teacher: `glm-5.3` on the gravarc endpoint (the primary shouyun endpoint
  was unreachable from the experiment host during the v3 rollout; recorded
  in the run logs). 978/1000 kept under the identical judge.
- Evaluation protocol everywhere: PICBench Without EF, temperature 1, n=5,
  thinking off, max_new_tokens 32768, published prompt and in-context example.
- The failure audit that motivated v3 lives in
  `picbench_eval/picbench_eval_logs.tar.gz` under `picbench/failure_audit.json`.

## Unpacking

```bash
tar -xzf weakness_glm/glm53_shouyun_v1_trajectories.tar.gz   # -> raw/q*.json
tar -xzf weakness_glm/glm53_v3_trajectories.tar.gz           # -> glm-5.3-v3/q*.json
tar -xzf picbench_eval/picbench_eval_logs.tar.gz             # -> picbench/<model>/<design>/s*.json
tar -xzf question_banks/weakness_questions_v1.tar.gz         # -> weakness_questions{,_noname,_v2}/
tar -xzf ablation/ablation_jsonl.tar.gz                      # -> ablation/*.jsonl
gunzip -k v3/sft_visible.jsonl.gz                            # -> 978 training rows
```

Each trajectory json carries the full prompt messages, visible content,
reasoning_content, extracted netlist, and token usage, so every filter
verdict can be re-derived offline with `scripts/filter_picbench_teacher*.py`.
