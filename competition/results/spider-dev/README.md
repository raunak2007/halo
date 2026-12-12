# Spider dev results

Each folder is one eval run: `execution_summary.json` is what `ft/spider_sql/score.py` wrote and printed as its `SPIDER_EX` line (the metric is `execution_accuracy`), and `eval.json` holds the run's tag, its `vllm serve` line (API key masked), the `eval_env.py` arguments and exam_qa's own string-match score, which is not the metric. They are copied from the end of each Modal run's log; the per-question `execution.jsonl` files stayed on the run volume.

All runs below were served in one session (Dec 12), on upstream `vllm/vllm-openai:v0.35.0`.

| Folder | Run tag | Recipe | Execution accuracy (%) | No query |
|---|---|---|---|---|
| `base` | pe4-inkling-base | the release, no adapter | 71.66 | 22 |
| `tuned-seed0` | pe4-inkling-exec2-s0 | gold rows plus execution feedback (submitted) | 81.43 | 0 |
| `tuned-seed1` | pe4-inkling-exec2-s1 | gold rows plus execution feedback (submitted) | 82.88 | 0 |
| `tuned-seed2` | pe4-inkling-exec2-s2 | gold rows plus execution feedback (submitted) | 81.72 | 0 |
| `gold-only-seed0` | pe4-inkling-gold-s0 | gold rows only (stage 4) | 79.79 | 0 |
| `gold-only-seed1` | pe4-inkling-gold-s1 | gold rows only (stage 4) | 79.88 | 0 |
| `gold-only-seed2` | pe4-inkling-gold-s2 | gold rows only (stage 4) | 80.46 | 0 |

The tuned runs' `execution_summary.json` carries `vs_base`, the paired comparison with the base. Execution feedback
over gold-only, each question's mean over the three seeds paired: +1.97 points, 95% bootstrap CI [+0.93, +3.03].
