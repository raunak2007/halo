# Spider dev results

Each folder is one eval run: `execution_summary.json` is what `ft/spider_sql/score.py` wrote and printed as its `SPIDER_EX` line (the metric is `execution_accuracy`), and `eval.json` holds the run's tag, its `vllm serve` line (API key masked), the `eval_env.py` arguments and exam_qa's own string-match score, which is not the metric. They are copied from the end of each Modal run's log; the per-question `execution.jsonl` files stayed on the run volume.

| Folder | Run tag | Execution accuracy (%) | No query |
|---|---|---|---|
| `base` | muse-base-p | 70.79 | 0 |
| `tuned-seed0` | muse-tuned-s0 | 79.98 | 0 |
| `tuned-seed1` | muse-tuned-s1 | 78.14 | 0 |
| `tuned-seed2` | muse-tuned-s2 | 79.88 | 0 |
| `base-moving-tag-unused` | muse-base | 71.57 | 0 |

`base-moving-tag-unused` is the first base eval, on the moving `halo:vllm-0.32.0` tag; the notes in `submission.yaml` say why it is not used.
