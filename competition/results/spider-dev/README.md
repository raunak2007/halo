# Spider dev results

Each folder is one eval run: `execution_summary.json` is what `ft/spider_sql/score.py` wrote and printed as its `SPIDER_EX` line (the metric is `execution_accuracy`), and `eval.json` holds the run's tag, its `vllm serve` line (API key masked), the `eval_env.py` arguments and exam_qa's own string-match score, which is not the metric. They are copied from the end of each Modal run's log; the per-question `execution.jsonl` files stayed on the run volume.

| Folder | Run tag | Execution accuracy (%) | No query |
|---|---|---|---|
| `base` | inkling-base | 71.47 | 25 |
| `tuned-seed0` | inkling-tuned-s0 | 79.98 | 0 |
| `tuned-seed1` | inkling-tuned-s1 | 79.30 | 0 |
| `tuned-seed2` | inkling-tuned-s2 | 80.75 | 0 |
