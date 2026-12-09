# Spider dev results

Each folder is one eval run: `execution_summary.json` is what `ft/spider_sql/score.py` wrote and printed as its `SPIDER_EX` line (the metric is `execution_accuracy`), and `eval.json` holds the run's tag, its `vllm serve` line (API key masked), the `eval_env.py` arguments and exam_qa's own string-match score, which is not the metric. They are copied from the end of each Modal run's log; the per-question `execution.jsonl` files stayed on the run volume.

| Folder | Run tag | Execution accuracy (%) | No query |
|---|---|---|---|
| `base` | nemo-base | 67.41 | 41 |
| `tuned-seed0` | nemo-tuned-s0 | 72.82 | 0 |
| `tuned-seed1` | nemo-tuned-s1 | 72.44 | 0 |
| `tuned-seed2` | nemo-tuned-s2 | 72.63 | 0 |
