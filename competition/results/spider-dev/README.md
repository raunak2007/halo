# Spider dev results

Each folder is one eval run: `execution_summary.json` is what `ft/spider_sql/score.py` wrote and printed as its `SPIDER_EX` line (the metric is `execution_accuracy`), and `eval.json` holds the run's tag, its `vllm serve` line (API key masked), the `eval_env.py` arguments and exam_qa's own string-match score, which is not the metric. They are copied from the end of each Modal run's log; the per-question `execution.jsonl` files stayed on the run volume.

| Folder | Run tag | Execution accuracy (%) | No query |
|---|---|---|---|
| `base` | mistral-base | 63.64 | 0 |
| `tuned-seed0` | mistral-tuned | 76.50 | 0 |
| `tuned-seed1` | mistral-tuned-s1r | 78.05 | 0 |
| `tuned-seed2` | mistral-tuned-s2 | 77.76 | 0 |
