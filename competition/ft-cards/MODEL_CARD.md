---
license: {LICENSE}
base_model: {BASE_MODEL}
datasets:
- {TRAIN_DATASET}
tags:
- halo
- white-circle-halo-competition
---

# {MODEL_NAME}

Trained for the **White Circle Halo Competition** (track `{TRACK}`) with [Halo](https://github.com/whitecircle/halo).

{BASE_MODEL} (revision `{BASE_REVISION}`), post-trained to be better at {SKILL}. It follows the base model's licence ({LICENSE}).

## Results

| Eval set | Items | Base | This model | Δ |
|---|---|---|---|---|
| {EVAL1} | {N1} | {BASE1} | {OURS1} | {DELTA1} |
| {EVAL2} | {N2} | {BASE2} | {OURS2} | {DELTA2} |

Scores are success@1 over {SEEDS} seed(s) (mean ± spread), at temperature {TEMPERATURE}, max {MAX_TOKENS} new tokens, system prompt:

```
{SYSTEM_PROMPT}
```

The base and this model ran the same command, served under one name:

```bash
{EVAL_COMMAND}
```

## Training

- Method: {METHOD}
- Halo recipe: `{RECIPE}` (Halo commit `{HALO_COMMIT}`)
- Command: `{COMMAND}`
- Hardware: {HARDWARE}, {GPU_HOURS} GPU-hours
- Key settings: {HYPERPARAMETERS}

## Data

- Training data: [{TRAIN_DATASET}](https://huggingface.co/datasets/{TRAIN_DATASET}), built by `{DATASET_CODE}`. {DATA_SUMMARY}
- Overlap check: every training row was compared with every eval set above (word 13-gram match, MinHash Jaccard ≥ 0.7 on word 5-grams). {DEDUPE_COUNTS}
- Model-made samples: {GENERATED_WITH}

## Limits

{LIMITS}
