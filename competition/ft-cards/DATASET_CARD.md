---
license: {LICENSE}
tags:
- halo
- white-circle-halo-competition
---

# {DATASET_NAME}

Made for the **White Circle Halo Competition** (track `{TRACK}`): {PURPOSE}.

## Contents

- Rows: {ROWS}. Fields: {FIELDS}.
- Source: {SOURCE} (revision `{SOURCE_REVISION}`, licence {SOURCE_LICENSE}).
- Built by `{DATASET_CODE}` (Halo commit `{HALO_COMMIT}`): {BUILD_STEPS}
- Model-made content: {GENERATED_WITH}

## Overlap with evaluation data

`ft/dedupe.py` dropped every training row sharing a word 13-gram with an eval item, or whose MinHash Jaccard estimate (128 permutations, word 5-gram shingles) with one is at least 0.7, after NFKC, lowercasing and dropping punctuation.

| Eval set | Items | Dropped (13-gram) | Dropped (MinHash) |
|---|---|---|---|
{DEDUPE_TABLE}

Rows in: {TRAIN_IN}. Rows kept: {TRAIN_OUT}. The full report, every dropped row with the eval item it matched, is `dedupe_report.json` in this repo.

## Use

{USE}
