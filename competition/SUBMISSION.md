# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

We post-trained Ministral 3 8B with Halo LoRA SFT to write SQLite queries for questions about databases it has never
seen, using the Spider text-to-SQL benchmark. On Spider dev (1,034 questions), greedy, its execution accuracy rose from
**63.64% to 77.44%** (+13.80 pt).

1. `ft/spider_sql/prep.py` downloads Spider 1.0. Each training row is a fixed system turn, the database's
   `CREATE TABLE` statements read from its SQLite file plus the question, and the gold query as the reply.
2. Spider's dev databases are disjoint from train by design. We also check that no train database shares an eval
   database's tables and columns; that check dropped 0 rows. `ft/dedupe.py` drops the 71 train rows that share a word
   13-gram of question plus SQL with a dev item, leaving 6,929 rows.
3. `ft/spider_sql/sft-ministral3-8b-spider-lora.yaml` trains a rank-64 LoRA on the language model's attention and MLP
   projections for 2 epochs, 850 steps that take 39 minutes on one H100. The adapter is then merged into the base.
4. `ft/spider_sql/score.py` scores by execution: it runs each reply's SQL read-only on the question's database and
   compares its rows with the gold query's.

The claim is generalization to new databases: all 1,034 dev questions are on 20 databases no training row uses.

## Result

The tuned score is the mean of 3 training seeds: 76.50, 78.05 and 77.76 (seeds 0, 1 and 2). Each seed is paired per
question against the base, with a 95% bootstrap CI. The last column counts the questions that only the tuned model or
only the base got right.

| Seed | Δ | Paired CI | Tuned only / base only |
|---|---|---|---|
| 0 | +12.86 | [+9.86, +15.86] | 202 / 69 |
| 1 | +14.41 | [+11.41, +17.41] | 213 / 64 |
| 2 | +14.12 | [+11.22, +17.02] | 207 / 61 |

Both models give a query for every question, so the gain is not answer format.

Both models ran on one H100, with vLLM from `halo:vllm-0.32.0` (the moving tag as Modal cached it; reproduce with `halo:vllm-0.32.0-1.3.0`), at temperature 0, with at most 512 new tokens
and a fixed "reply with the query only" system prompt. Training seed 0 is the published model. The checkpoint repo
holds its LoRA adapter, and the eval served that adapter merged into the base with
`scripts/after_training/merge_peft_adapters.py`; the command is in the manifest's notes.

## How to reproduce

```bash
python scripts/training/sft.py ft/spider_sql/sft-ministral3-8b-spider-lora.yaml --output_dir=/ft/runs/mistral-spider/train --report_to=none
```

This needs one H100 and the prepared data at `/ft/data/spider_sql/sft.jsonl` (`python -m ft.spider_sql.prep --out
/ft/data/spider_sql`, or the published dataset). Training takes about 39 minutes, about 45 with loading and saving.
The full pipeline, from prep through SFT, merge and eval, runs on Modal through `ft/modal_eval.py`
(`competition/FT-PIPELINE.md`). The eval command in the manifest scores any model a vLLM server serves as `ftmodel`
and prints the execution accuracy on its last line.

## What it builds on

- Spider 1.0 (Yu et al., 2018), CC BY-SA 4.0: training and eval data.
- LoRA (Hu et al., 2021), through Halo's PEFT path.

## Limits

- Only Spider dev was tested: English questions over small SQLite databases, one query per question.
- Spider dev has been public since 2018, so both models may have seen it. No newer out-of-distribution set was run.
- The tuned model replies with SQL only. General chat, instruction following and the vision tower were not evaluated.

## Acknowledgment

- Rules read and accepted by: @raunak2007, 2026-12-01
