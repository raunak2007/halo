# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

We post-trained Muse Glimmer 30B, Meta's dense agentic model, with Halo LoRA SFT, and its execution accuracy on Spider
dev rose from 70.79% to 79.33% (+8.54 pt, mean of 3 training seeds). The task is writing SQLite queries for questions
about a database the model has never seen (Spider text-to-SQL).

1. `ft/spider_sql/prep.py` downloads Spider 1.0. Each training row is a fixed system turn, the database's
   `CREATE TABLE` statements read from its SQLite file plus the question, and the gold query as the reply.
2. `ft/spider_sql/muse_rows.py` adds `Reasoning strength: low.` to the system turn. Muse Glimmer's template appends
   `high` to a system turn that names no level, and the replies we train on carry no reasoning. The eval sends the
   same text.
3. Spider's dev databases are disjoint from train by design. We also check that no train database shares an eval
   database's tables and columns (0 dropped). `ft/dedupe.py` drops the 71 train rows that share a word 13-gram of
   question plus SQL with a dev item, leaving 6,929 rows.
4. `ft/spider_sql/sft-muse-glimmer-30b-spider-lora.yaml` trains a rank-64 LoRA on the language model's seven attention
   and MLP projections. The vision tower is untouched. It runs on one B200 for 1 epoch: 425 steps, 31 minutes. The
   adapter is the published checkpoint, and vLLM serves it on the base for the eval.
5. `ft/spider_sql/score.py` scores by execution: it runs each reply's SQL read-only on the question's database and
   compares its rows with the gold query's.

The result measures generalization to new databases, because all 1,034 dev questions are on 20 databases that no
training row uses.

## Result

On Spider dev (1,034 questions) with greedy decoding, the three training seeds score 79.98, 78.14 and 79.88 (seeds 0, 1
and 2).

| Seed | Tuned | Paired against the base: Δ, 95% CI, tuned only / base only |
|---|---|---|
| 0 | 79.98 | +9.19, [+6.58, +11.80], 151 / 56 |
| 1 | 78.14 | +7.35, [+4.74, +9.86], 136 / 60 |
| 2 | 79.88 | +9.09, [+6.58, +11.61], 143 / 49 |

The gain does not come from answer format, since the base and every tuned model write a query for all 1,034 questions.

Both models ran on vLLM from `halo:vllm-0.32.0-1.3.0` on one H200, at temperature 0, at most 1,024 new tokens and
with a fixed "reply with the query only" system prompt at reasoning strength low. Training seed 0 is the published
adapter.

## How to reproduce

```bash
python scripts/training/sft.py ft/spider_sql/sft-muse-glimmer-30b-spider-lora.yaml --output_dir=/ft/runs/muse-spider-s0/train --report_to=none
```

This needs one B200 (`halo:blackwell-1.3.0`) and the prepared rows at `/ft/data/spider_sql/sft_muse.jsonl`. To make
them, run `python -m ft.spider_sql.prep --out /ft/data/spider_sql` and then `python -m ft.spider_sql.muse_rows --out
/ft/data/spider_sql`, or use the published dataset. The full pipeline, from prep through SFT and eval, runs on Modal
through `ft/modal_eval.py` (`competition/FT-PIPELINE.md`). The eval command in the manifest scores any model a vLLM
server serves as `ftmodel`. The manifest's notes give the base and base-plus-adapter server lines. The command prints
the execution accuracy on its last line.

## What it builds on

- Spider 1.0 (Yu et al., 2018), CC BY-SA 4.0: training and eval data.
- LoRA (Hu et al., 2021), through Halo's PEFT path.

## Limits

- Only Spider dev was tested: English questions over small SQLite databases, one query per question.
- Spider dev has been public since 2018, so both models may have seen it. No newer out-of-distribution set was run.
- Measured at reasoning strength low only. The tuned model answers with SQL alone; general chat, tool use, agentic
  tasks and image input were not evaluated after training.

## Acknowledgment

- Rules read and accepted by: @raunak2007, 2026-12-01
