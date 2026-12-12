# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

We post-trained Inkling-2-Mini, Thinking Machines' looped mixture-of-experts model, with Halo LoRA SFT in two stages,
and its execution accuracy on Spider dev rose from 71.66% to 82.01% (+10.35 pt, mean of 3 training seeds). The task is writing
SQLite queries for questions about a database the model has never seen (Spider text-to-SQL).

1. `ft/spider_sql/prep.py` downloads Spider 1.0. Each training row is a fixed system turn, the database's
   `CREATE TABLE` statements read from its SQLite file plus the question, and the gold query as the reply.
2. `ft/spider_sql/effort_rows.py` sets each row's reasoning effort to none, so it renders the template's
   "Thinking effort level: 0" line. The eval server sends the same effort.
3. Spider's dev databases are disjoint from train by design. We also check that no train database shares an eval
   database's tables and columns (0 dropped). `ft/dedupe.py` drops the 71 train rows that share a word 13-gram of
   question plus SQL with a dev item, leaving 6,929 rows.
4. `ft/spider_sql/sft-inkling2-mini-spider-lora.yaml` trains a rank-32 LoRA on the text tower's attention in all 24
   layers. The experts, router and vision tower stay frozen. It runs on one H200 over the release dequantized to bf16,
   for 2 epochs of rows packed to 8,192 tokens (528 steps).
5. Execution feedback (`ft/spider_sql/exec_rft.py`): the seed-0 adapter from step 4 answers each train question 8
   times at temperature 1.0. Up to 2 distinct queries per question that return the gold rows join the gold rows, after
   the same overlap check against dev, which drops 32. Each question no answer solved gets one more gold copy.
   `ft/spider_sql/sft-inkling2-mini-spider-exec-lora.yaml` trains a fresh LoRA from the release on those 13,874 rows
   with every step-4 setting unchanged: 1,078 steps, about 105 minutes on one H200.
6. vLLM refuses bf16 expert weights for Inkling 2, so no merged model can serve. `ft/engine_adapter.py` converts the
   adapter to the release's hub module names, and vLLM serves it on the release for the eval. That converted adapter
   is the published checkpoint.
7. `ft/spider_sql/score.py` scores by execution: it runs each reply's SQL read-only on the question's database and
   compares its rows with the gold query's.

The result measures generalization to new databases, because all 1,034 dev questions are on 20 databases that no
training row uses.

## Result

On Spider dev (1,034 questions) with greedy decoding, the three training seeds score 81.43, 82.88 and 81.72 (seeds 0, 1
and 2). The base and all six adapters below were evaluated in one session.

| Seed | Tuned | Paired against the base: Δ, 95% CI, tuned only / base only |
|---|---|---|
| 0 | 81.43 | +9.77, [+6.96, +12.48], 162 / 61 |
| 1 | 82.88 | +11.22, [+8.51, +13.93], 167 / 51 |
| 2 | 81.72 | +10.06, [+7.35, +12.77], 162 / 58 |

Most of the gain is better SQL. The base gave no query for 22 questions, and every tuned model answers all 1,034. On
the 1,012 questions where the base wrote SQL, seed 0 goes from 73.22% to 81.62% (+8.40, CI [+5.73, +11.17]). It gets
16 of the other 22 right, which is 1.55 points.

Step 5 lifts the result over the gold-only recipe of step 4. The step-4 adapters score 79.79, 79.88 and 80.46
in the same session, a mean of 80.04. Paired per question over the three seeds, execution feedback adds +1.97 points
with a 95% bootstrap CI of [+0.93, +3.03]. It is better on 97 questions and worse on 53. The step-4 runs' summaries are in
`competition/results/spider-dev/gold-only-seed*`.

Both models ran on upstream vLLM v0.35.0 on one H100, at temperature 0, at most 1,024 new tokens and reasoning effort
none, with a fixed "reply with the query only" system prompt and vLLM's `inkling` reasoning parser. Training seed 0 is
the published adapter.

## How to reproduce

```bash
python scripts/training/sft.py ft/spider_sql/sft-inkling2-mini-spider-exec-lora.yaml --output_dir=/ft/runs/inkling-exec2-s0/train --report_to=none
```

This needs one H200 (`halo:hopper-1.3.0`) and the rows at `/ft/data/spider_sql/sft_exec_inkling.jsonl`, published as
the dataset repo's `train/sft_exec_inkling.jsonl`. To make them, run `python -m ft.spider_sql.prep --out
/ft/data/spider_sql` and `python -m ft.spider_sql.effort_rows --out /ft/data/spider_sql`, train the step-4 recipe
(`sft-inkling2-mini-spider-lora.yaml`), sample 8 answers per train question from its adapter, and run
`python -m ft.spider_sql.exec_rft` on them. Then
`python ft/engine_adapter.py --adapter <run>/final --out <run>/engine-adapter` writes the adapter vLLM loads. The
full pipeline, from prep through SFT and eval, runs on Modal through `ft/modal_eval.py` (`competition/FT-PIPELINE.md`).
The eval command in the manifest scores any model a vLLM server serves as `ftmodel`. The manifest's notes give the
base and base-plus-adapter server lines. The command prints the execution accuracy on its last line.

## What it builds on

- Spider 1.0 (Yu et al., 2018), CC BY-SA 4.0: training and eval data.
- LoRA (Hu et al., 2021), through Halo's PEFT path.
- Learning from the model's own answers that pass a check: rejection-sampling fine-tuning (Yuan et al., 2023) and STaR
  (Zelikman et al., 2022). Here the check is running the query.

## Limits

- Only Spider dev was tested: English questions over small SQLite databases, one query per question.
- Spider dev has been public since 2018, so both models may have seen it. No newer out-of-distribution set was run.
- Measured at reasoning effort none only. The tuned model is trained on replies with no thinking and likely thinks
  less. General chat, tool use and image input were not evaluated after training.

## Acknowledgment

- Rules read and accepted by: @raunak2007, 2026-12-01
