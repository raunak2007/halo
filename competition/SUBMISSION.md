# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

We post-trained Inkling-2-Mini, Thinking Machines' looped mixture-of-experts model, with Halo LoRA SFT, and its
execution accuracy on Spider dev rose from 71.47% to 80.01% (+8.54 pt, mean of 3 training seeds). The task is writing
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
5. vLLM refuses bf16 expert weights for Inkling 2, so no merged model can serve. `ft/engine_adapter.py` converts the
   adapter to the release's hub module names, and vLLM serves it on the release for the eval. That converted adapter
   is the published checkpoint.
6. `ft/spider_sql/score.py` scores by execution: it runs each reply's SQL read-only on the question's database and
   compares its rows with the gold query's.

The result measures generalization to new databases, because all 1,034 dev questions are on 20 databases that no
training row uses.

## Result

On Spider dev (1,034 questions) with greedy decoding, the three training seeds score 79.98, 79.30 and 80.75 (seeds 0, 1
and 2).

| Seed | Tuned | Paired against the base: Δ, 95% CI, tuned only / base only |
|---|---|---|
| 0 | 79.98 | +8.51, [+5.80, +11.22], 148 / 60 |
| 1 | 79.30 | +7.83, [+5.03, +10.64], 156 / 75 |
| 2 | 80.75 | +9.28, [+6.67, +11.99], 157 / 61 |

Most of the gain is better SQL. The base gave no query for 25 questions, and every tuned model answers all 1,034. On
the 1,009 questions where the base wrote SQL, seed 0 goes from 73.24% to 80.38% (+7.14, CI [+4.46, +9.81]). It gets
16 of the other 25 right, which is 1.55 points.

Both models ran on upstream vLLM v0.35.0 on one H100, at temperature 0, at most 1,024 new tokens and reasoning effort
none, with a fixed "reply with the query only" system prompt and vLLM's `inkling` reasoning parser. Training seed 0 is
the published adapter.

## How to reproduce

```bash
python scripts/training/sft.py ft/spider_sql/sft-inkling2-mini-spider-lora.yaml --output_dir=/ft/runs/inkling-spider-s0/train --report_to=none
```

This needs one H200 (`halo:hopper-1.3.0`) and the prepared rows at `/ft/data/spider_sql/sft_effort_none.jsonl`. To
make them, run `python -m ft.spider_sql.prep --out /ft/data/spider_sql` and then
`python -m ft.spider_sql.effort_rows --out /ft/data/spider_sql`, or use the published dataset. Then
`python ft/engine_adapter.py --adapter <run>/final --out <run>/engine-adapter` writes the adapter vLLM loads. The
full pipeline, from prep through SFT and eval, runs on Modal through `ft/modal_eval.py` (`competition/FT-PIPELINE.md`).
The eval command in the manifest scores any model a vLLM server serves as `ftmodel`. The manifest's notes give the
base and base-plus-adapter server lines. The command prints the execution accuracy on its last line.

## What it builds on

- Spider 1.0 (Yu et al., 2018), CC BY-SA 4.0: training and eval data.
- LoRA (Hu et al., 2021), through Halo's PEFT path.

## Limits

- Only Spider dev was tested: English questions over small SQLite databases, one query per question.
- Spider dev has been public since 2018, so both models may have seen it. No newer out-of-distribution set was run.
- Measured at reasoning effort none only. The tuned model is trained on replies with no thinking and likely thinks
  less. General chat, tool use and image input were not evaluated after training.

## Acknowledgment

- Rules read and accepted by: @raunak2007, 2026-12-01
