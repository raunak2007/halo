# Inkling-2-Mini writes correct SQL for 82.01% of questions on unseen Spider databases, up from 71.66%

Team lead: @raunak2007
Track: ft-inkling (thinkingmachines/Inkling-2-Mini)
Code: https://github.com/raunak2007/halo/tree/ft-inkling
Model (LoRA adapter): https://huggingface.co/raunak2007/inkling2-mini-spider-sql/tree/exec-feedback
Training data: https://huggingface.co/datasets/raunak2007/inkling2-mini-spider-sql-data/tree/exec-feedback

## What we did and why

Inkling-2-Mini is Thinking Machines' looped mixture-of-experts model. It has 26B parameters, 3.5B of them active, and
it runs its middle 12 layers three times per token. We asked it to write one SQLite query for each Spider dev
question, at the lowest reasoning effort. The base model gets the right rows for 71.66% of the questions, and for 22
of them it gives no query at all.

We trained a LoRA adapter for it with Halo on Spider train, in two stages, and tested it only on databases it never
saw in training. The first stage learns from the gold queries. The second lets the model learn from its own queries,
the ones that run and return the right rows. It now gets 82.01% right and writes a query every time. Most of the gain
is better SQL. On the questions the base model did answer with SQL, seed 0 goes from 73.22% to 81.62%. The second
stage adds 1.97 points over the first stage alone, with a 95% interval of +0.93 to +3.03.

The first stage used about 5 GPU-hours, about $25 of credits. The second added about 5.6 GPU-hours for its three
training runs and the sampling.

## Method

1. **Data.** Spider 1.0 train: 7,000 questions over 140 SQLite databases, each with a gold query written by an
   annotator. A training row is a chat:
   - system: "You write one SQLite query that answers the question over the database below. Reply with the query
     only."
   - user: the database's `CREATE TABLE` statements, read from its SQLite file, then the question.
   - assistant: the gold query.
2. **Reasoning effort.** Inkling's template ends every prompt with a "Thinking effort level" line and defaults it to 0.9.
   Each row carries `reasoning_effort: none`, so it renders "Thinking effort level: 0", and the eval server sends the
   same effort by default.
3. **No overlap with the eval.** Spider dev's 20 databases are not in train. We drop a train row if its database has an
   eval database's tables and columns (none did). We also drop it if its question plus SQL shares a word 13-gram with a
   dev item, or is a MinHash near-duplicate of one (Jaccard ≥ 0.7). Together these checks drop 71 rows and leave 6,929.
4. **Train.** Halo SFT with LoRA, rank 32 and alpha 64, on the text tower's attention projections (q, k, v, the
   relative position bias and o) in all 24 layers, with loss on the reply only. The 128 experts, the router and the
   vision tower are frozen.
   - One H200 holds the release dequantized to bf16. Rows are packed to 8,192 tokens, two packed rows a step, for 2
     epochs (528 steps) at lr 1e-4 cosine.
   - We fixed these settings before any eval and never tuned them.
5. **Execution feedback** (`ft/spider_sql/exec_rft.py`). The stage-4 adapter (seed 0) answers every train question 8
   times at temperature 1.0. Each answer runs on its database:
   - 3,456 questions were solved sometimes, 2,923 always, and 550 never.
   - For each question we keep up to 2 distinct queries that return the gold rows and are written unlike the gold
     query (6,427 rows).
   - For each never-solved question we add one more copy of its gold row (550 rows).
   - The kept queries pass the same overlap check as the gold rows, on question plus SQL. It drops 32, all SQL
     boilerplate (long JOIN chains) under dev questions that differ.
   - That gives 13,874 rows with the 6,929 gold rows.

   A fresh LoRA trains from the release on them with every stage-4 setting unchanged
   (`sft-inkling2-mini-spider-exec-lora.yaml`), 1,078 steps, about 105 minutes on one H200. The settings were again
   fixed before any eval.
6. **Serve.** vLLM refuses bf16 expert weights for Inkling 2, so a merged model cannot serve. The adapter is served on
   the release instead, over its NVFP4/MXFP8 experts. Halo saves the adapter under its own module names, and
   `ft/engine_adapter.py` converts it to the release's hub names with the LoRA scaling folded in, using the functions
   behind Halo's `export-engine-adapter`. It also checks every module name against the release's checkpoint.
7. **Evaluate.** Halo's `eval_env.py` (`exam_qa`, one turn, greedy, at most 1,024 new tokens) collects each model's
   reply to the 1,034 dev questions from a vLLM v0.35.0 server on one H100.
   - As its model card says, effort 0 does not stop Inkling-2-Mini from thinking. The model writes a short thinking block
     before its reply. vLLM's `inkling` reasoning parser moves that block into `reasoning_content`, and only the reply
     is scored, for both models.
   - `ft/spider_sql/score.py` takes the SQL from each reply the same way for both models: the first fenced block, else
     from the first `SELECT` or `WITH`, cut at the first `;`.
   - It runs the SQL read-only on the question's database with a 30 s cutoff. A reply is correct when its rows equal
     the gold query's: as a multiset, or in order when the gold query has `ORDER BY`. The score is Spider's execution
     accuracy.

## Results

Every run below was served in one session: the base, the three final adapters and the three stage-4 adapters.

| Eval set | Questions | Base | Tuned (seeds 0 / 1 / 2) | Mean | Δ |
|---|---|---|---|---|---|
| Spider dev, unseen databases | 1,034 | 71.66 | 81.43 / 82.88 / 81.72 | **82.01** | **+10.35** |
| the same, stage 4 alone (gold queries only) | 1,034 | 71.66 | 79.79 / 79.88 / 80.46 | 80.04 | +8.38 |

- Greedy decoding gives the same answers on every eval seed, so we repeat the training instead: three runs that
  differ only in the seed.
- We paired each seed with the base question by question:

  | Seed | Δ, 95% bootstrap CI, questions fixed / broken |
  |---|---|
  | 0 | +9.77, [+6.96, +12.48], 162 / 61 |
  | 1 | +11.22, [+8.51, +13.93], 167 / 51 |
  | 2 | +10.06, [+7.35, +12.77], 162 / 58 |

- The base gave no query for 22 questions, and every tuned model gives one for all 1,034. Splitting the questions by
  whether the base wrote SQL separates the gain from format and the gain from better SQL:

  | Seed | The 1,012 the base answered with SQL (base 73.22%) | The 22 it did not |
  |---|---|---|
  | 0 | 81.62%, +8.40, CI [+5.73, +11.17] | 16 right, 1.55 pt |
  | 1 | 83.30%, +10.08, CI [+7.41, +12.85] | 14 right, 1.35 pt |
  | 2 | 82.11%, +8.89, CI [+6.23, +11.66] | 14 right, 1.35 pt |

  About 1.4 of the points come from questions the base left without SQL. The rest is better SQL where both models
  wrote a query.
- **What execution feedback adds.** We paired each question's mean correctness over the three final seeds with its
  mean over the three stage-4 seeds:
  - +1.97 points, 95% bootstrap CI [+0.93, +3.03];
  - better on 97 questions, worse on 53;
  - per seed +1.64 [+0.00, +3.29], +3.00 [+1.35, +4.74] and +1.26 [−0.48, +3.09].

  An earlier session, before the 32 overlapping variants were dropped, gave +1.58 [+0.55, +2.64] over the same
  stage-4 adapters.
- Greedy vLLM output is not bit-stable from session to session: the base scored 71.47 in our first session and 71.66
  here, and the stage-4 seeds 79.98 / 79.30 / 80.75 there and 79.79 / 79.88 / 80.46 here. Every comparison above is
  within one session.

## The reasoning parser

Our first 20-question smoke test of the base, served without `--reasoning-parser inkling`, scored 6 of 20. With no
parser, vLLM drops the special tokens that mark where thinking ends and the reply begins. It returns both as one
string, such as "…Need reply with query only. Ensure no extra text.SELECT COUNT(*) …", and the scorer reads broken
SQL from it. Every number above comes from a server run with the parser, for the base and the tuned model alike.

## How to reproduce

All of this runs from `ft/` on the `ft-inkling` branch. The whole pipeline is in `competition/FT-PIPELINE.md`.

```bash
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out /ft/data/spider_sql
modal run ft/modal_eval.py::main --prep ft.spider_sql.effort_rows --prep-out /ft/data/spider_sql
modal run ft/modal_eval.py::sft --config ft/spider_sql/sft-inkling2-mini-spider-lora.yaml --tag inkling-spider-s0 \
  --gpu H200 --memory 120 \
  --post "python /ftcode/ft/engine_adapter.py --adapter /ft/runs/inkling-spider-s0/final --out /ft/runs/inkling-spider-s0/engine-adapter"
# stage 5: 8 answers per train question from that adapter, then the execution-filtered rows
modal run ft/modal_eval.py::main --model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --adapter /ft/runs/inkling-spider-s0/engine-adapter --dataset /ft/data/spider_sql/train_prompts.jsonl \
  --tag inkling-sample-exec --num-samples 8 --temperature 1.0 --save-trajectories   # plus the eval's server flags
python -m ft.spider_sql.exec_rft --trajectories /ft/runs/inkling-sample-exec/seed0.trajectories.jsonl \
  --prompts /ft/data/spider_sql/train_prompts.jsonl --sft /ft/data/spider_sql/sft_effort_none.jsonl \
  --db-dir /ft/data/spider_sql/spider/database --eval /ft/data/spider_sql/eval/spider_dev.jsonl \
  --per-question 2 --hard-copies 1 --out /ft/data/spider_sql/sft_exec_inkling.jsonl \
  --report /ft/data/spider_sql/sft_exec_inkling_dedupe_report.json
modal run ft/modal_eval.py::sft --config ft/spider_sql/sft-inkling2-mini-spider-exec-lora.yaml --tag inkling-exec2-s0 \
  --gpu H200 --memory 120 \
  --post "python /ftcode/ft/engine_adapter.py --adapter /ft/runs/inkling-exec2-s0/final --out /ft/runs/inkling-exec2-s0/engine-adapter"
# then the base and base-plus-adapter evals on vllm/vllm-openai:v0.35.0, each scored by ft/spider_sql/score.py
```

Without Modal, the final training step is `python scripts/training/sft.py
ft/spider_sql/sft-inkling2-mini-spider-exec-lora.yaml --report_to=none` in the Halo Hopper image, on the published
`train/sft_exec_inkling.jsonl`, followed by `python ft/engine_adapter.py`. The eval command in
`competition/submission.yaml` prepares Spider dev and scores any model a vLLM server serves as `ftmodel`. For ours,
serve the release with `--enable-lora --lora-target-modules qkvr wo_ud --lora-modules ftmodel=<the downloaded adapter>`,
`--reasoning-parser inkling` and reasoning effort none, as the manifest's notes give. The command prints the execution
accuracy on its last line.

## Third-party materials

- Model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), revision
  `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache-2.0, used under Thinking Machines' Model Acceptable Use Policy,
  which covers modified versions such as our adapter.
- Data: [Spider 1.0](https://yale-lily.github.io/spider) (Yu et al., 2018, *Spider: A Large-Scale Human-Labeled
  Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*), CC BY-SA 4.0. We use the official
  `spider_data.zip` (sha256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`): train for
  training, dev for evaluation. Our training rows are an adaptation of Spider and are published under CC BY-SA 4.0.
- Method: LoRA (Hu et al., 2021) through Halo's PEFT path.
- Software: [Halo](https://github.com/whitecircle/halo) 1.3.0 (`competition` branch) for training; upstream vLLM
  v0.35.0 (`vllm/vllm-openai:v0.35.0`) for serving.

## Limits

- We tested only Spider dev: English questions over small SQLite databases, one query per question, no other SQL
  dialect and no multi-turn use.
- Spider dev has been public since 2018, so both models may have seen it during pretraining. The databases are new to
  our fine-tuning, but we did not run a newer out-of-distribution set such as BIRD.
- We measured at reasoning effort none only. The tuned model is trained on replies with no thinking block and likely
  thinks less, which the score does not count but a user would notice. We did not evaluate other efforts, general
  chat, tool use or image input after training, so a regression there is possible.
- The adapter trained over bf16 experts and is served over the release's NVFP4/MXFP8 experts. Base and tuned are
  served alike, so the comparison holds, but the adapter sees slightly different expert outputs than it trained on.
- Execution feedback keeps any query that returns the gold rows on its training database, including one that
  matches them by coincidence there; the gold rows stay in the training set beside them.

## Platforms used

- **Modal**: every GPU and CPU job, through `ft/modal_eval.py`.
  - Spider download, prep, dedupe and the effort rows on a CPU container from `halo:hopper-1.3.0`.
  - vLLM serving for the base and tuned evals on one H100 each, with the tuned model served as the base plus the
    adapter. The eval client and execution scoring ran on CPU.
  - Three gold-only LoRA SFT runs on one H200 each (`halo:hopper-1.3.0`), 51 minutes of training each, followed by the
    adapter export.
  - Sampling 8 answers to each of the 6,929 train questions from the seed-0 gold-only adapter on one H100 (about 20
    minutes), with the execution filtering on CPU.
  - Three execution-feedback LoRA SFT runs on one H200 each, about 105 minutes of training each, followed by the
    adapter export.
  - The total cost of these jobs is in the opening section.
  - Images: training on `halo:hopper-1.3.0`, every eval on upstream `vllm/vllm-openai:v0.35.0`. Halo's own vLLM image
    for Inkling 2 (`halo:vllm-0.1.dev25249`) predates Inkling-2-Mini, which upstream vLLM serves from v0.35.0.
