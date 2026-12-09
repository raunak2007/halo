# Muse Glimmer 30B writes correct SQL for 79.33% of questions on unseen Spider databases, up from 70.79%

Team lead: @raunak2007
Track: ft-meta (meta-models/Muse-Glimmer-30B)
Code: https://github.com/raunak2007/halo/tree/ft-meta
Model (LoRA adapter): https://huggingface.co/raunak2007/muse-glimmer-30b-spider-sql
Training data: https://huggingface.co/datasets/raunak2007/muse-glimmer-30b-spider-sql-data

## What we did and why

Muse Glimmer is Meta's 30B model for agents that run on local hardware, and querying a database is one of the most
common things an agent does. Out of the box, at low reasoning strength, Glimmer writes a query for every Spider dev
question, and 70.79% of those queries return the right rows. We trained a LoRA adapter for it with Halo on Spider
train, and measured it only on databases that never appear in training. It now gets 79.33% right, still with a query
for every question, so the gain is in the SQL itself.

The whole project, three training seeds and the evals, ran on Modal in about 3.5 GPU-hours on B200 and H200, for about
$30 of credits.

## Method

1. **Data.** Spider 1.0 train: 7,000 questions over 140 SQLite databases, each with a gold query written by an
   annotator. A training row is a chat:
   - system: "You write one SQLite query that answers the question over the database below. Reply with the query
     only.", then a blank line and "Reasoning strength: low."
   - user: the database's `CREATE TABLE` statements, read from its SQLite file, then the question.
   - assistant: the gold query.
2. **Reasoning strength.** Glimmer's chat template appends "Reasoning strength: high." to any system turn that names no
   level. Our replies carry no reasoning, so the rows name the lowest level themselves, and the eval sends the same
   system turn. Rendered with the pinned template, a row's reply trains as `<|start|>assistant to=user<|message|>`
   followed by the query and `<|eot|>`, and the template adds no second level.
3. **No overlap with the eval.** Spider dev's 20 databases are not in train. We drop a train row if its database has an
   eval database's tables and columns (none did). We also drop it if its question plus SQL shares a word 13-gram with a
   dev item, or is a MinHash near-duplicate of one (Jaccard ≥ 0.7). Together these checks drop 71 rows and leave 6,929.
4. **Train.** Halo SFT with LoRA, rank 64 and alpha 128, on the seven attention and MLP projections of all 52 decoder
   layers, with loss on the reply only. The vision tower and projector are untouched.
   - lr 1e-4 cosine with 20 warmup steps, 1 epoch, 16 rows a step: 425 steps, 31 minutes on one B200.
   - We chose one epoch so that three training seeds fit the budget. We fixed these settings before any eval and
     never tuned them.
5. **Evaluate.** Halo's `eval_env.py` (`exam_qa`, one turn, greedy, at most 1,024 new tokens) collects each model's
   reply to the 1,034 dev questions from a vLLM server on one H200.
   - The server runs the pinned template and Muse's tool and reasoning parsers. vLLM runs the tuned model as the base
     plus the adapter (`--enable-lora`), so the eval runs the same adapter we publish.
   - `ft/spider_sql/score.py` takes the SQL from each reply the same way for both models: the first fenced block, else
     from the first `SELECT` or `WITH`, cut at the first `;`.
   - It runs the SQL read-only on the question's database with a 30 s cutoff. A reply is correct when its rows equal
     the gold query's: as a multiset, or in order when the gold query has `ORDER BY`. The score is Spider's execution
     accuracy.

## Results

| Eval set | Questions | Base | Tuned (seeds 0 / 1 / 2) | Mean | Δ |
|---|---|---|---|---|---|
| Spider dev, unseen databases | 1,034 | 70.79 | 79.98 / 78.14 / 79.88 | **79.33** | **+8.54** |

- Greedy decoding gives the same answers on every eval seed, so we repeat the training instead: three runs that
  differ only in the seed.
- We paired each seed with the base question by question:

  | Seed | Δ, 95% bootstrap CI, questions fixed / broken |
  |---|---|
  | 0 | +9.19, [+6.58, +11.80], 151 / 56 |
  | 1 | +7.35, [+4.74, +9.86], 136 / 60 |
  | 2 | +9.09, [+6.58, +11.61], 143 / 49 |

- The gain does not come from answer format. The base and every tuned model give a query for all 1,034 questions; the
  tuned queries are right more often.

## How to reproduce

All of this runs from `ft/` on the `ft-meta` branch. The whole pipeline is in `competition/FT-PIPELINE.md`.

```bash
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out /ft/data/spider_sql
modal run ft/modal_eval.py::main --prep ft.spider_sql.muse_rows --prep-out /ft/data/spider_sql
FT_TRAINER_IMAGE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0 modal run ft/modal_eval.py::sft \
  --config ft/spider_sql/sft-muse-glimmer-30b-spider-lora.yaml --tag muse-spider-s0 --gpu B200 --memory 131072
# then the base and base-plus-adapter evals, each scored by ft/spider_sql/score.py as its --post step (FT-PIPELINE.md)
```

Without Modal, the training step is `python scripts/training/sft.py ft/spider_sql/sft-muse-glimmer-30b-spider-lora.yaml
--report_to=none` in the Halo Blackwell image. The eval command in `competition/submission.yaml` prepares Spider dev and
scores any model a vLLM server serves as `ftmodel`. For ours, serve the base with `--enable-lora --max-lora-rank 64
--lora-modules ftmodel=<the downloaded adapter>`, with the template and parsers the manifest's notes give. The command
prints the execution accuracy on its last line.

## Third-party materials

- Model: [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B), revision
  `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0, used under Meta's Muse Glimmer Usage Policy. Our adapter
  repo carries both files.
- Data: [Spider 1.0](https://yale-lily.github.io/spider) (Yu et al., 2018, *Spider: A Large-Scale Human-Labeled
  Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*), CC BY-SA 4.0. We use the official
  `spider_data.zip` (sha256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`): train for
  training, dev for evaluation. Our training rows are an adaptation of Spider and are published under CC BY-SA 4.0.
- Method: LoRA (Hu et al., 2021) through Halo's PEFT path.
- Software: [Halo](https://github.com/whitecircle/halo) 1.3.0 (`competition` branch), vLLM 0.32.0 in
  `halo:vllm-0.32.0-1.3.0`.

## Limits

- We tested only Spider dev: English questions over small SQLite databases, one query per question, no other SQL
  dialect and no multi-turn use.
- Spider dev has been public since 2018, so both models may have seen it during pretraining. The databases are new to
  our fine-tuning, but we did not run a newer out-of-distribution set such as BIRD.
- We measured at reasoning strength low only. The tuned model is trained to answer with SQL alone. We did not evaluate
  it on other strengths, general chat, tool use, the agentic tasks Glimmer is built for, or image input, so a
  regression there is possible.

## Platforms used

- **Modal**: every GPU and CPU job, through `ft/modal_eval.py`.
  - Spider download, prep, dedupe and the Muse rows on a CPU container from `halo:hopper`.
  - vLLM serving for the base and tuned evals: `halo:vllm-0.32.0-1.3.0`, one H200 each, with the tuned model served as
    the base plus the adapter. The eval client and execution scoring ran on CPU.
  - Three LoRA SFT runs on one B200 each (`halo:blackwell-1.3.0`): 31 minutes of training plus load and save, about
    $9 a run.
  - The total in the opening section includes two seed-1 training attempts that a dropped client connection killed,
    one before training and one at step 168. Seeds 1 and 2 then trained in a deployed
    Modal app (`modal deploy`, then a spawned `run_sft`), which a dropped client cannot cancel.
  - Images: training ran on `halo:blackwell-1.3.0`, and every eval reported here on `halo:vllm-0.32.0-1.3.0`. A first
    base eval on the moving `halo:vllm-0.32.0` tag, which has since been rebuilt past 1.3.0, scored 71.57 and disagrees
    with the pinned base on 20 of the 1,034 questions. We don't use it, so base and tuned models are compared on one
    pinned image.
