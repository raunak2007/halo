# Ministral 3 8B learns SQL for databases it has never seen: 63.6% → 77.44% on Spider dev

Team lead: @raunak2007
Track: ft-mistral (mistralai/Ministral-3-8B-Instruct-2512-BF16)
Code: https://github.com/raunak2007/halo/tree/ft-mistral
Model (LoRA adapter): https://huggingface.co/raunak2007/ministral3-8b-spider-sql
Training data: https://huggingface.co/datasets/raunak2007/ministral3-8b-spider-sql-data

## What we did and why

People ask questions of databases all day, and an 8B model that can turn a question into a correct SQL query is small
enough to run next to the data. Out of the box, Ministral 3 8B writes a query for every question we give it, but only
63.6% of those queries return the right rows. We trained it with Halo on Spider, the standard text-to-SQL benchmark,
and measured it only on databases that never appear in training. It now gets 77.44% right (mean of 3 training seeds).

## Method

1. **Data.** Spider 1.0 train: 7,000 questions over 140 SQLite databases, each with a gold query written by an
   annotator. A training row is a chat:
   - system: "You write one SQLite query that answers the question over the database below. Reply with the query
     only." The fixed system turn also keeps the chat template from inserting its default, dated system prompt.
   - user: the database's `CREATE TABLE` statements, read from its SQLite file, then the question.
   - assistant: the gold query.
2. **No overlap with the eval.** Spider dev's 20 databases are not in train. We also drop a train row if its database
   has an eval database's tables and columns (none did), and if its question plus SQL shares a word 13-gram with a
   dev item or is a MinHash near-duplicate of one (Jaccard ≥ 0.7). That drops 71 rows and leaves 6,929.
   No dropped question shares a 13-gram with a dev question: the overlap is SQL structure (in 62 of the 71 the shared
   span lies inside the two queries), and 63 of the 71 dropped queries are JOINs.
3. **Train.** Halo SFT with LoRA, rank 64 and alpha 128 on every attention and MLP projection of the language model,
   loss on the assistant turn only. lr 1e-4 cosine with 20 warmup steps, 2 epochs, 16 rows a step: 850 steps, 39
   minutes on one H100. The adapter is then merged into the base, and the merged model is what we evaluate.
   We publish the adapter (the merged weights are 17 GB); the merge command is below. We fixed these settings before any eval and never tuned them.
4. **Evaluate.** Halo's `eval_env.py` (`exam_qa`, one turn, greedy, at most 512 new tokens) collects each model's
   reply to the 1,034 dev questions. `ft/spider_sql/score.py` then takes the SQL from each reply the same way for
   both models (the first fenced block, else from the first `SELECT` or `WITH`, cut at the first `;`). It runs the
   SQL read-only on the question's database with a 30 s cutoff. A reply is correct when its rows equal the gold
   query's: as a multiset, or in order when the gold query has `ORDER BY`. This is Spider's execution accuracy.

## Results

| Eval set | Questions | Base | Tuned (seeds 0 / 1 / 2) | Mean | Δ |
|---|---|---|---|---|---|
| Spider dev, unseen databases | 1,034 | 63.64 | 76.50 / 78.05 / 77.76 | **77.44** | **+13.80** |

- Greedy decoding gives the same answers on every eval seed, so we repeat the **training** instead: three runs that
  differ only in the seed.
- Paired per question, seed 0 against the base: the tuned model alone gets 202 questions right and the base alone 69.
  The gain is +12.86 pt with a 95% bootstrap CI of [+9.86, +15.86]. Seed 1: +14.41 pt, CI [+11.41, +17.41], tuned-only/base-only 213/64. Seed 2: +14.12 pt, CI [+11.22, +17.02], tuned-only/base-only 207/61.
- The gain is not answer format. Both models give a query for all 1,034 questions; the base's queries are
  just wrong more often.
- Held-out loss on a 2% split (139 rows) fell from 0.295 after epoch 1 to 0.258 after epoch 2 (seed 1: 0.291 to
  0.257). We publish the epoch-2 model as planned, and did not measure execution accuracy after epoch 1.

## How to reproduce

All of this runs from `ft/` on the `ft-mistral` branch. The whole pipeline is in `competition/FT-PIPELINE.md`.

```bash
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out /ft/data/spider_sql
modal run ft/modal_eval.py::sft --config ft/spider_sql/sft-ministral3-8b-spider-lora.yaml --tag mistral-spider --merge
# then the base and tuned evals, each scored by ft/spider_sql/score.py as its --post step (FT-PIPELINE.md)
```

Without Modal, the training step is
`python scripts/training/sft.py ft/spider_sql/sft-ministral3-8b-spider-lora.yaml --report_to=none` in the Halo image,
and `scripts/after_training/merge_peft_adapters.py` merges the adapter. To rebuild the evaluated model from the
published adapter:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('raunak2007/ministral3-8b-spider-sql', local_dir='/tmp/ms-adapter')"
python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/ms-adapter --output_dir /tmp/ms-merged --base_revision fb3313d27dd71163eb24636a1845883489b542f2
vllm serve /tmp/ms-merged --served-model-name ftmodel --max-model-len 8192 --seed 0
# the base, for comparison:
# vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --revision fb3313d27dd71163eb24636a1845883489b542f2 --served-model-name ftmodel --max-model-len 8192 --seed 0
```

The adapter also loads with PEFT on the base at revision `fb3313d2`, but our numbers come from the merged weights. The eval command in
`competition/submission.yaml` prepares Spider dev, scores any model a vLLM server serves as `ftmodel`, and prints the
execution accuracy on its last line.

## Third-party materials

- Model: [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16),
  revision `fb3313d27dd71163eb24636a1845883489b542f2`, Apache-2.0.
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
- The tuned model is trained to answer with SQL only, so it no longer explains its queries. We did not evaluate general
  chat, instruction following or the vision tower, so a regression there is possible.

## Platforms used

- **Modal**: every GPU and CPU job, through `ft/modal_eval.py`.
  - Spider download, prep and dedupe on a CPU container from `halo:hopper`.
  - vLLM serving for the base and tuned evals: `halo:vllm-0.32.0`, one H100 each, about 6 minutes per eval job
    including the weight load. The eval client and execution scoring ran on CPU.
  - Three LoRA SFT runs plus adapter merges on one H100 each (`halo:hopper`), about 45 minutes per run.
  - Total: about 2.7 GPU-hours, about $11 of credits.
  - Images: our runs used the moving tags `halo:hopper` and `halo:vllm-0.32.0` as Modal first cached them for our
    workspace. Modal caches a registry image by its tag, not its digest, so the base and tuned evals ran on the same
    image, but the exact digest was not recorded, and both tags have since been rebuilt as 1.3.1. Reproduce with the
    1.3.0 pins, `halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`, which `ft/modal_eval.py` now names.
