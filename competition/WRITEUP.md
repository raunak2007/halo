# Nemotron 3.5 Lightning, thinking off, writes correct SQL for 72.6% of questions on unseen Spider databases, up from 67.4%

Team lead: @raunak2007
Track: ft-nemotron (nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
Code: https://github.com/raunak2007/halo/tree/ft-nemotron
Model (LoRA adapter): https://huggingface.co/raunak2007/nemotron3.5-lightning-spider-sql
Training data: https://huggingface.co/datasets/raunak2007/nemotron3.5-lightning-spider-sql-data

## What we did and why

Nemotron 3.5 Lightning is built for speed. It's a 30B mixture of experts, but only about 3B parameters work on each
token, and it has a thinking switch you turn off when latency matters. Turning a question about a database into a SQL
query is a job you want fast. With thinking off, the base model's queries return the right rows for 67.4% of Spider
dev questions. For 41 of them it doesn't write a query at all. It just gives a bare answer such as "USA".

We trained a LoRA adapter on it with Halo SFT on Spider train, still with thinking off, and tested it only on
databases it never saw in training. It now gets 72.6% of questions right, and it gives a query every time. The three
training runs and the evals took about 3 GPU-hours and about $15 of Modal credits.

## Method

1. **Data.** We train on Spider 1.0 train, 7,000 questions over 140 SQLite databases, each with a gold query written
   by an annotator. A training row is a chat:
   - system: "You write one SQLite query that answers the question over the database below. Reply with the query
     only."
   - user: the database's `CREATE TABLE` statements, read from its SQLite file, then the question.
   - assistant: the gold query.
2. **No overlap with the eval.** Spider dev's 20 databases are not in train. We drop a train row if its database has
   an eval database's tables and columns (none did). We also drop it if its question plus SQL shares a word 13-gram
   with a dev item, or is a MinHash near-duplicate of one (Jaccard ≥ 0.7). That drops 71 rows and leaves 6,929.
3. **Thinking off.** Training and serving both run with thinking off. Lightning's chat template renders an
   assistant turn that has no reasoning as `<think></think>` followed by the reply, so every training row ends in
   `<think></think>` and then the query. The server runs with `enable_thinking: false`, whose generation prompt ends in the same
   `<think></think>`. We rendered both from the hub template at revision `a9904d24` to check they match.
4. **Train.** We train with Halo SFT and LoRA, rank 32 and alpha 64, on the 6 attention layers (q, k, v, o) and the
   23 Mamba layers (in and out projections), with loss on the reply only.
   - The 128 routed experts, the shared expert and the router stay frozen, so the adapter is about 37 MB and Halo's
     `merge_peft_adapters.py` can merge it; that script refuses expert adapters.
   - Training runs at expert parallelism 8 on one 8× H100 node, the layout at which Halo's Lightning recipe was
     measured. Rows are packed to 8,192 tokens, and the learning rate is 1e-4 on a cosine schedule for 2 epochs, about
     3.5 minutes of training per run.
   - The merge runs on a CPU container, so the GPUs aren't paid for while it writes the merged model.
   - We evaluated the merged weights. We publish the adapter because the merged model is 59 GiB. Halo's
     `merge_peft_adapters.py` on the base at revision `a9904d24` turns it back into the model we scored.
   - We fixed these settings before any eval and never tuned them.
5. **Evaluate.** Halo's `eval_env.py` (`exam_qa`, one turn, greedy, at most 512 new tokens) collects each model's
   reply to the 1,034 dev questions from a vLLM server on one H200.
   - `ft/spider_sql/score.py` takes the SQL from each reply the same way for both models: the first fenced block,
     else from the first `SELECT` or `WITH`, cut at the first `;`.
   - It runs the SQL read-only on the question's database with a 30 s cutoff.
   - A reply is correct when its rows equal the gold query's: as a multiset, or in order when the gold query has
     `ORDER BY`. Spider calls this execution accuracy.

## Results

| Eval set | Questions | Base | Tuned (seeds 0 / 1 / 2) | Mean | Δ |
|---|---|---|---|---|---|
| Spider dev, unseen databases, thinking off | 1,034 | 67.41 | 72.82 / 72.44 / 72.63 | **72.63** | **+5.22** |

- Greedy decoding gives the same answers on every eval seed, so we repeat the training instead, with three runs that
  differ only in the seed. Their scores have a standard deviation of 0.19 pt.
- Paired per question against the base, every seed's 95% bootstrap CI excludes zero:

  | Seed | Δ | CI | Questions fixed / broken |
  |---|---|---|---|
  | 0 | +5.42 | [+2.90, +7.93] | 121 / 65 |
  | 1 | +5.03 | [+2.51, +7.54] | 117 / 65 |
  | 2 | +5.22 | [+2.71, +7.74] | 117 / 63 |

- About half of the gain comes from answer format. The base gave no query for 41 questions, and no tuned model
  skips one. Of those 41, the tuned models get 28, 27 and 29 right: 2.71, 2.61 and 2.80 pt of the total.
- The other half is better SQL on questions the base already attempted. On the 993 questions where the base wrote SQL,
  the base is right on 70.19%. The tuned models score:

  | Seed | On the 993 | Δ | 95% CI |
  |---|---|---|---|
  | 0 | 73.01 | +2.82 | [+0.40, +5.34] |
  | 1 | 72.71 | +2.52 | [+0.10, +5.04] |
  | 2 | 72.71 | +2.52 | [+0.10, +5.04] |

  The intervals come from a paired bootstrap over questions with 4,000 resamples. On every seed this half clears
  zero, but only just.
- Each run broke about 65 questions the base got right. The gain is a net figure, not a strict improvement.

## How to reproduce

All of this runs from `ft/` on the `ft-nemotron` branch. The whole pipeline is in `competition/FT-PIPELINE.md`.

```bash
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out /ft/data/spider_sql
modal run ft/modal_eval.py::sft --config ft/spider_sql/sft-nemotron3.5-lightning-spider-lora.yaml \
  --tag nemo-spider-s0 --gpu H100 --nproc 8 --memory 262144
modal run ft/modal_eval.py::merge --config ft/spider_sql/sft-nemotron3.5-lightning-spider-lora.yaml --tag nemo-spider-s0
# then the base and tuned evals, each scored by ft/spider_sql/score.py as its --post step (FT-PIPELINE.md)
```

Without Modal, the training step is `torchrun --nproc_per_node=8 scripts/training/sft.py
ft/spider_sql/sft-nemotron3.5-lightning-spider-lora.yaml --report_to=none` in the Halo image, and
`scripts/after_training/merge_peft_adapters.py` merges the adapter. The eval command in `competition/submission.yaml`
prepares Spider dev and scores any model a vLLM server serves as `ftmodel`. For ours, first merge the published
adapter: `hf download raunak2007/nemotron3.5-lightning-spider-sql --local-dir /tmp/nemo_adapter`, then
`python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/nemo_adapter --output_dir /tmp/nemo_merged
--base_revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. It needs no GPU, only about 128 GB of host RAM. Start
the server on the merged model with `--mamba-ssm-cache-dtype float32
--default-chat-template-kwargs '{"enable_thinking": false}'`, and the command prints the execution accuracy on its
last line.

## Third-party materials

- Model: [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16),
  revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, under the OpenMDW License 1.1. Our adapter repo keeps a copy of
  that licence and NVIDIA's notices, as it requires.
- Data: [Spider 1.0](https://yale-lily.github.io/spider) (Yu et al., 2018, *Spider: A Large-Scale Human-Labeled
  Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*), CC BY-SA 4.0. We use the official
  `spider_data.zip` (sha256 `00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`): train for
  training, dev for evaluation. Our training rows are an adaptation of Spider and are published under CC BY-SA 4.0.
- Method: LoRA (Hu et al., 2021) through Halo's PEFT path.
- Software: [Halo](https://github.com/whitecircle/halo) 1.3.0 (`competition` branch), vLLM 0.32.0 in
  `halo:vllm-0.32.0` (the moving tag as Modal cached it; reproduce with `halo:vllm-0.32.0-1.3.0`).

## Limits

- We tested only Spider dev: English questions over small SQLite databases, one query per question, no other SQL
  dialect and no multi-turn use.
- Spider dev has been public since 2018, so both models may have seen it during pretraining. The databases are new to
  our fine-tuning, but we did not run a newer out-of-distribution set such as BIRD.
- We measured with thinking off only. We did not evaluate the tuned model with thinking on, or on general chat,
  instruction following or tool use, so a regression there is possible.
- The routed experts were not adapted. Expert adapters might add more, at the cost of a 59 GiB fold at every save.

## Platforms used

- **Modal**: every GPU and CPU job, through `ft/modal_eval.py`.
  - Spider download, prep and dedupe on a CPU container from `halo:hopper`.
  - vLLM serving for the base and tuned evals: `halo:vllm-0.32.0`, one H200 each. The eval client and execution
    scoring ran on CPU.
  - Three LoRA SFT runs (`halo:hopper`), each on one 8× H100 node: about 3.5 minutes of training plus start-up, load
    and save.
  - Three adapter merges on a 16-core CPU container.
  - Total: the GPU-hours and credits given in the opening section, for 8× H100 training (three runs of about 4 minutes
    plus load and save) and the H200 evals.
  - Images: our runs used the moving tags `halo:hopper` and `halo:vllm-0.32.0` as Modal first cached them for our
    workspace. Modal caches a registry image by its tag, not its digest, so the base and tuned evals ran on the same
    image. The exact digest was not recorded, and both tags have since been rebuilt as 1.3.1. Reproduce with the
    1.3.0 pins, `halo:hopper-1.3.0` and `halo:vllm-0.32.0-1.3.0`, which `ft/modal_eval.py` now names.
