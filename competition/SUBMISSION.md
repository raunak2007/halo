# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

We post-trained Nemotron 3.5 Lightning with Halo LoRA SFT to write SQLite queries for questions about databases it has
never seen, with thinking off. On Spider dev (1,034 questions), greedy, its execution accuracy rose from
**67.41% to 72.63%** (+5.22 pt). Lightning is NVIDIA's 30B mixture-of-experts model with about 3B parameters active per
token, and thinking off is the fast mode it is served in.

1. `ft/spider_sql/prep.py` downloads Spider 1.0. Each training row is a fixed system turn, the database's
   `CREATE TABLE` statements read from its SQLite file plus the question, and the gold query as the reply.
2. Spider's dev databases are disjoint from train by design. We also check that no train database shares an eval
   database's tables and columns; that check dropped 0 rows. `ft/dedupe.py` drops the 71 train rows that share a word
   13-gram of question plus SQL with a dev item, leaving 6,929 rows.
3. `ft/spider_sql/sft-nemotron3.5-lightning-spider-lora.yaml` trains a rank-32 LoRA on the 6 attention layers and the
   23 Mamba layers. The routed experts and the router stay frozen. It runs at ep8 on one 8× H100 node, for 2 epochs,
   in about 3.5 minutes of training. `ft/modal_eval.py::merge` then merges the adapter into the base on a CPU
   container. The merged weights are what we evaluated. We publish the adapter (about 37 MB), and the same merge
   rebuilds the merged weights from it.
4. Training and serving both run with thinking off. The hub template renders each training reply as
   `<think></think>` plus the query, and the server runs with `enable_thinking: false`, whose prompt ends in the
   same `<think></think>`.
5. `ft/spider_sql/score.py` scores by execution: it runs each reply's SQL read-only on the question's database and
   compares its rows with the gold query's.

The claim is generalization to new databases: all 1,034 dev questions are on 20 databases no training row uses.

## Result

The tuned score is the mean of 3 training seeds: 72.82, 72.44 and 72.63 (seeds 0, 1 and 2; sd 0.19). The last column
counts the questions that only the tuned model or only the base got right.

| Seed | Tuned | Δ | Paired 95% CI | Tuned only / base only |
|---|---|---|---|---|
| 0 | 72.82 | +5.42 | [+2.90, +7.93] | 121 / 65 |
| 1 | 72.44 | +5.03 | [+2.51, +7.54] | 117 / 65 |
| 2 | 72.63 | +5.22 | [+2.71, +7.74] | 117 / 63 |

- About half of the gain comes from answer format. The base gave no query for 41 questions, only a bare answer such
  as "USA". Every tuned model gives a query for all 1,034, and gets 28, 27 and 29 of those 41 right: 2.71, 2.61
  and 2.80 pt.
- The other half is better SQL. On the 993 questions where the base wrote SQL, the base is 70.19% correct and the
  tuned models score 73.01, 72.71 and 72.71. Their gains are +2.82 pt (95% CI [+0.40, +5.34]), +2.52 [+0.10, +5.04]
  and +2.52 [+0.10, +5.04]. This half clears zero on every seed, but only just.

Both models were served by vLLM from `halo:vllm-0.32.0` (the moving tag as Modal cached it; reproduce with `halo:vllm-0.32.0-1.3.0`) on one H200, at temperature 0, with at most 512 new
tokens, a fixed "reply with the query only" system prompt and thinking off. Training seed 0 is the published model.

## How to reproduce

```bash
torchrun --nproc_per_node=8 scripts/training/sft.py ft/spider_sql/sft-nemotron3.5-lightning-spider-lora.yaml --output_dir=/ft/runs/nemo-spider-s0/train --report_to=none
python scripts/after_training/merge_peft_adapters.py --adapter_dir <the run's last checkpoint, or the published adapter> --output_dir <merged> --base_revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9
```

This needs one 8-GPU H100 node and the prepared data at `/ft/data/spider_sql/sft.jsonl` (`python -m
ft.spider_sql.prep --out /ft/data/spider_sql`, or the published dataset). The full pipeline, from prep through SFT,
merge and eval, runs on Modal through `ft/modal_eval.py` (`competition/FT-PIPELINE.md`). The eval command in the
manifest scores any model a vLLM server serves as `ftmodel`. Start that server with thinking off, as the manifest's
notes give, and the command prints the execution accuracy on its last line.

## What it builds on

- Spider 1.0 (Yu et al., 2018), CC BY-SA 4.0: training and eval data.
- LoRA (Hu et al., 2021), through Halo's PEFT path.

## Limits

- Only Spider dev was tested: English questions over small SQLite databases, one query per question.
- Spider dev has been public since 2018, so both models may have seen it. No newer out-of-distribution set was run.
- Measured with thinking off only. Thinking on, general chat, instruction following and tool use were not evaluated.

## Acknowledgment

- Rules read and accepted by: @raunak2007, 2026-12-01
