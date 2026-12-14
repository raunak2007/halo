# A 1.7B model that learns from its own right answers: +3.8 points on fresh GSM-Symbolic problems

Team lead: @raunak2007
Track: ft-hf (Qwen/Qwen3-1.7B)
Code: https://github.com/raunak2007/halo/tree/ft-hf
Model: https://huggingface.co/raunak2007/qwen3-1.7b-gsm8k-rft
Training data: https://huggingface.co/datasets/raunak2007/qwen3-1.7b-gsm8k-rft-data

## What we did and why

Small models often get a grade-school word problem right on one try and wrong on the next. We took Qwen3-1.7B in its
fast non-thinking mode and asked whether training on its own correct answers makes it more reliable on problems it has
never seen. We had it answer each training problem 8 times, and for the problems it only got right some of the time we
kept up to 2 of its correct answers and trained on those. It works. On 5,000 fresh variants of the GSM8K test
questions, it gets 78.38% right, against 74.60% for the base model.

## Method

This is rejection-sampling fine-tuning (RFT), run end to end with Halo:

1. **Prompts.** Start from the 7,473 GSM8K train questions. Drop any that shares a word 13-gram with an eval item, or
   that is a MinHash near-duplicate of one (Jaccard ≥ 0.7). The eval items are GSM8K test, GSM-Symbolic main, and the
   original GSM8K questions GSM-Symbolic was built from. That leaves 7,469 questions.
2. **Sample.** The base model answers each question 8 times at temperature 1.0, served with vLLM.
3. **Filter.** Grade each answer by its last `\boxed{}` number. Questions the model never solved (341) or always
   solved (5,192) teach nothing new, so we drop them. From the 1,936 questions it solved sometimes, we keep up to 2
   distinct correct, untruncated answers each: 3,715 rows.
4. **Train.** Halo SFT, full fine-tune, on the assistant turns only: lr 1e-5 cosine, 2 epochs, effective batch 16,
   packing at 2,048 tokens. That is 98 steps, about 107 s on one H100. We fixed these settings before any eval and
   never tuned them.
5. **Evaluate.** Halo's `eval_env.py` (`exam_qa`), greedy, at most 1,024 new tokens. The base and the tuned model are
   served under the same name and run the same command.

## Results

| Eval set | Items | Base | Tuned (seeds 0 / 1 / 2) | Mean | Δ |
|---|---|---|---|---|---|
| GSM-Symbolic main (fresh) | 5,000 | 74.60 | 78.74 / 77.64 / 78.76 | **78.38** | **+3.78** |
| GSM8K test | 1,319 | 80.82 | 82.56 / 83.09 / 82.11 | 82.59 | +1.77 |

- Greedy decoding gives the same answers on every eval seed, so we repeat the **training** instead: three runs that
  differ only in the seed.
- We test significance per problem (`ft/paired_eval.py`).
  - On GSM-Symbolic, seed 0 against the base: the tuned model alone solves 519 problems and the base alone 312.
    Exact McNemar p = 6.8e-13; 95% bootstrap CI for the gain [+3.02, +5.26] pt. Every seed is significant: seed 1 has
    p = 4.5e-7 and seed 2 has p = 1.2e-12.
  - On GSM8K test the gain is small. Per-seed p is 0.075, 0.020 and 0.23, so we count it as a no-regression check,
    not a claim.
- Greedy vLLM output is not bit-stable from run to run: an earlier base run scored 81.43% on GSM8K. Every number above
  comes from one set of paired runs.

## How to reproduce

All of this runs from `ft/` on the `ft-hf` branch. The whole pipeline is in `competition/FT-PIPELINE.md`.

```bash
modal run ft/modal_eval.py::main --prep ft.hf_gsm8k.prep --prep-out /ft/data/hf_gsm8k
modal run ft/modal_eval.py::main --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --dataset /ft/data/hf_gsm8k/train_prompts.jsonl --tag hf-sample --num-samples 8 --temperature 1.0 \
  --max-workers 256 --save-trajectories \
  --post "python /ftcode/ft/rft_build.py --trajectories /ft/runs/hf-sample/seed0.trajectories.jsonl --out /ft/data/hf_gsm8k/rft_sft.jsonl"
modal run ft/modal_eval.py::sft --config ft/hf_gsm8k/sft-qwen3-1.7b-rft.yaml --tag hf-gsm8k-rft
modal run ft/modal_eval.py::main --model /ft/runs/hf-gsm8k-rft/final \
  --dataset /ft/data/hf_gsm8k/eval/gsm_symbolic_main.jsonl --tag rft-symbolic --save-trajectories
```

Without Modal, the training step is
`python scripts/training/sft.py ft/hf_gsm8k/sft-qwen3-1.7b-rft.yaml --report_to=none` in the Halo image. The eval
command in `competition/submission.yaml` scores any model that a vLLM server serves as `ftmodel`.

## Third-party materials

- Model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), revision
  `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Apache-2.0.
- Training questions: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) `main` train, revision
  `740312add88f781978c0658806c59bc2815b9866`, MIT.
- Eval:
  - GSM8K `main` test, same revision;
  - [apple/GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic) `main` test, revision
    `93b5b3758d9d9841ffe81d6cd2ae2b030685b078`, CC-BY-NC-ND, used for evaluation only and not redistributed.
- Software: [Halo](https://github.com/whitecircle/halo) 1.3.0 (`competition` branch), vLLM 0.32.0 in
  `halo:vllm-0.32.0`.
- Method: rejection-sampling fine-tuning (Yuan et al., 2023, *Scaling Relationship on Learning Mathematical Reasoning
  with Large Language Models*), close to STaR (Zelikman et al., 2022).

## Limits

- We tested only English grade-school arithmetic, in non-thinking mode, with a `\boxed{}` answer format.
- MMLU drops, and the answer format changes with it. We ran all 14,042 MMLU test questions in non-thinking mode (greedy,
  at most 512 new tokens) with a prompt that asks for a single letter. The base scores 50.43 and the tuned seeds 38.91,
  36.90 and 34.49. Even when asked for a letter, the tuned models now work through the question step by step:
  - Letter-first replies fall from 7,237 for the base to 2,228, 1,126 and 620. We count a reply as letter-first when
    its first character after the empty think block is A, B, C or D and the next character is not a letter.
  - Replies cut at the 512-token cap rise from 516 to 1,157, 1,292 and 1,418. Every cut tuned reply is graded wrong.
  - On the questions both models answer letter-first (2,217, 1,116 and 613), the tuned seeds score within 1.3 points
    of the base: 82.2 against 83.4 for seed 0. Those questions are easier than average, so this does not show the
    knowledge is intact. It shows the drop is small where the format holds.
  - A mitigation we have not tried: mix the base model's own short answers to non-math prompts into the training set,
    so the step-by-step habit stays with math prompts.
  - The run summaries and the script that counts these formats are in `competition/results/`.
- We did not run thinking mode or other tasks.
- The training ran one round, sampled from the base model.

## Platforms used

- **Modal**: every GPU and CPU job, through `ft/modal_eval.py`.
  - vLLM sampling of the 59,752 RFT answers, and every eval: `halo:vllm-0.32.0`, one H100 each.
  - Eval clients and data prep, on CPU containers from `halo:hopper`.
  - Three SFT runs on one H100 each, about 107 s per run.
  - Total: about 2 H100-hours, about $8 of Modal credits.
