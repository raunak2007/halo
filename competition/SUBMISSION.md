# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-1.7B
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

We post-trained Qwen3-1.7B in non-thinking mode with Halo SFT on its own correct solutions to GSM8K training questions
(rejection-sampling fine-tuning).
1. `ft/hf_gsm8k/prep.py` builds the data. `ft/dedupe.py` drops every training question that shares a word 13-gram
   with, or is a MinHash near-duplicate (Jaccard ≥ 0.7) of, an item of GSM8K test, GSM-Symbolic main, or the GSM8K
   questions GSM-Symbolic was made from.
2. The base model sampled 8 answers per remaining question on Modal.
3. `ft/rft_build.py` kept correct, untruncated answers to questions solved sometimes but not always: 3,715 rows from
   1,936 questions.
4. `ft/hf_gsm8k/sft-qwen3-1.7b-rft.yaml` fine-tunes the full model on them for 2 epochs.

The claim is generalization: the headline eval is GSM-Symbolic, fresh variants of the GSM8K test questions with new
names and numbers, which the model never saw.

## Result

GSM-Symbolic main (5,000 items), greedy, success@1: **74.60% → 78.38%** (+3.78 pt). The value is the mean of 3
training seeds: 78.74, 77.64 and 78.76 (seeds 0, 1 and 2).
- Paired per problem, seed 0 against the base: 95% bootstrap CI [+3.02, +5.26] pt.
- Exact McNemar p = 6.8e-13. Seeds 1 and 2 give p = 4.5e-7 and 1.2e-12.

Guard, GSM8K test (1,319 items): 80.82% → 82.56 / 83.09 / 82.11 (mean 82.59%, +1.77 pt), with McNemar p = 0.075,
0.020 and 0.23.

Conditions: one H100, vLLM from `halo:vllm-0.32.0`, temperature 0, at most 1,024 new tokens, `\boxed{}` system prompt
with `/no_think`. Training seed 0 is the published model.

## How to reproduce

```bash
python scripts/training/sft.py ft/hf_gsm8k/sft-qwen3-1.7b-rft.yaml --output_dir=/ft/runs/hf-gsm8k-rft/train --report_to=none
```

This needs one H100 and takes about 4 minutes, 107 s of it training. The full pipeline, from data prep through RFT
sampling, SFT and eval, runs on Modal through `ft/modal_eval.py` (`competition/FT-PIPELINE.md`). The eval command in
the manifest scores any model a vLLM server serves as `ftmodel`.

## What it builds on

<!-- To fill: the same entries as builds_on. Ask the team; candidates are RFT (Yuan et al., 2023) and STaR
(Zelikman et al., 2022) as the method, plus GSM8K and GSM-Symbolic as data. -->

## Limits

- Only English grade-school arithmetic in non-thinking mode was tested. Thinking mode and other tasks were not.
- MMLU drops from 50.43 to 38.91, 36.90 and 34.49 (all 14,042 test questions, asked for a single letter, at most 512
  new tokens). The tuned models reason step by step instead of answering with the letter: letter-first replies fall
  from 7,237 to 2,228, 1,126 and 620, and replies cut at the token cap rise from 516 to 1,157, 1,292 and 1,418. On the
  questions both answer letter-first, the tuned seeds are within 1.3 points of the base. Mixing the base model's own
  short answers to non-math prompts into the training set might keep the habit with math; we have not tried it.
- The GSM8K test gain is small: the paired test clears p < 0.05 for one seed of three.
- There was one RFT round, sampled from the base model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
