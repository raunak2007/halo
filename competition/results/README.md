# ft-hf results

Each folder is one eval run. `summary.json` is the summary `ft/modal_eval.py` wrote: the run's tag, the `eval_env.py`
arguments and exam_qa's `success@1`, which is the metric. The per-item trajectories stayed on the run volume.

| Eval set | Items | Base | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| `gsm-symbolic-main` | 5,000 | 74.60 | 78.74 | 77.64 | 78.76 |
| `gsm8k-test` | 1,319 | 80.82 | 82.56 | 83.09 | 82.11 |
| `mmlu` (all 57 subjects, test) | 14,042 | 50.43 | 38.91 | 36.90 | 34.49 |

The GSM runs are greedy with at most 1,024 new tokens and the system prompt "Solve the problem step by step and put
your final numeric answer in \boxed{}. /no_think". The MMLU runs are greedy with at most 512 new tokens and "Answer the
multiple-choice question with a single letter. /no_think"; exam_qa grades the letter.

`mmlu/mmlu_format.py` counts the reply formats behind the MMLU drop from the trajectories:

| Run | Letter-first replies | Length-capped replies | Items both answer letter-first | Base on those | Tuned on those |
|---|---|---|---|---|---|
| base | 7,237 | 516 | | | |
| seed 0 | 2,228 | 1,157 | 2,217 | 83.4 | 82.2 |
| seed 1 | 1,126 | 1,292 | 1,116 | 87.3 | 86.8 |
| seed 2 | 620 | 1,418 | 613 | 90.0 | 88.7 |

Letter-first: after the empty think block, the reply's first non-space character is A, B, C or D and the next
character is not a letter. Length-capped: the reply stopped at the 512-token cap.
