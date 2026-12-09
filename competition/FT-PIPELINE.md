# Post-training (ft-*) pipeline

The shared pieces every ft track plugs into. Code is in `ft/`, cards in `competition/ft-cards/`.

## Interfaces

- **Data rows.** Task prep scripts (`ft/<task>/prep.py`, run as `python -m ft.<task>.prep --out <dir>`) write JSONL:
  - `<dir>/train_prompts.jsonl`, deduped, and `<dir>/eval/<set>.jsonl`, each row `{id, question, answer}`.
  - Multiple-choice rows add `choices` (a list) and give `answer` as a letter. Pass `--eval-extra "--context_fields choices"`.
  - Prep calls `ft.dedupe.dedupe(train_rows, fields, [(name, rows, fields), ...])` and writes `dedupe_report.json`.
- **Dedupe.** `ft/dedupe.py --train … --text-fields question --eval name=path:field … --out … --report …`. It uses a word 13-gram or MinHash at 0.7 and runs in about 2 s for 7k × 6k rows.
- **Eval.** `modal run ft/modal_eval.py::main --model <hub id or /ft path> [--adapter <path>] --dataset <hub id or /ft/…jsonl> --tag <name>`. vLLM runs in a plain GPU function behind a `modal.forward` tunnel; it publishes the URL in an ephemeral `modal.Dict` and stops when the eval marks it `done`. `::plumbing` checks that path on CPU with a fake `/v1/models`.
  - Inside, vLLM serves the model on `--gpu` (default H100) from Halo's vLLM image as `ftmodel`. Halo's `eval_env.py` then scores it per `--seeds`.
  - Defaults: `exam_qa` env, one turn, temperature 0, 1,024 tokens, and a `\boxed{}` system prompt with `/no_think`. Override with `--env-type`, `--system-prompt`, `--max-tokens` and `--eval-extra`.
  - Output: `/ft/runs/<tag>/summary.json` on the `halo-ft` volume.
  - The judges' `eval_command` is the inner `eval_env.py` line the log prints, run against any server.
  - At temperature 0 every seed gives the same answers, so the judges' 3 seeds measure no sampling noise. That's fine for a greedy eval, but say so on the card. For the noise, use `ft/paired_eval.py` (McNemar plus bootstrap over problems), not the seed spread.
  - A LoRA adapter above rank 64 needs `--max-lora-rank <r>`.
- **Sampling (RFT).** The same entrypoint with `--num-samples 8 --temperature 1.0 --save-trajectories`, plus `--post "python /ftcode/ft/rft_build.py --trajectories /ft/runs/<tag>/seed0.trajectories.jsonl --out /ft/data/<task>/rft_sft.jsonl"`.
- **SFT.** `modal run ft/modal_eval.py::sft --config ft/<task>/<recipe>.yaml --tag <run> [--gpu H100] [--nproc 4] [--merge]`.
  - The last checkpoint plus tokenizer lands in `/ft/runs/<run>/final`.
  - `--nproc` above 1 runs torchrun (FSDP2) on that many GPUs.
  - `--merge` folds a LoRA adapter into its base at `/ft/runs/<run>/merged`, for a family whose adapters vLLM won't serve.
  - A `--post` step's output is kept in `summary.json` as `post_output`.
- **Cards.** Fill `competition/ft-cards/MODEL_CARD.md` and `DATASET_CARD.md`. The first line names the competition and the track.

## ft-hf: Qwen3-1.7B on GSM8K (about $10-15 on Modal)

Run from the repo root with `HALO_SRC` set to a Halo worktree that nothing commits to during the run (concurrent commits break the upload). It is required.

```bash
modal run ft/modal_eval.py::plumbing                                                         # CPU, cents: tunnel + Dict handshake
modal run ft/modal_eval.py::main --prep ft.hf_gsm8k.prep --prep-out /ft/data/hf_gsm8k            # CPU, cents
M="--model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
modal run ft/modal_eval.py::main $M --dataset /ft/data/hf_gsm8k/eval/gsm8k_test.jsonl --num-examples 20 --tag smoke  # format check
modal run ft/modal_eval.py::main $M --dataset /ft/data/hf_gsm8k/eval/gsm8k_test.jsonl --tag base-gsm8k
modal run ft/modal_eval.py::main $M --dataset /ft/data/hf_gsm8k/eval/gsm_symbolic_main.jsonl --tag base-symbolic
modal run ft/modal_eval.py::main $M --dataset /ft/data/hf_gsm8k/train_prompts.jsonl --tag hf-sample \
    --num-samples 8 --temperature 1.0 --max-workers 256 --save-trajectories \
    --post "python /ftcode/ft/rft_build.py --trajectories /ft/runs/hf-sample/seed0.trajectories.jsonl --out /ft/data/hf_gsm8k/rft_sft.jsonl"
modal run ft/modal_eval.py::sft --config ft/hf_gsm8k/sft-qwen3-1.7b-rft.yaml --tag hf-gsm8k-rft
F="--model /ft/runs/hf-gsm8k-rft/final"
modal run ft/modal_eval.py::main $F --dataset /ft/data/hf_gsm8k/eval/gsm8k_test.jsonl --tag rft-gsm8k
modal run ft/modal_eval.py::main $F --dataset /ft/data/hf_gsm8k/eval/gsm_symbolic_main.jsonl --tag rft-symbolic
```

- The smoke run's 20 answers should mostly grade 1. If they grade 0, the answers aren't reaching `\boxed{}`: read `/ft/runs/smoke/seed0.json` before spending more.
- `ft/hf_gsm8k/grpo-qwen3-1.7b-gsm8k.yaml` is the online-GRPO alternative, for a 2-GPU Docker host. It needs the vLLM and trainer images side by side.
- GSM-Symbolic is CC-BY-NC-ND. Score on it, but list `apple/GSM-Symbolic` plus the prep script as eval data rather than republishing a copy. GSM8K is MIT.
