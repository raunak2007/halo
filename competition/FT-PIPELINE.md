# Post-training (ft-*) pipeline

The shared pieces every ft track plugs into. Code is in `ft/`, cards on the model and dataset repos.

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
- **Cards.** The model and dataset repos carry the cards. The first line names the competition and the track.

## ft-mistral: Ministral 3 8B on Spider text-to-SQL

LoRA SFT on Spider train, scored by execution accuracy on Spider dev (1,034 questions on 20 databases no train row
uses). `eval_env.py` runs `exam_qa` free-form and its reward is not the score: `ft/spider_sql/score.py` runs each
reply's SQL against the database as the `--post` step and writes `execution_summary.json` beside the trajectories.

```bash
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out /ft/data/spider_sql                   # CPU, fetches Spider
M=(--model mistralai/Ministral-3-8B-Instruct-2512-BF16 --revision fb3313d27dd71163eb24636a1845883489b542f2)
D=/ft/data/spider_sql
S="You write one SQLite query that answers the question over the database below. Reply with the query only."
E=(--dataset $D/eval/spider_dev.jsonl --system-prompt "$S" --max-tokens 512 --max-model-len 8192 --save-trajectories)
P="python /ftcode/ft/spider_sql/score.py --eval $D/eval/spider_dev.jsonl --db-dir $D/spider/database --trajectories"
modal run ft/modal_eval.py::main "${M[@]}" "${E[@]}" --num-examples 20 --tag mistral-smoke \
    --post "$P /ft/runs/mistral-smoke/seed0.trajectories.jsonl"
modal run ft/modal_eval.py::main "${M[@]}" "${E[@]}" --tag mistral-base --post "$P /ft/runs/mistral-base/seed0.trajectories.jsonl"
modal run ft/modal_eval.py::sft --config ft/spider_sql/sft-ministral3-8b-spider-lora.yaml --tag mistral-spider --merge
# seeds 1 and 2: the same with --overrides "--seed=1" --tag mistral-spider-s1r and --overrides "--seed=2" --tag mistral-spider-s2
modal run ft/modal_eval.py::main --model /ft/runs/mistral-spider/merged "${E[@]}" --tag mistral-tuned \
    --post "$P /ft/runs/mistral-tuned/seed0.trajectories.jsonl --base /ft/runs/mistral-base/execution.jsonl"
```

- `S` must match `SYSTEM_PROMPT` in `ft/spider_sql/spider.py`: the SFT rows carry it, and Mistral must not get the
  default prompt's `/no_think`.
- The smoke run scores 20 questions: `no_query` in its `execution_summary.json` should be near 0, and `execution.jsonl` shows each reply.
- The tuned eval serves the merged model, the same artifact `finetune.checkpoint` publishes, so no vLLM LoRA support
  for the `mistral3` composite is needed.
- Fallback if LoRA gains too little: full SFT from `examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml` with
  the Spider dataset, run with `::sft --nproc 4` (4× H100, about $21).
- Spider is CC BY-SA 4.0. The prep prints the zip's sha256 for the dataset card.
