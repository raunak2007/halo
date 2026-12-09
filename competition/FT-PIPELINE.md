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
  - `--merge` folds a LoRA adapter into its base at `/ft/runs/<run>/merged`, for a family whose adapters vLLM won't serve. `::merge --config … --tag <run>` does the same on a CPU container (16 cores, 192 GiB), so a multi-GPU box doesn't idle through the merge; `::sft --memory <MiB>` raises the training container's host RAM.
  - A `--post` step's output is kept in `summary.json` as `post_output`.
- **Cards.** The model and dataset repos carry the cards. The first line names the competition and the track.

## ft-nemotron: Nemotron 3.5 Lightning on Spider text-to-SQL, thinking off

LoRA SFT on Spider train (`ft/spider_sql/prep.py`: each row a fixed system turn, the database's `CREATE TABLE`
statements plus the question, and the gold query), scored by execution accuracy on Spider dev (1,034 questions on 20
databases no train row uses). `eval_env.py` runs `exam_qa` free-form and its reward is not the score:
`ft/spider_sql/score.py` runs each reply's SQL against the database as the `--post` step and writes
`execution_summary.json` beside the trajectories. LoRA on attention and Mamba at ep8 on one 8× H100 node; the adapter
is merged on CPU (`::merge`) and the merged model is served, thinking off, on one H200. Spider is CC BY-SA 4.0; the
prep prints the zip's sha256.

```bash
M=(--model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9)
D=/ft/data/spider_sql
S="You write one SQLite query that answers the question over the database below. Reply with the query only."
X="--mamba-ssm-cache-dtype float32 --default-chat-template-kwargs '{\"enable_thinking\": false}'"
E=(--gpu H200 --serve-extra "$X" --dataset $D/eval/spider_dev.jsonl --system-prompt "$S" --max-tokens 512 --max-model-len 8192 --save-trajectories)
P="python /ftcode/ft/spider_sql/score.py --eval $D/eval/spider_dev.jsonl --db-dir $D/spider/database --trajectories"
C=ft/spider_sql/sft-nemotron3.5-lightning-spider-lora.yaml
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out $D                                     # CPU, fetches Spider
modal run ft/modal_eval.py::main "${M[@]}" "${E[@]}" --num-examples 20 --tag nemo-smoke --post "$P /ft/runs/nemo-smoke/seed0.trajectories.jsonl"
modal run ft/modal_eval.py::main "${M[@]}" "${E[@]}" --tag nemo-base --post "$P /ft/runs/nemo-base/seed0.trajectories.jsonl"
for s in 0 1 2; do
  modal run ft/modal_eval.py::sft --config $C --tag nemo-spider-s$s --gpu H100 --nproc 8 --memory 262144 --overrides "--seed=$s"
  modal run ft/modal_eval.py::merge --config $C --tag nemo-spider-s$s
  modal run ft/modal_eval.py::main --model /ft/runs/nemo-spider-s$s/merged "${E[@]}" --tag nemo-tuned-s$s \
    --post "$P /ft/runs/nemo-tuned-s$s/seed0.trajectories.jsonl --base /ft/runs/nemo-base/execution.jsonl"
done
```

- Thinking off: the server's `enable_thinking: false` makes the generation prompt end in `<think></think>`, the same
  text every training row renders before its query. If this vLLM refuses `--default-chat-template-kwargs`, serve
  a copy of the hub `chat_template.jinja` with line 12's default flipped to False (`--chat-template /ft/templates/…`,
  put on the volume with `modal volume put`).
- No reasoning parser: with thinking off nothing is reasoning, and a parser that waits for `</think>` could swallow
  the whole reply. `score.py` drops a leading think block anyway.
- The base model's weights reach the `halo-hf` volume during the smoke run, so the 8-GPU box reads them cached.
