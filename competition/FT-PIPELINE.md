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

## ft-meta: Muse Glimmer 30B on Spider text-to-SQL

LoRA SFT on Spider train (`ft/spider_sql/prep.py`: each row a fixed system turn, the database's `CREATE TABLE`
statements plus the question, and the gold query), scored by execution accuracy on Spider dev (1,034 questions on 20
databases no train row uses). `eval_env.py` runs `exam_qa` free-form and its reward is not the score:
`ft/spider_sql/score.py` runs each reply's SQL against the database as the `--post` step and writes
`execution_summary.json` beside the trajectories. Muse Glimmer's rows carry a system turn that states
`Reasoning strength: low.` (`ft/spider_sql/muse_rows.py`; the template would otherwise add `high`). LoRA on one B200,
1 epoch; vLLM serves the base plus the adapter on one H200, with the pinned template and Muse's parsers. Spider is
CC BY-SA 4.0; the prep prints the zip's sha256.

```bash
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out /ft/data/spider_sql             # CPU, fetches Spider
modal volume put halo-ft jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja templates/muse-glimmer-reasoning-effort.jinja
modal run ft/modal_eval.py::main --prep ft.spider_sql.muse_rows --prep-out /ft/data/spider_sql        # CPU: sft_muse.jsonl
M=(--model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7)
D=/ft/data/spider_sql
S=$'You write one SQLite query that answers the question over the database below. Reply with the query only.\n\nReasoning strength: low.'
X="--chat-template /ft/templates/muse-glimmer-reasoning-effort.jinja --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer"
E=(--gpu H200 --serve-extra "$X" --dataset $D/eval/spider_dev.jsonl --system-prompt "$S" --max-tokens 1024 --max-model-len 8192 --save-trajectories)
P="python /ftcode/ft/spider_sql/score.py --eval $D/eval/spider_dev.jsonl --db-dir $D/spider/database --trajectories"
C=ft/spider_sql/sft-muse-glimmer-30b-spider-lora.yaml
modal run ft/modal_eval.py::main "${M[@]}" "${E[@]}" --num-examples 20 --tag muse-smoke --post "$P /ft/runs/muse-smoke/seed0.trajectories.jsonl"
modal run ft/modal_eval.py::main "${M[@]}" "${E[@]}" --tag muse-base-p --post "$P /ft/runs/muse-base-p/seed0.trajectories.jsonl"
for s in 0 1 2; do
  FT_TRAINER_IMAGE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0 modal run ft/modal_eval.py::sft --config $C \
    --tag muse-spider-s$s --gpu B200 --memory 131072 --overrides "--seed=$s"
  modal run ft/modal_eval.py::main "${M[@]}" --adapter /ft/runs/muse-spider-s$s/final "${E[@]}" --tag muse-tuned-s$s \
    --post "$P /ft/runs/muse-tuned-s$s/seed0.trajectories.jsonl --base /ft/runs/muse-base-p/execution.jsonl"
done
```

- Seeds 1 and 2 trained under the SFT tags `muse-spider-s1b` and `muse-spider-s2b`, so their adapters are at
  `/ft/runs/muse-spider-s{1,2}b/final`; their evals kept the tags `muse-tuned-s1` and `muse-tuned-s2`. Two seed-1
  launches had died to a dropped client connection (one before training, one at step 168), so these ran in a deployed
  app: `modal deploy --name halo-ft-meta ft/modal_eval.py`, then `run_sft` spawned from it, which a client that
  disconnects cannot cancel. The loop above is the recipe; only the tag names and the launch differ.
- `S` must equal `MUSE_SYSTEM_PROMPT` in `ft/spider_sql/muse_rows.py`, which the rows carry.
- The tuned eval serves the base with the adapter (`--adapter` adds `--enable-lora --max-lora-rank 64`). The
  public checkpoint is the adapter, and the judges' server line is the base plus `--lora-modules ftmodel=<adapter>`.
- Muse Glimmer is Apache-2.0 with Meta's Usage Policy (USAGE_POLICY.md), which binds any use of the model.
