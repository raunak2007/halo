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

## ft-inkling: Inkling-2-Mini on Spider text-to-SQL

LoRA SFT on Spider train (`ft/spider_sql/prep.py`: each row a fixed system turn, the database's `CREATE TABLE`
statements plus the question, and the gold query), scored by execution accuracy on Spider dev (1,034 questions on 20
databases no train row uses). `eval_env.py` runs `exam_qa` free-form and its reward is not the score:
`ft/spider_sql/score.py` runs each reply's SQL against the database as the `--post` step and writes
`execution_summary.json` beside the trajectories. Spider is CC BY-SA 4.0; the prep prints the zip's sha256. Training
loads the release dequantized to bf16 on one H200 and trains attention LoRA
(`ft/spider_sql/sft-inkling2-mini-spider-lora.yaml`). vLLM refuses bf16 expert weights for Inkling 2, so no merged model
serves: base and tuned both serve the release, the tuned run with the adapter. Halo's vLLM image for Inkling 2 predates
Mini, which upstream vLLM serves from v0.35.0, so these runs use that image. Halo's adapter export refuses Mini, since
no Halo run has served its adapters; `ft/engine_adapter.py` converts it through the same functions, checks each module's
hub name against the release, and the adapter smoke checks that vLLM loads and applies it.

```bash
export FT_VLLM_IMAGE=vllm/vllm-openai:v0.35.0
K=(--model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
D=/ft/data/spider_sql
S="You write one SQLite query that answers the question over the database below. Reply with the query only."
X="--reasoning-parser inkling --default-chat-template-kwargs '{\"reasoning_effort\": \"none\"}' --limit-mm-per-prompt.image 0"
E=(--gpu H100 --dataset $D/eval/spider_dev.jsonl --system-prompt "$S" --max-tokens 1024 --max-model-len 8192 --save-trajectories)
A="--lora-target-modules qkvr wo_ud"
P="python /ftcode/ft/spider_sql/score.py --eval $D/eval/spider_dev.jsonl --db-dir $D/spider/database --trajectories"
R=ft/spider_sql/sft-inkling2-mini-spider-lora.yaml
X2() { echo "python /ftcode/ft/engine_adapter.py --adapter /ft/runs/$1/final --out /ft/runs/$1/engine-adapter"; }
modal run ft/modal_eval.py::main --prep ft.spider_sql.prep --prep-out $D                             # CPU, fetches Spider
modal run ft/modal_eval.py::main --prep ft.spider_sql.effort_rows --prep-out $D                       # CPU, cents
modal run ft/modal_eval.py::main "${K[@]}" "${E[@]}" --serve-extra "$X" --num-examples 20 --tag inkling-smoke \
    --post "$P /ft/runs/inkling-smoke/seed0.trajectories.jsonl"
modal run ft/modal_eval.py::sft --config $R --tag inkling-sft-smoke --gpu H200 --memory 120 \
    --overrides "--max_steps=10 --eval_strategy=no --save_strategy=steps --save_steps=10" --post "$(X2 inkling-sft-smoke)"
modal run ft/modal_eval.py::main "${K[@]}" "${E[@]}" --serve-extra "$X $A" --adapter /ft/runs/inkling-sft-smoke/engine-adapter \
    --num-examples 20 --tag inkling-adapter-smoke --post "$P /ft/runs/inkling-adapter-smoke/seed0.trajectories.jsonl"
modal run ft/modal_eval.py::main "${K[@]}" "${E[@]}" --serve-extra "$X" --tag inkling-base \
    --post "$P /ft/runs/inkling-base/seed0.trajectories.jsonl"
for s in 0 1 2; do
  modal run ft/modal_eval.py::sft --config $R --tag inkling-spider-s$s --gpu H200 --memory 120 \
      --overrides "--seed=$s" --post "$(X2 inkling-spider-s$s)"
  modal run ft/modal_eval.py::main "${K[@]}" "${E[@]}" --serve-extra "$X $A" --adapter /ft/runs/inkling-spider-s$s/engine-adapter \
      --tag inkling-tuned-s$s --post "$P /ft/runs/inkling-tuned-s$s/seed0.trajectories.jsonl --base /ft/runs/inkling-base/execution.jsonl"
done
# Execution feedback: sample the seed-0 adapter on train, keep the queries that return the gold rows, retrain.
modal run ft/modal_eval.py::main "${K[@]}" --gpu H100 --dataset $D/train_prompts.jsonl --system-prompt "$S" --max-tokens 1024 \
    --max-model-len 8192 --serve-extra "$X $A" --adapter /ft/runs/inkling-spider-s0/engine-adapter \
    --num-samples 8 --temperature 1.0 --save-trajectories --tag inkling-sample-exec
python -m ft.spider_sql.exec_rft --trajectories /ft/runs/inkling-sample-exec/seed0.trajectories.jsonl \
    --prompts $D/train_prompts.jsonl --sft $D/sft_effort_none.jsonl --db-dir $D/spider/database \
    --eval $D/eval/spider_dev.jsonl --per-question 2 --hard-copies 1 \
    --out $D/sft_exec_inkling.jsonl --report $D/sft_exec_inkling_dedupe_report.json   # on a CPU container
for s in 0 1 2; do
  modal run ft/modal_eval.py::sft --config ft/spider_sql/sft-inkling2-mini-spider-exec-lora.yaml --tag inkling-exec2-s$s \
      --gpu H200 --memory 120 --overrides "--seed=$s" --post "$(X2 inkling-exec2-s$s)"
  modal run ft/modal_eval.py::main "${K[@]}" "${E[@]}" --serve-extra "$X $A" --adapter /ft/runs/inkling-exec2-s$s/engine-adapter \
      --tag pe4-inkling-exec2-s$s --post "$P /ft/runs/pe4-inkling-exec2-s$s/seed0.trajectories.jsonl --base /ft/runs/pe4-inkling-base/execution.jsonl"
done
```

- The submitted numbers come from one eval session: the base (`pe4-inkling-base`), the three execution-feedback
  adapters (`pe4-inkling-exec2-s*`) and the three gold-only adapters (`pe4-inkling-gold-s*`), all on the same image.
  Greedy vLLM output moves a little between sessions, so the recipes are compared only within one.
- `exec_rft.py` drops a kept query whose question plus SQL overlaps a dev item under prep's rule
  (`DEDUPE_FIELDS`) and writes the dropped rows to its `--report` file: 32 of 6,427, all JOIN boilerplate under
  different dev questions.

- Thinking effort: the release defaults to 0.9. The SFT rows carry `reasoning_effort: none`
  (`ft.spider_sql.effort_rows`), and the server's default chat-template kwargs give every eval request the same, base
  and tuned alike. Both render "Thinking effort level: 0" after the system turn: vLLM 0.35 renders Inkling 2 natively
  (no Jinja), and its renderer reads the same `reasoning_effort` key and spells 0 as the template does.
- Effort 0 does not turn thinking off (the model card says so): the model still opens a short
  `<|content_thinking|>` block before its `<|content_text|>` reply. Without `--reasoning-parser inkling`, vLLM strips
  the block markers and returns the thinking and the query run together as the content, which breaks SQL extraction.
  With it, the thinking goes to `reasoning_content`, the client keeps it apart, and `score.py` reads the reply alone,
  for base and tuned alike. The 1,024-token budget leaves room for the thinking; a reply cut before its text block
  counts as no query, and `execution_summary.json` reports how many.
- Training runs over the experts dequantized to bf16 and the eval over the release's NVFP4/MXFP8 experts: base and tuned
  are served alike, so the comparison holds, but the adapter sees slightly different expert outputs than it trained on.
- A first smoke run without `--reasoning-parser inkling` scored 6 of 20: every reply was the thinking and the query run
  together, and the extractor read broken SQL from it.
