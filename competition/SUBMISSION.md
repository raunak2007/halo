# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: work

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

A raw-text bake used to tokenize one document per `__call__`, then run a filter pass that copied every row back to Python just to drop empty documents. Three changes remove nearly all of that work. In `halo/model_loading/tokenizer_backend.py`, a stock fast tokenizer now encodes through gigatoken's Rust encoder (Halo's own optional extra, installed in the image), one call per text, when it gives the ids `__call__` gives on every equivalence probe; otherwise, or with `HALO_NATIVE_TEXT_ENCODE=0`, it keeps `encode_batch_fast`. On one CPU gigatoken encodes Qwen3's text 30-40x faster. In `halo/data/pipeline/text_rows.py`, the batched map drops empty documents itself (no filter pass) and, for a packed bake, hands the writer one Arrow `list<int64>` column built from gigatoken's arrays, with no Python int per token. In `halo/data/pipeline/coordinated_map.py`, a multi-worker map callable pickles only its cache key under fork, and each worker takes it from its copy of the parent's memory, so no tokenizer is pickled or rebuilt per worker. Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Measured with the reference kit (`compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f --repeats 3`, the kit at Halo's competition tip of Dec 2, whose clock takes in the tokenizer and sample loads) on Modal, in the public Halo image hopper-1.3.0, CPU only: 16 map workers pinned to CPUs 0-15, the row's FineWeb-Edu sample with the Qwen3-4B-Instruct-2507 tokenizer, one discarded warm-up launch per side, 3 interleaved launches per side. No seed: the bake is deterministic.

- Whole sample: 2,991,505.4 → 25,932,424.8 text-tokens/s (median of 3 per side), 8.669x (+766.9%). Checks passed on every launch: inputs, batch_digests (the token IDs match the base bit for bit), cold_launches, whole_launch. The head's median saves 30.8 s in the clock.

`result.json` and each launch's log and recording are in `competition/results/qwen3-4b-tokenization-cpu16/`. The same commit measured from a mounted checkout, which the kit recorded as modified because the mount dropped file modes, gave 8.466x (`earlier-46c4e40b-mounted/`). Earlier runs of the `encode_batch_fast` version are beside them: 1.404x under this kit (`earlier-01b4206e/`), and 1.652x and 1.449x under the Dec 1 kit, whose clock covered the tokenize stage alone (`earlier-284097bb/`, `earlier-b196c17b/`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

No GPU: a CPU-only row (the manifest says 1 GPU, as the README asks for a tokenization row). Measured on a Modal CPU container with 20 vCPU requested and 16 pinned; Modal does not expose the CPU model. The command takes about 2 minutes from an empty scratch root and HF cache (90 s measured), the model download and data build included.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [aorfevre/halo, "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3): the idea of taking the rejected-row decision off the per-row Python path. Our change drops that filter pass for raw-text bakes rather than reusing their code.
- [benzaid32/halo, branch work](https://github.com/benzaid32/halo/tree/work): first to encode this row's raw text through gigatoken. We route Halo's own batch encoder through gigatoken inside the map rather than reusing their subprocess path.
- [aymuos15/halo, commit fe56af38](https://github.com/aymuos15/halo/commit/fe56af38): letting forked map workers inherit the map callable instead of unpickling it, reimplemented in `coordinated_map.py`.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

The full speed-up needs the gigatoken extra (in the Halo image). Without it, or for a tokenizer gigatoken cannot load or that diverges on a probe, bakes keep `encode_batch_fast` (1.404x on this row). gigatoken is checked on the equivalence probes, not on every text; on the Mac all eight track tokenizers matched `__call__` on 3,000 FineWeb texts each. Prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers and tokenizer classes that override an encode method. Chat bakes take the gigatoken path too but were not re-measured. Fork inheritance applies where the map pool forks; spawn and forkserver keep the pickled payload. The sample and tokenizer loads are unchanged.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
