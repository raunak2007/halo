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

A raw-text bake used to tokenize one document per `__call__`, then run a filter pass that copied every row back to Python just to drop empty documents. The map in `halo/data/pipeline/text_rows.py` is now batched: it drops empty documents itself, so the filter pass is gone, and it encodes through the fast backend's `encode_batch_fast` (`halo/model_loading/tokenizer_backend.py`), which skips the character offsets `__call__` computes and discards. The batch encoder is checked against `__call__` on the backend probes at startup and raises on any divergence. A packed bake also stops building the all-ones `attention_mask` that packing throws away. Chat bakes get the same batched encode (outside the measured row; about 1.18x on UltraChat with unchanged digests). Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Measured with the reference kit (`compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f --repeats 3`, the kit at Halo's competition tip of Dec 2, whose clock takes in the tokenizer and sample loads) on Modal, in the public Halo image hopper-1.3.0, CPU only: 16 map workers pinned to CPUs 0-15, the row's FineWeb-Edu sample with the Qwen3-4B-Instruct-2507 tokenizer, one discarded warm-up launch per side, 3 interleaved launches per side. No seed: the bake is deterministic.

- Whole sample: 2,616,747.2 → 3,674,655.5 text-tokens/s (median of 3 per side), 1.404x (+40.4%). Checks passed on every launch: inputs, batch_digests (the token IDs match the base bit for bit), cold_launches, whole_launch. The head's median saves 11.4 s in the clock.

`result.json` and each launch's log and recording are in `competition/results/qwen3-4b-tokenization-cpu16/`. Two earlier runs of the same fast path under the Dec 1 kit, whose clock covered the tokenize stage alone, are beside them: 1.652x (`earlier-284097bb/`) and 1.449x (`earlier-b196c17b/`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

No GPU: a CPU-only row (the manifest says 1 GPU, as the README asks for a tokenization row). Measured on a Modal CPU container with 20 vCPU requested and 16 pinned; Modal does not expose the CPU model. The command takes about 3 minutes from an empty scratch root and HF cache (128 s measured with the Dec 1 kit), the model download and data build included.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [aorfevre/halo, "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3): the idea of taking the rejected-row decision off the per-row Python path. Our change drops that filter pass for raw-text bakes rather than reusing their code.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Raw-text and chat bakes with a fast HF tokenizer only. Prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers, tokenizer classes that override an encode method, the gigatoken backend, and chat tokenizers with model inputs beyond `input_ids` and `attention_mask`. The SFT startup map keeps the per-row processor. A truncated (unpacked) bake still builds `attention_mask`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
