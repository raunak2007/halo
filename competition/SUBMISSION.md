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

A raw-text bake used to tokenize one document per `__call__`, then run a filter pass that copied every row back to Python just to drop empty documents. The map in `halo/data/pipeline/text_rows.py` is now batched: it drops empty documents itself, so the filter pass is gone, and it encodes through the fast backend's `encode_batch_fast` (`halo/model_loading/tokenizer_backend.py`), which skips the character offsets `__call__` computes and discards. The batch encoder is checked against `__call__` on the backend probes at startup and raises on any divergence. A packed bake also stops building the all-ones `attention_mask` that packing throws away. Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [aorfevre/halo, "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3): the idea of taking the rejected-row decision off the per-row Python path. Our change drops that filter pass for raw-text bakes rather than reusing their code.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Text mode with a fast HF tokenizer only. Chat, prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers, tokenizer classes that override an encode method, and the gigatoken backend. A truncated (unpacked) bake still builds `attention_mask`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
