# Faster raw-text tokenization in Halo

Team lead: @raunak2007
Track: opt-hf, tokenization category, reference row `qwen3-4b-tokenization-cpu16`
Code: https://github.com/raunak2007/halo/tree/work

## Result

On the reference row, our change speeds up Halo's tokenize stage by **1.45x to 1.65x** across two Modal hosts. The token IDs are identical to the base commit, bit for bit.

| run | base `2ffbfc15`, text-tokens/s (3 launches) | this change, text-tokens/s (3 launches) | speedup (medians) |
|---|---|---|---|
| final commit `284097bb` | 2.73 M, 2.95 M, 2.97 M | 4.49 M, 4.87 M, 5.04 M | 1.652x |
| earlier commit `b196c17b` | 4.45 M, 4.42 M, 4.41 M | 6.59 M, 6.40 M, 6.24 M | 1.449x |

Both commits run the same fast path. The final commit only changed the fallback for tokenizers that can't take it. The hosts differed a lot: the final run's container was slower and noisier (the kit's noise margin was 21.9% against 6.7%), so read the spread as host variance, not as a better change. The manifest reports the final commit's run, as the rules ask. The kit's `inputs` and `batch_digests` checks passed on every launch of both runs.

## What was slow

A raw-text bake (`mode: text`) ran a per-row map. Each document went through the tokenizer's `__call__` alone, and then a second pass over the dataset copied every row back into Python just to drop the empty ones.

Two costs hid in that loop:

1. `__call__` on a fast tokenizer asks the Rust backend for character offsets on every document. The bake throws them away; it only keeps `input_ids`.
2. The filter pass is a full extra trip from Arrow into Python and back, done only to remove rows that the map could have dropped itself.

A packed bake also built an all-ones `attention_mask` per row, which packing discards.

## What we changed

- `halo/data/pipeline/text_rows.py`: the raw-text map is batched. It drops empty documents inside the map, so the separate filter pass is gone for this mode.
- `halo/model_loading/tokenizer_backend.py`: a new `build_batch_encoder`. For a stock fast tokenizer, it sets the same backend state `__call__` sets (truncation and padding off, `encode_special_tokens`) and then calls the backend's `encode_batch_fast`, which is the same Rust encode without the offsets.
- `halo/data/preprocessed/tokenization.py`: wires the batched map in, and stops emitting `attention_mask` for packed bakes.

Safety: at startup, the encoder runs the backend's probe texts through both paths and raises if any token differs. It never falls back silently. Anything it can't vouch for keeps `__call__` and logs why: slow tokenizers, subclasses that override an encode method, and the gigatoken backend. `tests/cpu/model_loading/test_batch_encoder.py` covers the equivalence, the fallbacks and the divergence error. Before the official run, we checked the change on all six of the track's tokenizers and got the same digest as the base.

## How we measured

We used Halo's reference kit, unmodified:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 2ffbfc15639dc288163214618e17a2e76d63c1fa --repeats 3
```

The kit ran inside the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, CPU only, with 16 map workers pinned to CPUs 0–15. Each side got one discarded warm-up launch, then 3 interleaved launches. Every launch was a cold run over the whole pinned sample. The clock covers only the tokenize stage (`tokenize_dataset`), not the data load. `result.json` and each launch's log are in `competition/results/qwen3-4b-tokenization-cpu16/`, and the earlier run's are in its `earlier-b196c17b/` folder.

To reproduce one launch (about 3 minutes from empty caches, download included):

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

## Models, data and software

- Tokenizer: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Data: `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, the first 100,000 rows of `sample/10BT/000_00000.parquet`
- In the image: transformers 5.24.1, tokenizers 0.23.1, datasets 5.0.1, pyarrow 24.0.0, Python 3.12.3

## Platforms used

- **Modal**: all official measurement. One CPU container (20 vCPU requested, 16 pinned workers) ran the reference kit in the public Halo image; a second, short job timed the reproduce command from empty caches. A few short CPU jobs in total, on the starter plan's monthly credit. Scripts: a Modal function that mounts the checkout and runs the kit on the container's local disk.
- A MacBook Air for development and the early equivalence checks (not used for any reported number).

## Credit

aorfevre's commit ["data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3) gave us the idea of taking the rejected-row decision off the per-row Python path. We don't reuse their code: for raw-text bakes we remove that pass entirely.

## Limits

- Text mode with a fast HF tokenizer only. Chat, prompt-completion and preference bakes still call `__call__` once per row, and so do slow tokenizers, overriding subclasses and the gigatoken backend.
- An unpacked (truncated) bake still builds `attention_mask`.
- Modal doesn't expose the CPU model, so the hardware is described as the container we requested.
