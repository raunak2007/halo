# Faster raw-text tokenization in Halo

Team lead: @raunak2007
Track: opt-hf, tokenization category, reference row `qwen3-4b-tokenization-cpu16`
Code: https://github.com/raunak2007/halo/tree/work

## Result

On the reference row, our change speeds up Halo's tokenize stage by **1.40x** under the current reference kit, with token IDs identical to the base commit, bit for bit.

| run | base, text-tokens/s (3 launches) | this change, text-tokens/s (3 launches) | speedup (medians) |
|---|---|---|---|
| submitted: `cef84fc6` vs base `db5cca3f`, Dec 2 kit | 2.28 M, 2.64 M, 2.62 M | 3.68 M, 3.68 M, 3.64 M | **1.404x** |
| earlier: `284097bb` vs `2ffbfc15`, Dec 1 kit | 2.73 M, 2.95 M, 2.97 M | 4.49 M, 4.87 M, 5.04 M | 1.652x |
| earlier: `b196c17b` vs `2ffbfc15`, Dec 1 kit | 4.45 M, 4.42 M, 4.41 M | 6.59 M, 6.40 M, 6.24 M | 1.449x |

All three runs measure the same fast path. The Dec 2 kit also counts loading the tokenizer and the sample in the clock, which our change leaves alone, so its ratio is lower; the head still saves 11.4 s per launch. That run also passed the kit's newer checks (cold launches, whole launch, CPU time within the pinned CPUs). The two Dec 1 runs differ by host: Modal containers vary, and the 1.652x run had a 21.9% noise margin against 3.7% for the submitted one. The manifest reports the submitted run.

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
- Chat bakes (not part of the measured row): the chat-mode map is batched the same way. It renders every conversation in a batch, encodes the renders together through the same probe-checked batch encoder (with the `add_special_tokens` and leading-BOS handling `tokenize_rendered` derives from the tokenizer), then closes the final assistant turn and rejects over-length rows as before. On 20k UltraChat rows the `input_ids`, `attention_mask` and `labels` digests match the base commit with Qwen3's tokenizer and with Llama-3.2's BOS-prepending one; the bake took 12.1s against 14.3s on 16 workers (about 1.18x, medians of 3, one Modal container; not an official kit row).

Safety: at startup, the encoder runs the backend's probe texts through both paths and raises if any token differs. It never falls back silently. Anything it can't vouch for keeps `__call__` and logs why: slow tokenizers, subclasses that override an encode method, and the gigatoken backend. `tests/cpu/model_loading/test_batch_encoder.py` covers the equivalence, the fallbacks and the divergence error. Before the official run, we checked the change on all six of the track's tokenizers and got the same digest as the base.

## How we measured

We used Halo's reference kit, unmodified:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

The kit ran inside the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, CPU only, with 16 map workers pinned to CPUs 0–15. Each side got one discarded warm-up launch, then 3 interleaved launches. Every launch was a cold run over the whole pinned sample. The clock covers only the tokenize stage (`tokenize_dataset`), not the data load. `result.json` and each launch's log are in `competition/results/qwen3-4b-tokenization-cpu16/`, and the earlier runs' are in `earlier-284097bb/` and `earlier-b196c17b/`.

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

- Raw-text and chat bakes with a fast HF tokenizer only. Prompt-completion and preference bakes still call `__call__` once per row, and so do slow tokenizers, overriding subclasses, the gigatoken backend, and chat tokenizers with model inputs beyond `input_ids` and `attention_mask`. The SFT startup map keeps the per-row processor.
- An unpacked (truncated) bake still builds `attention_mask`.
- Modal doesn't expose the CPU model, so the hardware is described as the container we requested.
