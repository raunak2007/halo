# Faster raw-text tokenization in Halo

Team lead: @raunak2007
Track: opt-hf, tokenization category, reference row `qwen3-4b-tokenization-cpu16`
Code: https://github.com/raunak2007/halo/tree/work

## Result

On the reference row, our change speeds up Halo's tokenize stage by **8.67x** under the current reference kit, with token IDs identical to the base commit, bit for bit.

| run | base, text-tokens/s (median of 3) | this change, text-tokens/s (median of 3) | speedup |
|---|---|---|---|
| submitted: `46c4e40b` vs base `db5cca3f`, Dec 2 kit, clean checkout | 2.99 M | 25.93 M | **8.669x** |
| same commit, mounted checkout (kit saw lost file modes as a change) | 3.02 M | 25.60 M | 8.466x |
| first version, `encode_batch_fast` only (`cef84fc6`), Dec 2 kit | 2.62 M | 3.67 M | 1.404x |

The kit's clock covers loading the tokenizer and the sample as well as the tokenize stage. Our change leaves those loads alone, and they are now most of what is left: the head's median launch saves about 30 s in the clock. Every run passed the kit's checks on every launch: inputs, batch digests, cold launches and whole launch.

## What was slow

A raw-text bake (`mode: text`) ran a per-row map. Each document went through the tokenizer's `__call__` alone, and a second pass copied every row back into Python to drop the empty ones. Once the map was batched (our first version, 1.40x), three costs were left:

1. **The encoder.** Hugging Face's `encode_batch_fast` encodes Qwen3's text at about 0.8M tokens per second on one CPU. gigatoken, a Rust BPE encoder that Halo already ships as an optional backend and that the Halo image installs, does 22–34M on the same CPU and gives the same ids.
2. **Python ints.** Each token became a Python int in a list, and `datasets` then turned the lists back into Arrow. For one worker's share of the sample that took longer than encoding it.
3. **Worker startup.** `datasets` pickled the map callable, and with it the 10 MB tokenizer, for every worker, and each worker unpickled it and built its encoder again before its first batch.

## What we changed

- `halo/model_loading/tokenizer_backend.py`: for a stock fast tokenizer, `build_batch_encoder` builds a gigatoken encoder and runs Halo's equivalence probes through it. If every probe gives the ids `__call__` gives, the bake encodes through gigatoken, one call per text. If gigatoken is missing, cannot load the tokenizer or differs on any probe, the bake keeps `encode_batch_fast`, and `HALO_NATIVE_TEXT_ENCODE=0` turns the gigatoken path off. A tokenizer whose `split_special_tokens` changes after the probes encodes as `__call__` would.
- `halo/data/pipeline/text_rows.py`: the batched raw-text map drops empty documents itself, so the filter pass is gone. For a packed bake it hands the writer one Arrow `list<int64>` column built from gigatoken's arrays, with each document's EOS in place.
- `halo/data/pipeline/coordinated_map.py`: when the map's pool forks, the map callable pickles only its cache key. `datasets` forks the pool after the callable exists, so each worker takes it, encoder included, from its copy of the parent's memory. Spawn and forkserver keep the pickled payload.

On the Mac, the full sample (100,000 rows, 104M tokens) keeps the base commit's digest, and all eight track tokenizers (Qwen3-4B-Instruct-2507, gpt-oss-20b, Gemma 4, Mistral Small 4, Nemotron 3.5 Lightning, Inkling 2 Small, Muse Glimmer, Muse Spark) take the gigatoken path with no mismatched row on 3,000 FineWeb texts each. Tests in `tests/cpu/model_loading/test_batch_encoder.py` and `tests/cpu/data/test_map_callable_pickling.py` cover the equivalence, the fallbacks, the pickling and the Arrow rows.

## How we measured

We used Halo's reference kit, unmodified:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

The kit ran inside the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, CPU only, with 16 map workers pinned to CPUs 0–15. Each side got one discarded warm-up launch, then 3 interleaved launches, each a cold run over the whole pinned sample. `result.json` and every launch's log are in `competition/results/qwen3-4b-tokenization-cpu16/`, with the earlier runs in `earlier-*/`.

To reproduce one launch (90 s from empty caches, download included):

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

## Models, data and software

- Tokenizer: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Data: `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, the first 100,000 rows of `sample/10BT/000_00000.parquet`
- In the image: gigatoken 0.9.0, transformers 5.24.1, tokenizers 0.23.1, datasets 5.0.1, pyarrow 24.0.0, Python 3.12.3

## Platforms used

- **Modal**: all official measurement, on CPU containers (20 vCPU requested, 16 pinned workers) running the reference kit in the public Halo image, plus a short job that timed the reproduce command from empty caches. Starter-plan monthly credit only.
- A MacBook Air for development, profiling and the equivalence checks (not used for any reported number).

## Credit

- [benzaid32/halo, branch `work`](https://github.com/benzaid32/halo/tree/work) was first to encode this row's raw text through gigatoken. We route Halo's own batch encoder through gigatoken inside the map instead of reusing their subprocess path.
- [aymuos15/halo, commit `fe56af38`](https://github.com/aymuos15/halo/commit/fe56af38) had forked map workers inherit the map callable instead of unpickling it. We reimplemented it in `coordinated_map.py`.
- [aorfevre's commit "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3) gave us the idea of taking the rejected-row decision off the per-row Python path. For raw-text bakes we remove that pass entirely.

## Limits

- The full speed-up needs the gigatoken extra, which the Halo image installs. Without it, or for a tokenizer gigatoken cannot load or that differs on a probe, bakes keep `encode_batch_fast` (1.40x on this row).
- gigatoken is checked on Halo's probe texts, not on every text a bake encodes.
- Prompt-completion and preference bakes still call `__call__` once per row, as do slow tokenizers and tokenizer classes that override an encode method. Chat bakes take the gigatoken path too, but we did not re-measure them.
- The sample and tokenizer loads are unchanged and are now most of the row's clock.
- Modal doesn't expose the CPU model, so the hardware is described as the container we requested.
