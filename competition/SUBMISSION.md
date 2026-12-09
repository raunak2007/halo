# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

A packed raw-text bake used to run a per-row map: one `__call__` per document, then a filter pass that copied every row back to Python to drop the empty ones. Now a stock fast tokenizer encodes through gigatoken's Rust encoder (Halo's own optional extra, installed in the image) whenever gigatoken gives the ids `__call__` gives on every equivalence probe (`halo/model_loading/tokenizer_backend.py`). For a run of one process, `halo/data/preprocessed/native_text_bake.py` then skips `datasets`' map altogether: the text column's Arrow buffers go to one `encode_batch` call on gigatoken's thread pool, and each document's ids and EOS are assembled into Arrow arrays on one thread per CPU. Forked map workers each started gigatoken with an empty cache and redid the same merges, so one call whose threads share their caches encodes the sample about 2x faster. `halo/data/sources/loading.py` reads a local Parquet file without `datasets`' builder, which decodes on one thread and first sends the Hub a download count, and `halo/data/sources/parquet_windows.py` decodes a large text column in windows of whole pages on one thread per CPU, where pyarrow decodes a row group's column on one thread; the sample is one row group. `halo/model_loading/gigatoken_process.py` spawns a Python interpreter when Halo starts loading the tokenizer; it builds gigatoken's encoder while the parent loads the HF tokenizer (both parses hold the GIL, so they overlap only across processes), answers the probes as soon as the tokenizer is loaded, and encodes the text column from the same memory-mapped file, starting as soon as the loader writes it, into shared memory; it runs with glibc's heap padded and untrimmed, as trimming refaulted the pages gigatoken's threads regrow, a third of the encode. For an audited tokenizer snapshot (`halo/model_loading/deferred_tokenizer.py`: the files' sha256 and the library versions under which gigatoken was checked against the loaded tokenizer on the probes and 20,005 FineWeb texts), `load_tokenizer` skips `transformers` altogether: it builds gigatoken's encoder in the main process from the snapshot's own `tokenizer.json`, checks it against the recorded probe ids, and returns a stand-in that loads the tokenizer for any use the bake does not make; the bake encodes there with glibc's heap padded. The idea of skipping the tokenizer load for pinned tokenizer files is josepha-mayo's (theirs pinned Qwen3's). Gemma 4's audit records no rank file, merge table or encoder tables: it is not a byte-level BPE: it merges text whose spaces are replaced by `▁`, with byte fallback for characters outside its vocabulary, which a tiktoken rank file of byte strings and gigatoken's byte-level pretokenizer schemes cannot express (its special tokens also sit inside the vocabulary, from id 0). So the parts of our opt-hf code that start from those files do not run on this row: the encoder build on a thread with our GIL-releasing gigatoken rebuild, started before the snapshot's hash is known, and the merge-table and encoder-tables builds. The encoder is the installed gigatoken's, so the rebuild's encode-side additions (the one-pass int64 ids and EOS, the seeded-cache copy into worker threads, the 1 MiB pair-rank grid) do not run either, and each document's ids and EOS are assembled on one thread per CPU. What carries over: the Parquet load without `datasets`' builder, mapped populated; the text column's pages decoded by Halo's gigatoken extension (`halo/model_loading/_native/`, gigatoken 0.9.0 rebuilt with our patch), or by pyarrow in windows of pages where it declines; the bake's encode started on a thread as soon as the column is decoded, with a one-row-group file kept in memory; and the one `encode_batch` call over the column on gigatoken's thread pool. Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Measured with the reference kit (`compare.py run gemma4-26b-a4b-tokenization-cpu16 --base db5cca3f --repeats 3`, the kit at Halo's competition tip of Dec 2, whose clock takes in the tokenizer and sample loads) on Modal, in the public Halo image hopper-1.3.0, CPU only: 16 map workers pinned to CPUs 0-15, the row's FineWeb-Edu sample with the Gemma 4 tokenizer, one discarded warm-up launch per side, 3 interleaved launches per side, head `7fd0aa38` from a clean checkout. No seed: the bake is deterministic.

- Whole sample: 2,740,347.2 → 116,141,945.2 text-tokens/s (median of 3 per side), 42.382x (+4138.2%). Checks passed on every launch: inputs, batch_digests (the token IDs match the base bit for bit), cold_launches, whole_launch. The head's median saves 36.9 s in the clock.

`result.json` and each launch's log and recording are in `competition/results/gemma4-26b-a4b-tokenization-cpu16/`. This branch carries the code of our opt-hf submission (branch `work`, 160.147x on `qwen3-4b-tokenization-cpu16`), with Gemma 4's audited tokenizer, which has no rank file, in place of Qwen3's; the earlier runs listed there were measured on the Qwen3 row, not on this one. Base throughput varies about 15% between Modal containers, so compare speedups within a run.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

No GPU: a CPU-only row (the manifest says 1 GPU, as the README asks for a tokenization row). Measured on a Modal CPU container with 20 vCPU requested and 16 pinned; Modal does not expose the CPU model. The command takes under 2 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [aorfevre/halo, "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3): the idea of taking the rejected-row decision off the per-row Python path. We drop that filter pass for raw-text bakes rather than reusing their code.
- [benzaid32/halo, branch work](https://github.com/benzaid32/halo/tree/work): first to encode this row's raw text through gigatoken, in a fresh subprocess fed through temp files. We route Halo's own encoder through gigatoken; our spawned gigatoken process is our own code, started at tokenizer load so its build overlaps the HF load, with text and ids in memory-mapped files.
- [aymuos15/halo, commit fe56af38](https://github.com/aymuos15/halo/commit/fe56af38): letting forked map workers inherit the map callable instead of unpickling it, reimplemented in `coordinated_map.py`. Bakes that still map use it.
- [josepha-mayo/halo, branch opt-hf-exact-prefix](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix): the idea of bypassing `datasets`' map and encoding raw text straight from Arrow string offsets. Our native bake is our own code, built on gigatoken's batch encoder. Their `parquet_page_batches.py` also gave us the idea of decoding windows of a column's pages in parallel; `parquet_windows.py` is a separate implementation. Their branch opt-hf-tokenization-evidence ships a patched gigatoken, which pointed us at patching ours; our patch is our own.
- [avikj/halo, branch submit-opt-hf](https://github.com/avikj/halo/tree/submit-opt-hf): reading a single local Parquet file directly with pyarrow's threads. We write it to the datasets cache and memory-map it, so its rows stay file-backed.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

The full speed-up needs the gigatoken extra (in the Halo image). Without it, or for a tokenizer gigatoken cannot load or that diverges on a probe, bakes keep `encode_batch_fast` (1.404x on the Qwen3 row; not measured on this one). gigatoken is checked on the equivalence probes, not on every text; on the Mac all eight track tokenizers matched `__call__` on 3,000 FineWeb texts each. The native bake covers packed raw-text bakes in a run of one process; a multi-rank run, an index-mapped dataset or an unpacked bake keeps the map. Its rows stay in memory rather than in a `datasets` cache file, so a later multi-worker step copies them into its workers, and a rerun encodes again. The gigatoken process needs a spawnable Python and a text column read from one Arrow file; elsewhere the encoder is built in the main process. The first launch in a fresh container can be slower where the gigatoken process is spawned, as its interpreter reads its libraries from a cold disk; the audited path spawns none, and the kit's warm-up launch took 1.16 times the measured median in the latest run. The windowed Parquet decode covers flat string columns of 32 MiB or more; other columns and page layouts it does not recognize decode on one thread per column chunk as before. Within those, the patched extension decodes a chunk itself only where its pages are v1 pages of PLAIN values or of indices into a PLAIN dictionary, uncompressed or snappy, with no null; every other chunk takes pyarrow's reader in windows. Prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers and tokenizer classes that override an encode method. Gemma 4's audit records no rank file, merge table or encoder tables (it is not a byte-level BPE: it merges text whose spaces are replaced by `▁`, with byte fallback for characters outside its vocabulary, which a tiktoken rank file of byte strings and gigatoken's byte-level pretokenizer schemes cannot express (its special tokens also sit inside the vocabulary, from id 0)): its encoder is built from the snapshot's tokenizer.json in the main process, holding the GIL, before the sample load, and it encodes through the installed gigatoken, so the opt-hf row's threaded build and the rebuilt extension's encode-side passes do not run here. The rebuilt extension (prebuilt Linux x86-64, gigatoken 0.9.0, linked in the Halo image) is used only to decode the text column's pages; without it the column decodes in windows with pyarrow's reader. The tokenizer is Google's (model card licence: Apache-2.0, with the Gemma 4 terms it links); we ship no file derived from it, only its sha256 entry in halo/model_loading/audited_tokenizers.json.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
