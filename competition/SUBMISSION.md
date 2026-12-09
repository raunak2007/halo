# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @raunak2007
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

A packed raw-text bake used to run a per-row map: one `__call__` per document, then a filter pass that copied every row back to Python to drop the empty ones. Now a stock fast tokenizer encodes through gigatoken's Rust encoder (Halo's own optional extra, installed in the image) whenever gigatoken gives the ids `__call__` gives on every equivalence probe (`halo/model_loading/tokenizer_backend.py`). For a run of one process, `halo/data/preprocessed/native_text_bake.py` then skips `datasets`' map altogether: the text column's Arrow buffers go to one `encode_batch` call on gigatoken's thread pool, and each document's ids and EOS are assembled into Arrow arrays on one thread per CPU. Forked map workers each started gigatoken with an empty cache and redid the same merges, so one call whose threads share their caches encodes the sample about 2x faster. `halo/data/sources/loading.py` reads a local Parquet file without `datasets`' builder, which decodes on one thread and first sends the Hub a download count, and `halo/data/sources/parquet_windows.py` decodes a large text column in windows of whole pages on one thread per CPU, where pyarrow decodes a row group's column on one thread; the sample is one row group. `halo/model_loading/gigatoken_process.py` spawns a Python interpreter when Halo starts loading the tokenizer; it builds gigatoken's encoder while the parent loads the HF tokenizer (both parses hold the GIL, so they overlap only across processes), answers the probes as soon as the tokenizer is loaded, and encodes the text column from the same memory-mapped file, starting as soon as the loader writes it, into shared memory; it runs with glibc's heap padded and untrimmed, as trimming refaulted the pages gigatoken's threads regrow, a third of the encode. For an audited tokenizer snapshot (`halo/model_loading/deferred_tokenizer.py`: the files' sha256 and the library versions under which gigatoken was checked against the loaded tokenizer on the probes and 20,005 FineWeb texts), `load_tokenizer` skips `transformers` altogether: it builds gigatoken's encoder in the main process from the snapshot's own `tokenizer.json`, checks it against the recorded probe ids, and returns a stand-in that loads the tokenizer for any use the bake does not make; the bake encodes there with glibc's heap padded. The idea of skipping the tokenizer load for pinned tokenizer files is josepha-mayo's (theirs pinned Qwen3's). Inkling 2 Small's vocabulary is not rank-ordered: 482 tokens are not one merge of two lower-ranked tokens, 128,564 come from more than one merge, and 51 are reachable only by the whole-pretoken lookup (ignore_merges), so no tiktoken rank file, merge table or encoder tables can express it. Its audit records instead a prebuilt BPE snapshot (`halo/model_loading/tokenizer_ranks/<digest>.bpe`, 8.9 MB, sha256-checked like the other files there): the ids' bytes, every merge triple in rank order, the short-cache seed entries that are not their own id, the flags and the added tokens, as Halo's gigatoken extension (patch.boost3b) writes them from its `tokenizer.json` build. The audit records it only if the encoder built back from it has the `tokenizer.json` build's seed state, writes the same file again and gives the tokenizer's ids on every audited text. The extension rebuilds the encoder from it in about 30 ms, checking each merge against the vocabulary and without running a merge, where the `tokenizer.json` build took about 0.5 s. So our opt-hf code's build and encode run on this row: the encoder is built on a thread with the GIL released, started before the snapshot's hash is known, and the extension's encode writes each document's int64 ids and EOS in one Rust pass, with the seeded-cache copy into worker threads and the 1 MiB pair-rank grid. Also carried over: the Parquet load without `datasets`' builder, mapped populated; the text column's pages decoded by Halo's gigatoken extension (`halo/model_loading/_native/`, gigatoken 0.9.0 rebuilt with our patch), or by pyarrow in windows of pages where it declines; the bake's encode started on a thread as soon as the column is decoded, with a one-row-group file kept in memory; and the one parallel encode over the column. The snapshot format and its build are fb's work on our team (patch.boost3b), with fixes from a second review: the snapshot is refused where an added token gave a duplicated string another id than the rebuild would, and a damaged count is refused as truncated. Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Measured with the reference kit (`compare.py run inkling2-small-tokenization-cpu16 --base db5cca3f --repeats 3`, the kit at Halo's competition tip of Dec 2, whose clock takes in the tokenizer and sample loads) on Modal, in the public Halo image hopper-1.3.0, CPU only: 16 map workers pinned to CPUs 0-15, the row's FineWeb-Edu sample with the Inkling 2 Small tokenizer, one discarded warm-up launch per side, 3 interleaved launches per side, head `9e154d2a` from a clean checkout. No seed: the bake is deterministic.

- Whole sample: 3,677,034.4 → 398,832,136.6 text-tokens/s (median of 3 per side), 108.466x (+10746.6%). Checks passed on every launch: inputs, batch_digests (the token IDs match the base bit for bit), cold_launches, whole_launch. The head's median saves 29.8 s in the clock.

`result.json` and each launch's log and recording are in `competition/results/inkling2-small-tokenization-cpu16/`. This branch carries the code of our opt-hf submission (branch `work`, 160.147x on `qwen3-4b-tokenization-cpu16`), with Inkling 2 Small's audited tokenizer and its prebuilt BPE snapshot in place of Qwen3's; the earlier runs listed there were measured on the Qwen3 row, not on this one. On this row the code went 33.65x (`e6c048c1`, encoder built from `tokenizer.json` in the main process) → 44.60x (`f17794d3`, that build on a thread with the GIL released, ids and EOS in Rust) → 108.47x (`9e154d2a`, built from the snapshot); those runs are under `earlier-*/`. Base throughput varies about 15% between Modal containers, so compare speedups within a run.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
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

The full speed-up needs the gigatoken extra (in the Halo image). Without it, or for a tokenizer gigatoken cannot load or that diverges on a probe, bakes keep `encode_batch_fast` (1.404x on the Qwen3 row; not measured on this one). gigatoken is checked on the equivalence probes, not on every text; on the Mac all eight track tokenizers matched `__call__` on 3,000 FineWeb texts each. The native bake covers packed raw-text bakes in a run of one process; a multi-rank run, an index-mapped dataset or an unpacked bake keeps the map. Its rows stay in memory rather than in a `datasets` cache file, so a later multi-worker step copies them into its workers, and a rerun encodes again. The gigatoken process needs a spawnable Python and a text column read from one Arrow file; elsewhere the encoder is built in the main process. The first launch in a fresh container can be slower where the gigatoken process is spawned, as its interpreter reads its libraries from a cold disk; the audited path spawns none, and the kit's warm-up launch took 1.16 times the measured median in the latest run. The windowed Parquet decode covers flat string columns of 32 MiB or more; other columns and page layouts it does not recognize decode on one thread per column chunk as before. Within those, the patched extension decodes a chunk itself only where its pages are v1 pages of PLAIN values or of indices into a PLAIN dictionary, uncompressed or snappy, with no null; every other chunk takes pyarrow's reader in windows. Prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers and tokenizer classes that override an encode method. Inkling 2 Small's encoder is built from its prebuilt BPE snapshot only by the rebuilt extension (prebuilt Linux x86-64, gigatoken 0.9.0, linked in the Halo image), and only where the snapshot's sha256 is the recorded one; elsewhere, or if the extension does not load, the encoder is built from the snapshot's tokenizer.json (on a thread with the GIL released where the extension builds it, else in the main process with the installed gigatoken, holding the GIL), and without the extension the column decodes in windows with pyarrow's reader. The snapshot was checked against the tokenizer.json build's seed state and on the audited texts, not on every text. The tokenizer is Thinking Machines' (model card licence: Apache-2.0); the one file we ship derived from it is the .bpe snapshot of its vocabulary and merges, beside its sha256 entry in halo/model_loading/audited_tokenizers.json.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
