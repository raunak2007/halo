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

On the opt-gemma reference row this change makes Halo's tokenize stage 80.73x faster, on CPU alone. Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

A packed raw-text bake used to run a per-row map: one `__call__` per document, then a filter pass that copied every row back to Python to drop the empty ones. Now a stock fast tokenizer encodes through gigatoken's Rust encoder whenever gigatoken gives the ids `__call__` gives on every equivalence probe (`halo/model_loading/tokenizer_backend.py`). gigatoken is Halo's own optional extra and is installed in the image. For a run of one process, `halo/data/preprocessed/native_text_bake.py` then skips `datasets`' map altogether. The text column's Arrow buffers go to one `encode_batch` call on gigatoken's thread pool, and each document's ids and EOS are assembled into Arrow arrays on one thread per CPU. Forked map workers each started gigatoken with an empty cache and redid the same merges, so one call whose threads share their caches encodes the sample about 2x faster.

`halo/data/sources/loading.py` reads a local Parquet file without `datasets`' builder, which decodes on one thread and first sends the Hub a download count. pyarrow decodes a row group's column on one thread, and the sample is one row group, so `halo/data/sources/parquet_windows.py` decodes a large text column in windows of whole pages on one thread per CPU.

`halo/model_loading/gigatoken_process.py` spawns a Python interpreter when Halo starts loading the tokenizer. The interpreter builds gigatoken's encoder while the parent loads the HF tokenizer; both parses hold the GIL, so they overlap only across processes. It answers the probes as soon as the tokenizer is loaded. It then encodes the text column into shared memory, reading the same memory-mapped file and starting as soon as the loader writes it. It runs with glibc's heap padded and untrimmed, because trimming made gigatoken's threads fault their regrown pages in again, and those faults took a third of the encode.

For an audited tokenizer snapshot, `load_tokenizer` skips `transformers` altogether. The audit (`halo/model_loading/deferred_tokenizer.py`) records the files' sha256 and the library versions under which gigatoken was checked against the loaded tokenizer on the probes and 20,005 FineWeb texts. It builds gigatoken's encoder in the main process from the snapshot's own `tokenizer.json`, checks it against the recorded probe ids, and returns a stand-in that loads the tokenizer for any use the bake does not make. The bake then encodes in the main process, with glibc's heap padded. The idea of skipping the tokenizer load for pinned tokenizer files is josepha-mayo's (theirs pinned Qwen3's).

Gemma 4's audit records no rank file, merge table or encoder tables, because its tokenizer is not a byte-level BPE. It merges text whose spaces are replaced by `▁`, with byte fallback for characters outside its vocabulary. A tiktoken rank file of byte strings cannot express that, and neither can gigatoken's byte-level pretokenizer schemes; its special tokens also sit inside the vocabulary, from id 0. Its audit records a prebuilt SentencePiece snapshot instead (`halo/model_loading/tokenizer_ranks/<digest>.spm`, 12.7 MB in two parts, sha256-checked like the other files there). Halo's gigatoken extension (patch.boost3c) writes into it the ids' bytes, the ids the bytes-to-id table names, the byte-fallback ids and every merge as `(left, right, merged, rank)` in rank order. It copies the `tokenizer.json`'s own `normalizer`, `pre_tokenizer` and `added_tokens` in verbatim. The load reads the core tables back on rayon's threads, checking ids, rising ranks and repeated pairs. It runs the rest (normalizer, Metaspace pre-tokenizer, added tokens, speed paths) through `finish_sentencepiece`, the same code as the `tokenizer.json` build. The audit records the file only if the model built back from it gives the tokenizer's ids on every audited text and has the json build's `_state_digest`. That digest covers the vocabulary, bytes-to-id table, byte fallback, merges, both added-token lists, normalizer ops, Metaspace and every derived speed path. Halo picks the reader by the file's magic (`HALOSPM1` here, `HALOBPE1` for a byte-level BPE).

The extension builds the model in about 24 ms, without the GIL, where the `tokenizer.json` build took about 0.6 s. The encoder is built on a thread, started before the snapshot's hash is known. It encodes through the extension's SentencePiece counterparts of the opt-hf encode: a pooled encode whose per-thread states keep their caches, and a Rust pass that writes each document's int64 ids and EOS. The byte-level parts (the merge-table and encoder-tables builds, the seeded-cache copy, the pair-rank grid) do not run.

Four more parts are carried over: the Parquet load without `datasets`' builder, mapped populated; the text column's pages decoded by Halo's gigatoken extension (`halo/model_loading/_native/`, gigatoken 0.9.0 rebuilt with our patch), or by pyarrow in windows of pages where it declines; the bake's encode started on a thread as soon as the column is decoded, with a one-row-group file kept in memory; and the one parallel encode over the column. The snapshot format and its build are fb's work on our team (patch.boost3c), reviewed by a teammate.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

- Whole sample: 2,669,222.9 → 196,315,022.4 text-tokens/s (median of 3 per side), 73.548x (+7254.8%). Checks passed on every launch: inputs, batch_digests (the token IDs match the base bit for bit), cold_launches, whole_launch. The head's median saves 38.3 s in the clock.

The patched gigatoken extension and the prebuilt SentencePiece snapshot were over 10 MB. The App's copy of a submission leaves out any file over 10 MB, and without them the bake falls back to the stock gigatoken. They now ship in parts of at most 9 MB, joined in memory at load (`halo/model_loading/file_parts.py`), with the same bytes. The result above was measured on Modal with every file over 10 MB left out, as the App copies the branch. The measured files are this commit's, without the kit's `interpreter.json` records. The earlier result (68.473x, `88decd31`), measured in another container with every file present, is under `earlier-88decd31/`. This branch squashes its history into one commit to keep its changed files under 100 MB. The commits named here are on `ratuls-changes/opt-gemma-history`.

We measured with the reference kit on Modal, in the public Halo image hopper-1.3.0, CPU only. The command was `compare.py run gemma4-26b-a4b-tokenization-cpu16 --base db5cca3f --repeats 3`, with the kit at Halo's competition tip of Dec 2, whose clock takes in the tokenizer and sample loads. 16 map workers, pinned to CPUs 0-15, baked the row's FineWeb-Edu sample with the Gemma 4 tokenizer. Each side had one discarded warm-up launch and then 3 interleaved launches, with head `88decd31` from a clean checkout. No seed is set, because the bake is deterministic.

`result.json` and each launch's log and recording are in `competition/results/gemma4-26b-a4b-tokenization-cpu16/`. This branch carries the code of our opt-hf submission (branch `work`, 160.147x on `qwen3-4b-tokenization-cpu16`), with Gemma 4's audited tokenizer and its prebuilt SentencePiece snapshot in place of Qwen3's. The earlier runs listed in that submission were measured on the Qwen3 row, not on this one. On this row the code first ran at 30.17x (`2322afb0`), with the model built from `tokenizer.json` in the main process. Building it on a thread with the GIL released, with a pooled encode and ids and EOS written in Rust, gave 42.38x (`7fd0aa38`). Building it from the snapshot gave the result above (`88decd31`). The two earlier runs on this row are under `earlier-*/`. Base throughput varies about 15% between Modal containers, so compare speedups within a run.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

The row runs on CPU only and needs no GPU; the manifest says 1 GPU because the README asks that of a tokenization row. We measured on a Modal CPU container with 20 vCPU and 64 GiB of memory requested, 36 CPUs visible, and 16 map workers pinned to CPUs 0-15. Modal does not expose the CPU model (`lscpu` says unknown). `run.hardware` is empty, as the competition's FAQ asks for a CPU-only row. The command takes under 2 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- [aorfevre/halo, "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3): the idea of taking the rejected-row decision off the per-row Python path. We drop that filter pass for raw-text bakes rather than reusing their code.
- [benzaid32/halo, branch work](https://github.com/benzaid32/halo/tree/work): first to encode this row's raw text through gigatoken, in a fresh subprocess fed through temp files. We route Halo's own encoder through gigatoken; our spawned gigatoken process is our own code, started at tokenizer load so its build overlaps the HF load, with text and ids in memory-mapped files.
- [aymuos15/halo, commit fe56af38](https://github.com/aymuos15/halo/commit/fe56af38): letting forked map workers inherit the map callable instead of unpickling it, reimplemented in `coordinated_map.py`. Bakes that still map use it.
- [josepha-mayo/halo, branch opt-hf-exact-prefix](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix): the idea of bypassing `datasets`' map and encoding raw text straight from Arrow string offsets. Our native bake is our own code, built on gigatoken's batch encoder. Their `parquet_page_batches.py` also gave us the idea of decoding windows of a column's pages in parallel; `parquet_windows.py` is a separate implementation. Their branch opt-hf-tokenization-evidence ships a patched gigatoken, which pointed us at patching ours; our patch is our own.
- [avikj/halo, branch submit-opt-hf](https://github.com/avikj/halo/tree/submit-opt-hf): reading a single local Parquet file directly with pyarrow's threads. We write it to the datasets cache and memory-map it, so its rows stay file-backed.
- [mevlanayalcin/halo, branch opt-hf](https://github.com/mevlanayalcin/halo/tree/opt-hf): storing the packed rows' token ids as int32.
- [himanshu748/halo, branch work-opt-hf](https://github.com/himanshu748/halo/tree/work-opt-hf): the idea of encoding each chunk straight into its own u32 buffer with the EOS inline and handing the chunks to Arrow as a chunked `list<int32>` without a widening copy. Our chunked EOS pass is our own code in our patch; it keeps our LPT chunking and worker pool and joins documents split across chunks.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

The full speed-up needs the gigatoken extra, which the Halo image installs. Without it, or for a tokenizer gigatoken cannot load or that diverges on a probe, bakes keep `encode_batch_fast` (1.404x on the Qwen3 row; not measured on this one). gigatoken is checked on the equivalence probes, not on every text. On the Mac all eight track tokenizers matched `__call__` on 3,000 FineWeb texts each.

The native bake covers packed raw-text bakes in a run of one process. A multi-rank run, an index-mapped dataset or an unpacked bake keeps the map. The native bake's rows stay in memory rather than in a `datasets` cache file, so a later multi-worker step copies them into its workers, and a rerun encodes again. The gigatoken process needs a spawnable Python and a text column read from one Arrow file; elsewhere the encoder is built in the main process. The first launch in a fresh container can be slower where the gigatoken process is spawned, because its interpreter reads its libraries from a cold disk. The audited path spawns none, and in the latest run the kit's warm-up launch took 1.16 times the measured median.

The windowed Parquet decode covers flat string columns of 32 MiB or more. Other columns, and page layouts it does not recognize, decode on one thread per column chunk as before. Within those columns, the patched extension decodes a chunk itself only where its pages are v1 pages of PLAIN values or of indices into a PLAIN dictionary, uncompressed or snappy, with no null. Every other chunk takes pyarrow's reader in windows. Prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers and tokenizer classes that override an encode method.

Gemma 4's encoder is built from its prebuilt SentencePiece snapshot only by the rebuilt extension, and only where the snapshot's sha256 is the recorded one and the file's magic names a kind the extension reads. Otherwise it is built from tokenizer.json. With the extension, that build runs on a thread with the GIL released (about 0.6 s, the 42.38x path). Without the extension, the installed gigatoken builds it in the main process, holding the GIL (the 30.17x path). The snapshot was checked against the tokenizer.json build's model digest and on the audited texts, and not on every text. The digest covers a precompiled charsmap only by what it derives on ASCII (Gemma 4 has none). The rebuilt extension is prebuilt for Linux x86-64 and gigatoken 0.9.0, and linked in the Halo image; without it the column also decodes in windows with pyarrow's reader.

The tokenizer is Google's (model card licence: Apache-2.0; the Gemma 4 licence page it links is the Apache License 2.0 text). The one file we ship derived from it is the .spm snapshot of its vocabulary, merges and normalizer settings, beside its sha256 entry in halo/model_loading/audited_tokenizers.json.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
