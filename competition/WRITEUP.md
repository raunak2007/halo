# Faster raw-text tokenization in Halo

Team lead: @raunak2007
Track: opt-hf, tokenization category, reference row `qwen3-4b-tokenization-cpu16`
Code: https://github.com/raunak2007/halo/tree/work

## Result

On the reference row, our change speeds up Halo's tokenize stage by **44.98x** under the current reference kit, with token IDs identical to the base commit, bit for bit.

| run | base, text-tokens/s (median of 3) | this change, text-tokens/s (median of 3) | speedup |
|---|---|---|---|
| submitted: `e9716fca` vs base `db5cca3f`, Dec 2 kit, clean checkout | 3.97 M | 178.66 M | **44.976x** |
| audited snapshot baked without loading the tokenizer (`64b5e130`) | 3.10 M | 133.45 M | 42.988x |
| whole-round windows, EOS-only fill, prefetched encode with early probes (`79dcc735`) | 3.06 M | 85.81 M | 28.001x |
| process heap padded, column joined on the decode threads (`a3903ccd`) | 3.35 M | 83.85 M | 25.043x |
| null-document fix, process start without pyarrow's compute kernels (`c485fe07`) | 2.69 M | 55.18 M | 20.505x |
| spawned gigatoken process, loading pyarrow's compute kernels at start (`21c156bf`) | 3.09 M | 58.82 M | 19.007x |
| sample decoded in page windows, gigatoken built in the main process (`baf069c1`) | 3.00 M | 49.43 M | 16.465x |
| one gigatoken call over the column, sample decoded on one thread (`b39f4cda`) | 3.06 M | 41.36 M | 13.518x |
| gigatoken through `datasets`' map, forked workers (`46c4e40b`) | 2.99 M | 25.93 M | 8.669x |
| first version, `encode_batch_fast` only (`cef84fc6`) | 2.62 M | 3.67 M | 1.404x |

The kit's clock covers loading the tokenizer and the sample as well as the tokenize stage. Every run passed the kit's checks on every launch: inputs, batch digests, cold launches and whole launch. Base throughput varies about 15% between Modal containers, so compare speedups within a run.

## What was slow

A raw-text bake (`mode: text`) ran a per-row map. Each document went through the tokenizer's `__call__` alone, and a second pass copied every row back into Python to drop the empty ones. We took the costs out in nine rounds.

1. **The encoder** (1.40x, then 8.67x). Hugging Face's `encode_batch_fast` encodes Qwen3's text at about 0.8M tokens per second on one CPU. gigatoken, a Rust BPE encoder that Halo already ships as an optional backend and that the Halo image installs, does 22–34M on the same CPU and gives the same ids. Our second version encoded through it inside `datasets`' map, built Arrow rows without a Python int per token, and let forked workers inherit the encoder instead of unpickling a 10 MB tokenizer each.
2. **Cold workers.** Profiling the 8.67x version on the 16-CPU container showed the encode was still most of the stage. Each forked worker started gigatoken with an empty pretoken cache and redid the merges of the same frequent words, so the 16 workers took 1.3–1.6 s each. One `encode_batch` call over the whole sample on gigatoken's own thread pool, whose threads share their caches, took 0.83 s.
3. **The loads.** `datasets`' Parquet builder decodes the sample on one thread and first sends the Hub a download count over HTTPS, about half a second on a Modal container, for a file that is already on disk.
4. **The Parquet decode** (13.52x, then 16.46x). With the encode down to about half a second, decoding the sample's text column was the largest step left, 1.3–1.4 s. The sample is one row group, and pyarrow decodes a column chunk on one thread. The chunk is a run of independent pages, though, each holding whole rows, so windows of pages can decode at the same time. Our loader had also stored the column in 1,000-row record batches, which the bake then copied back together, 480 MB, before encoding.
5. **Parsing the tokenizer twice** (19.01x, then 20.51x). At about 2.1 s a launch, the clock was mostly `transformers` loading the tokenizer (0.5–0.8 s, in its own Python code), gigatoken parsing the same `tokenizer.json` (0.35 s) and the encode (0.42 s). Both parses hold the GIL, so they cannot overlap on threads. A forked process could build gigatoken's encoder alongside, but after a fork every page the parent writes is copied, and CPython writes to every object it touches: the tokenizer load ran twice as slowly. A spawned interpreter shares no pages, so we start one when Halo starts loading the tokenizer, and it builds the encoder on another core while the parent loads the tokenizer and the sample. Its first version (19.01x) also loaded pyarrow's compute kernels to drop empty documents, a quarter second in a fresh interpreter that sometimes kept the parent waiting; a column with no nulls is now checked from its offsets alone.
6. **The heap** (20.51x, then 25.04x). Timing the process's encode alone on the 16-CPU container gave 0.34 s, and a second encode of the same text 0.17 s. The second run did not gain from gigatoken's caches: warming them with the vocabulary's words changed nothing. It gained from memory already mapped. glibc gives the top of its heap back to the OS whenever more than 128 KiB there is free, and gigatoken's 16 threads free and regrow their output all through the encode, so the same pages were unmapped and faulted in again. Starting the process with a padded heap that is not trimmed (`MALLOC_TOP_PAD_` and `MALLOC_TRIM_THRESHOLD_`) took the encode to 0.20–0.23 s with the same ids. In the parent, the windowed text column was copied back together on one thread (0.06–0.15 s); it is now copied on the decode threads (0.017 s).
7. **Overlap and small copies** (25.04x, then 28.00x). Three changes of a few hundredths of a second each. The windowed decode now cuts the column into whole rounds of one window per thread, so no thread decodes a lone last window while the others wait (0.126 s for the sample's column, from 0.150 s). The process writes each document's ids once and its EOS once, where it filled the output first and wrote the ids over it. And the loader now offers the Arrow file to the process as soon as it is written, so the encode starts before the bake asks for it. A first try at that was slower: the probes and the prefetched encode ran in the same gigatoken encoder at once, so the probes either waited half a second or came back wrong and sent the bake to the parent. `load_tokenizer` now sends the probes the moment the tokenizer is loaded, and the process answers them before the loader can offer a file.
8. **Not loading the tokenizer** (28.00x, then 42.99x). The clock was now mostly `transformers` building the Qwen3 tokenizer in Python, 0.6–0.8 s of about 1.0 s, and a raw-text bake reads nothing from it but its EOS id once gigatoken is shown to give its ids. Loading it on a thread did not help: the load and the sample load both hold the GIL for most of their time. So for an audited snapshot the bake no longer loads it. An audit records, for one set of tokenizer files and one set of transformers, tokenizers and gigatoken versions, the loaded tokenizer's EOS and pad tokens, EOS id, length and its ids of Halo's probes; a script writes it once gigatoken matches the loaded tokenizer on the probes and on 20,005 FineWeb texts. `load_tokenizer` then builds gigatoken's encoder in the main process, checks it on the probes against the recorded ids, and returns a stand-in that loads the real tokenizer on any use the bake does not make. With no tokenizer to wait for, the separate process no longer paid for its own start, 0.35 s of imports, so this path encodes in the main process, with glibc's heap padded from the build to the end of the bake (the build too ran a third faster). josepha-mayo's branch had the idea first, for hash-pinned Qwen3 files; ours is not tied to one model and ships no compiled code.
9. **A lighter vocabulary file** (42.99x, then 44.98x). That left gigatoken parsing the 10 MB `tokenizer.json`, 0.24 s in one Rust call that holds the GIL, as the largest step. gigatoken also reads tiktoken rank lines (each token's bytes and its id) and has a built-in `qwen2` pretokenizer scheme; from a rank file of the same vocabulary and the snapshot's `tokenizer_config.json` it builds the encoder in 0.10 s, with the same ids on all 20,005 audited texts. The audit script now writes that rank file for a byte-level BPE and records it, with its sha256, only if it matches the loaded tokenizer on every text; the bake loads from it when it is there and unchanged and checks the encoder on the probes either way. Leaving the merges out of the JSON instead was faster too, but gave other ids.

We also tried a few things that didn't pay off: wider batches, int32 output, warming gigatoken's pretoken cache with the vocabulary, writing the cache file through a memory map on 16 threads (slower on the container's disk), and running the map in process through `datasets`. That last one halved CPU time but left the clock where it was, because `datasets`' per-batch Python work took the place of the worker startup it saved.

## What we changed

- `halo/model_loading/tokenizer_backend.py`: for a stock fast tokenizer, `build_batch_encoder` builds a gigatoken encoder and runs Halo's equivalence probes through it. If every probe gives the ids `__call__` gives, the bake encodes through gigatoken; if gigatoken is missing, cannot load the tokenizer or differs on any probe, it keeps `encode_batch_fast`, and `HALO_NATIVE_TEXT_ENCODE=0` turns the gigatoken path off. `encode_strings_with_eos` takes an Arrow string array, builds gigatoken's input from its buffers with no Python string per text, encodes it in one parallel call, and assembles each document's ids and EOS into Arrow arrays on one thread per CPU.
- `halo/data/preprocessed/native_text_bake.py`: for a packed raw-text bake in a run of one process, `tokenize_dataset` skips the map and returns those rows as a dataset keyed as the map's output would be. A multi-rank run, whose ranks share the map's cache file, an index-mapped dataset or a non-string column keeps the map.
- `halo/data/sources/loading.py`: a local Parquet file is read one row group at a time, written into an Arrow file in the datasets cache as one record batch per row group, and memory-mapped, so the bake reads each row group's text as one array without a copy. The split, features and rows are what `load_dataset("parquet")` gives.
- `halo/data/sources/parquet_windows.py`: a flat string column chunk of 32 MiB or more is cut into windows of at least 4,096 rows of whole pages, in whole rounds of one window per CPU, and pyarrow's own reader decodes the windows on one thread per CPU. A window that needs no dictionary page is read in place from the mapped file through a one-column footer naming just its pages; one that needs it is copied behind the dictionary page. Concatenated in order on the same threads, they are the column. Any page layout it does not recognize, and every other column, reads the ordinary way.
- `halo/model_loading/gigatoken_process.py`: for a text bake in a run of one process, the prepare tool's `load_tokenizer` spawns a Python interpreter that runs this module as a script (no Halo import) and builds gigatoken's encoder from the tokenizer files, then starts awkward and gigatoken's thread pool while it waits. It runs with glibc's heap padded and untrimmed, unless the environment sets those variables. `load_tokenizer` sends it the equivalence probes as soon as the tokenizer is loaded, and the bake checks the answer against the parent's tokenizer. The loader offers it the Arrow file as soon as it is written, so it may start encoding before the bake asks; it runs at a lower scheduling priority (niceness 10), so a prefetched encode does not take CPUs from the parent's load. It then sends the path of the memory-mapped Arrow file holding the text and a digest of the column's offsets; the process maps the same file, checks the digest, encodes, and writes each document's ids and EOS into a shared-memory file that the parent maps as Arrow arrays. A probe or digest mismatch, or any error, leaves the encode to the parent's own gigatoken encoder, and `HALO_NATIVE_TEXT_ENCODE=0` turns the whole native path off.
- `halo/model_loading/deferred_tokenizer.py` and `audited_tokenizers.json`: an audited snapshot is the sha256 of a snapshot's non-weight files with the transformers, tokenizers and gigatoken versions it was audited under, mapped to what a raw-text bake reads of the loaded tokenizer and its ids of the equivalence probes. `scripts/before_training/audit_tokenizer.py` records one after gigatoken, built from the snapshot, matches the loaded tokenizer on the probes and on every text of the Parquet files given. For a text bake of an audited snapshot with no override, `load_tokenizer` builds gigatoken's encoder, checks it against the recorded probe ids and returns a `DeferredTokenizer`; `tokenize_dataset` bakes a packed raw-text dataset through that encoder, and any other use or bake loads the tokenizer as before. An audit may also record a tiktoken rank file of the vocabulary (`halo/model_loading/tokenizer_ranks/`, sha256-checked) with the gigatoken pretokenizer scheme that loads the same encoder from it in about half the time. `halo/model_loading/glibc_heap.py` pads glibc's heap from the build to the end of the bake and then sets glibc's defaults back.
- `halo/data/pipeline/text_rows.py` and `coordinated_map.py`: bakes that still map drop empty documents in the map, write Arrow rows directly, and let forked workers inherit the map callable.

On the Mac, the full sample (100,000 rows, 104M tokens) keeps the base commit's digest, and all eight track tokenizers (Qwen3-4B-Instruct-2507, gpt-oss-20b, Gemma 4, Mistral Small 4, Nemotron 3.5 Lightning, Inkling 2 Small, Muse Glimmer, Muse Spark) take the gigatoken path with no mismatched row on 3,000 FineWeb texts each. Tests in `tests/cpu/model_loading/test_batch_encoder.py`, `tests/cpu/data/test_map_callable_pickling.py` , `tests/cpu/data/test_local_data_file_sources.py`, `tests/cpu/data/test_parquet_windows.py` and `tests/cpu/model_loading/test_gigatoken_process.py` cover the equivalence, the fallbacks, the native bake against the map, sliced and large-string inputs, the loader against `load_dataset`, and the windowed decode against `read_row_group` across codecs, dictionary use, both data page versions, nulls and several row groups, and the process bake against the in-process one, with its declines and fallbacks.

The 19.01x version had a bug the sample does not reach: a column holding null documents but no empty ones baked each null as a row holding only EOS, which the map drops. The native bake test now runs nulls alone, empty documents alone and both together; the nulls-alone case fails on that version.

## How we measured

We used Halo's reference kit, unmodified:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
```

The kit ran inside the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, CPU only, with 16 map workers pinned to CPUs 0–15. Each side got one discarded warm-up launch, then 3 interleaved launches, each a cold run over the whole pinned sample. `result.json` and every launch's log are in `competition/results/qwen3-4b-tokenization-cpu16/`, with the earlier runs in `earlier-*/`.

To reproduce one launch (under 2 minutes from empty caches, download included):

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

## Models, data and software

- Tokenizer: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`
- Data: `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, the first 100,000 rows of `sample/10BT/000_00000.parquet`
- In the image: gigatoken 0.9.0, awkward, transformers 5.24.1, tokenizers 0.23.1, datasets 5.0.1, pyarrow 24.0.0, Python 3.12.3

## Platforms used

- **Modal**: all official measurement, on CPU containers (20 vCPU requested, 16 pinned workers) running the reference kit in the public Halo image, plus short profiling jobs that timed each step of the clock and a job that timed the reproduce command from empty caches. Starter-plan monthly credit only.
- A MacBook Air for development, profiling and the equivalence checks (not used for any reported number).

## Credit

- [benzaid32/halo, branch `work`](https://github.com/benzaid32/halo/tree/work) was first to encode this row's raw text through gigatoken, in a fresh subprocess fed through temp files. We route Halo's own encoder through gigatoken; our spawned gigatoken process is our own code, started at tokenizer load so its build overlaps the HF load, with text and ids passed through memory-mapped files.
- [aymuos15/halo, commit `fe56af38`](https://github.com/aymuos15/halo/commit/fe56af38) had forked map workers inherit the map callable instead of unpickling it. We reimplemented it in `coordinated_map.py`.
- [josepha-mayo/halo, branch `opt-hf-exact-prefix`](https://github.com/josepha-mayo/halo/tree/opt-hf-exact-prefix) bypasses `datasets`' map and encodes raw text straight from Arrow string offsets, on the data-processing row. That gave us the idea for the native bake, which is our own code on gigatoken's batch encoder. Their `parquet_page_batches.py` also decodes windows of a column's pages in parallel by wrapping each in a one-column footer; our `parquet_windows.py` follows that idea in a separate implementation.
- [avikj/halo, branch `submit-opt-hf`](https://github.com/avikj/halo/tree/submit-opt-hf) reads a single local Parquet file directly with pyarrow's threads. Our loader does the same and memory-maps the result from the datasets cache.
- [aorfevre's commit "data: decide rejected rows on Arrow batches"](https://github.com/aorfevre/halo/commit/65a52d9f4e25c012758a242ecb791b647f35b5e3) gave us the idea of taking the rejected-row decision off the per-row Python path. For raw-text bakes we remove that pass entirely.

## Limits

- The full speed-up needs the gigatoken extra, which the Halo image installs. Without it, or for a tokenizer gigatoken cannot load or that differs on a probe, bakes keep `encode_batch_fast` (1.40x on this row).
- gigatoken is checked on Halo's probe texts, not on every text a bake encodes.
- The native bake covers packed raw-text bakes in a run of one process. Its rows stay in memory rather than in a `datasets` cache file, so a later multi-worker step, such as packing on the data-processing row, copies them into its workers, and a rerun encodes again.
- Prompt-completion and preference bakes still call `__call__` once per row, as do slow tokenizers and tokenizer classes that override an encode method. Chat bakes take the gigatoken path through the map, but we did not re-measure them.
- The windowed decode covers flat string columns. A nested or non-string column, a smaller one, or a page layout it does not recognize reads on pyarrow's single thread per column chunk as before.
- The gigatoken process needs a Python that can spawn a child and a text column read from one Arrow file (a local Parquet file is). Elsewhere the encoder is built in the main process, as at 16.46x.
- The first launch in a fresh container is slower: the spawned interpreter reads its libraries from a cold disk. The kit's discarded warm-up launch took 1.02 times the measured median.
- Modal doesn't expose the CPU model, so the hardware is described as the container we requested.
