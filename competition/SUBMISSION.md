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

A packed raw-text bake used to run a per-row map: one `__call__` per document, then a filter pass that copied every row back to Python to drop the empty ones. Now a stock fast tokenizer encodes through gigatoken's Rust encoder (Halo's own optional extra, installed in the image) whenever gigatoken gives the ids `__call__` gives on every equivalence probe (`halo/model_loading/tokenizer_backend.py`). For a run of one process, `halo/data/preprocessed/native_text_bake.py` then skips `datasets`' map altogether: the text column's Arrow buffers go to one `encode_batch` call on gigatoken's thread pool, and each document's ids and EOS are assembled into Arrow arrays on one thread per CPU. Forked map workers each started gigatoken with an empty cache and redid the same merges, so one call whose threads share their caches encodes the sample about 2x faster. `halo/data/sources/loading.py` reads a local Parquet file without `datasets`' builder, which decodes on one thread and first sends the Hub a download count, and `halo/data/sources/parquet_windows.py` decodes a large text column in windows of whole pages on one thread per CPU, where pyarrow decodes a row group's column on one thread; the sample is one row group. `halo/model_loading/gigatoken_process.py` spawns a Python interpreter when Halo starts loading the tokenizer; it builds gigatoken's encoder while the parent loads the HF tokenizer (both parses hold the GIL, so they overlap only across processes), answers the probes as soon as the tokenizer is loaded, and encodes the text column from the same memory-mapped file, starting as soon as the loader writes it, into shared memory; it runs with glibc's heap padded and untrimmed, as trimming refaulted the pages gigatoken's threads regrow, a third of the encode. For an audited tokenizer snapshot (`halo/model_loading/deferred_tokenizer.py`: the files' sha256 and the library versions under which gigatoken was checked against the loaded tokenizer on the probes and 20,005 FineWeb texts), `load_tokenizer` skips `transformers` altogether: it builds gigatoken's encoder in the main process, from a recorded tiktoken rank file of the vocabulary where the audit has one (half the time of the 10 MB `tokenizer.json`), checks it against the recorded probe ids, and returns a stand-in that loads the tokenizer for any use the bake does not make; the bake encodes there with glibc's heap padded. The idea of skipping the tokenizer load for pinned Qwen3 files is josepha-mayo's. That build holds the GIL in gigatoken 0.9.0, so it ran before the sample load; Halo now ships gigatoken's extension rebuilt with a three-line patch that releases the GIL there (`halo/model_loading/_native/`, with the patch, gigatoken's MIT license and a script that rebuilds it in the Halo image), and builds the encoder on a thread while the sample loads (`halo/model_loading/patched_gigatoken.py`); in one container that gave 1.209x over the 44.98x version. The same extension also writes each document's int64 ids and EOS in one parallel pass from the Arrow buffers, where numpy filled them through a mask (0.621 s to 0.593 s median clock against the 62.16x version, timed in turns in one container). While that build runs, the windowed decode leaves it one CPU (0.593 s to 0.575 s). The bake's encode also starts on a thread as soon as the loader decodes the column, while it writes the column's cache file (0.575 s to 0.550 s). Each of gigatoken's worker threads now copies the seeded pretoken cache instead of reseeding it from the vocabulary (213.8 M to 237.0 M text-tokens/s median against the 68.88x version, 10 launches each in one container). The audit also records the snapshot's merge table, from which the extension builds the encoder without rebuilding it from the ranks, and a one-row-group Parquet file whose text column the bake's encode starts on is kept in memory rather than copied into its Arrow cache file, which slowed the encode running beside it (0.570 s to 0.468 s median clock against the 81.61x version, 10 launches each in one container). The extension is committed in this version: in earlier ones the `*.so` ignore rule had kept it out of the commit, so their official runs measured a working tree that held it, and a checkout of them took the installed-gigatoken path. Token IDs, row boundaries and order are unchanged: the kit's batch digests match the base commit.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Measured with the reference kit (`compare.py run qwen3-4b-tokenization-cpu16 --base db5cca3f --repeats 3`, the kit at Halo's competition tip of Dec 2, whose clock takes in the tokenizer and sample loads) on Modal, in the public Halo image hopper-1.3.0, CPU only: 16 map workers pinned to CPUs 0-15, the row's FineWeb-Edu sample with the Qwen3-4B-Instruct-2507 tokenizer, one discarded warm-up launch per side, 3 interleaved launches per side, head `354940b5` from a clean checkout. No seed: the bake is deterministic.

- Whole sample: 2,909,572.9 → 256,119,974.9 text-tokens/s (median of 3 per side), 88.027x (+8702.7%). Checks passed on every launch: inputs, batch_digests (the token IDs match the base bit for bit), cold_launches, whole_launch. The head's median saves 35.3 s in the clock.

`result.json` and each launch's log and recording are in `competition/results/qwen3-4b-tokenization-cpu16/`. Earlier runs are beside them, each under the commit it measured: gigatoken's workers copying the seeded cache, 81.611x (`earlier-d6254994/`), the extension committed, 68.878x (`earlier-598ddda9/`), and before it, all with the extension untracked: encoding while the cache file is written, 70.871x (`earlier-688cc304/`), a CPU left to the encoder build, 68.884x (`earlier-f8d7a24f/`), the ids and EOS written in one Rust pass, 58.727x with a faster base (`earlier-61136a31/`), the encoder built on a thread with the GIL-releasing gigatoken, 62.162x with a slower base (`earlier-5d250662/`), the audited vocabulary loaded from a rank file, 44.976x (`earlier-e9716fca/`), the audited snapshot baked without the tokenizer, 42.988x (`earlier-64b5e130/`), the window rounds, EOS-only fill and prefetched encode, 28.001x (`earlier-79dcc735/`), the padded process heap with the column joined on the decode threads, 25.043x (`earlier-a3903ccd/`), the null-document fix with a leaner process start, 20.505x (`earlier-c485fe07/`), the spawned gigatoken process loading pyarrow's compute kernels at start, 19.007x (`earlier-21c156bf/`), the windowed decode with gigatoken built in the main process, 16.465x (`earlier-baf069c1/`), one gigatoken call over the column with the sample decoded on one thread, 13.518x (`earlier-b39f4cda/`), the gigatoken map with forked workers, 8.669x (`earlier-46c4e40b/`; the same commit from a mounted checkout, 8.466x, `earlier-46c4e40b-mounted/`), and the `encode_batch_fast` version, 1.404x under this kit (`earlier-01b4206e/`) and 1.652x and 1.449x under the Dec 1 kit, whose clock covered the tokenize stage alone (`earlier-284097bb/`, `earlier-b196c17b/`). Base throughput varies about 15% between Modal containers, so compare speedups within a run.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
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

The full speed-up needs the gigatoken extra (in the Halo image). Without it, or for a tokenizer gigatoken cannot load or that diverges on a probe, bakes keep `encode_batch_fast` (1.404x on this row). gigatoken is checked on the equivalence probes, not on every text; on the Mac all eight track tokenizers matched `__call__` on 3,000 FineWeb texts each. The native bake covers packed raw-text bakes in a run of one process; a multi-rank run, an index-mapped dataset or an unpacked bake keeps the map. Its rows stay in memory rather than in a `datasets` cache file, so a later multi-worker step copies them into its workers, and a rerun encodes again. The gigatoken process needs a spawnable Python and a text column read from one Arrow file; elsewhere the encoder is built in the main process. The first launch in a fresh container can be slower where the gigatoken process is spawned, as its interpreter reads its libraries from a cold disk; the audited path spawns none, and the kit's warm-up launch took 1.08 times the measured median in the latest run. The windowed Parquet decode covers flat string columns of 32 MiB or more; other columns and page layouts it does not recognize decode on one thread per column chunk as before. Prompt-completion and preference bakes still run one `__call__` per row, as do slow tokenizers and tokenizer classes that override an encode method. The GIL-releasing gigatoken is a prebuilt Linux x86-64 extension for gigatoken 0.9.0, linked in the Halo image; on another version or platform, or if it does not load, the encoder is built on the calling thread as at 44.98x.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @raunak2007, 2026-12-01
