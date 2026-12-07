# Tokenizer rank files

Each file is the byte-level BPE vocabulary of one audited tokenizer snapshot (`../audited_tokenizers.json`, keyed by
the same sha256), written by `scripts/before_training/audit_tokenizer.py --ranks-scheme` as tiktoken rank lines: a
token's bytes in base64, then its id. gigatoken loads it with the recorded pretokenizer scheme and the snapshot's own
`tokenizer_config.json` in about half the time of the snapshot's `tokenizer.json`; the audit recorded it only after it
gave the loaded tokenizer's ids on every audited text.

A `.pairs` file beside a rank file holds each rank's merge pair, two little-endian u32 ids per rank (`0xFFFFFFFF`
twice for a one-byte token), as Halo's gigatoken extension (`../_native/`) writes them from the rank file. That
extension reads the merge table from it instead of running BPE over every token to rebuild it, which takes about 0.06
s off the encoder build. This one was checked to give the rank file's ids on 20,000 FineWeb-Edu texts, and a test
checks it against the rank file's merge table and on the probes; the audit script records one only after its encoder
gives the rank file's ids on every audited text.

`681bee81….tiktoken` comes from the `tokenizer.json` of
[Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) at revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, released by the Qwen team under the Apache License 2.0.
