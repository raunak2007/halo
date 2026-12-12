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

A `.tables` file beside them holds the rank file's tokens decoded and the short-cache seed they give, as Halo's
gigatoken extension writes them from its rank-file build (`_encoder_tables`), all little-endian: `HALOTBL1`, the rank
count, the count of seed exceptions, one byte offset per rank plus one, the tokens' bytes, then each short (1 to 15
byte) rank whose BPE merge is not its own id, with that merge (none for this vocabulary). With the `.pairs` file the
extension builds the encoder from it without reading the rank file, decoding base64 or running BPE over every short
token, which takes the build from about 0.042 s to 0.011 s on a 10-core Mac. The build leaves the same short cache,
slot for slot, as the rank-file build; this one was checked to give that build's ids on the 100,000 texts of the
devbench FineWeb sample, and the audit script records one only after its encoder has the rank-file build's seed
state and gives the rank file's ids on every audited text.

This branch's audited snapshot, of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, has no rank file: it is a SentencePiece-style BPE with byte fallback, not a byte-level BPE, so it has no tiktoken rank
form.

A `.spm` file is the SentencePiece snapshot of a byte_fallback BPE `tokenizer.json`, as Halo's gigatoken extension
writes it (`_sentencepiece_snapshot`), all little-endian u32: `HALOSPM1`, the id count, one byte offset per id plus one
and the ids' bytes (before the added tokens extend them), the ascending ids the bytes-to-id table names, 256
byte-fallback ids, every merge as `(left, right, merged, rank)` in rising rank, then the file's own `normalizer`,
`pre_tokenizer` and `added_tokens` as one JSON object, kept verbatim. The extension rebuilds the model from it
(`SentencePieceTokenizer.from_sentencepiece_snapshot`, without the GIL) in about 24 ms, where the `tokenizer.json`
build takes about 0.6 s: it checks the ids, ranks and pairs and runs the configuration through the json build's own
code (`finish_sentencepiece`). The audit script, run with no rank scheme, records one only after the model built back
from it has the `tokenizer.json` build's model digest (`_state_digest`) and gives the tokenizer's ids on every audited
text. `load_tokenizer` picks the reader by the file's first eight bytes (`HALOSPM1` or `HALOBPE1`).

## Licence of the shipped file

`3e4830c5c22d9cc22b9b379e06fea49040e9df4598f2df8ce00b3a2ea757d27e.spm` is derived from the `tokenizer.json` of
[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), licensed under the Apache License 2.0 (the model card's licence; the
[Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license) it links is the Apache License 2.0 text). It
holds that tokenizer's vocabulary, merges and normalizer, pre-tokenizer and added-token settings in a different
layout, written by `scripts/before_training/audit_tokenizer.py`; no other part of the model is included.
