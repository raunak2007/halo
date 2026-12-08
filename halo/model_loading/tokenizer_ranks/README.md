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

An `.added.json` file beside a rank file holds the snapshot's added tokens as a `tokenizer_config.json`'s
`added_tokens_decoder`, written by the audit script from the snapshot's `tokenizer.json` only where the snapshot's own
`tokenizer_config.json` leaves some of them out: gigatoken's rank-file builds take the added tokens from the config
they are given, so the audit and the bake give them this file in place of the snapshot's. It is recorded with the rank
file, which the audit records only after the build from both gives the loaded tokenizer's ids on every audited text
(none for this branch's snapshot, which has no rank file).

This branch's audited snapshot, of
[nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`, has no rank file: its 1,000 special tokens take ids 0 to 999
inside the vocabulary, where gigatoken's rank-file loader requires them after the ranks, so the encoder is built from
the snapshot's own `tokenizer.json`.
