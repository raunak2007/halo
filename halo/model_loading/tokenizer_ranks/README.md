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

This branch's audited snapshot, of [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) at revision `885d78bfca61a7e9a498e33cfa7ad35850533b8c`, has no rank file: its vocabulary is not rank-ordered: 482 tokens are not one merge of two lower-ranked tokens,
128,564 come from more than one merge, and 51 are reachable only by the whole-pretoken lookup (`ignore_merges`), which
gigatoken's rank-file build cannot represent.

A `.bpe` file is the BPE snapshot of an encoder Halo's gigatoken extension built from a byte-level `tokenizer.json`
(`_bpe_snapshot`), all little-endian u32: `HALOBPE1`, the flags (ignore_merges, NFC, add_prefix_space, explicit merge
ranks), the pretokenizer scheme's name, the counts, one byte offset per id plus one and the ids' bytes, every merge as
`(left, right, merged, rank)` in rank order, the short (1 to 15 byte) entries whose seed is not their own id, and the
added tokens. The extension rebuilds the encoder from it (`from_bpe_snapshot`, without the GIL) in about 30 ms, where
the `tokenizer.json` build takes about 0.5 s, checking that each merge joins its parts' bytes. The audit script, run
with no rank scheme, records one only after the encoder built back from it has the `tokenizer.json` build's seed state,
writes the same file again and gives the tokenizer's ids on every audited text. This branch's is Inkling 2 Small's; it
is derived from that tokenizer's files (Apache-2.0).

## Licence of the shipped file

`2bc637083e400441900c65625c532d5d9b75390079eab128aa31128af1ba1e51.bpe` is derived from the `tokenizer.json` of
[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (revision
`885d78bfca61a7e9a498e33cfa7ad35850533b8c`), licensed under the Apache License 2.0. It holds that tokenizer's
vocabulary and merges in a different layout, written by `scripts/before_training/audit_tokenizer.py`; no other part of
the model is included.
