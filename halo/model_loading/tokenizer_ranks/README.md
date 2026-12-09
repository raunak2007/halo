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
byte) rank whose BPE merge is not its own id, with that merge. With the `.pairs` file the
extension builds the encoder from it without reading the rank file, decoding base64 or running BPE over every short
token, which takes the build from about 0.042 s to 0.011 s on a 10-core Mac. The build leaves the same short cache,
slot for slot, as the rank-file build, and the audit script records one only after its encoder has the rank-file build's seed
state and gives the rank file's ids on every audited text.

An `.added.json` file beside a rank file holds the snapshot's added tokens as a `tokenizer_config.json`'s
`added_tokens_decoder`, written by the audit script from the snapshot's `tokenizer.json` only where the snapshot's own
`tokenizer_config.json` leaves some of them out: gigatoken's rank-file builds take the added tokens from the config
they are given, so the audit and the bake give them this file in place of the snapshot's. It is recorded with the rank
file, which the audit records only after the build from both gives the loaded tokenizer's ids on every audited text
(here, for Mistral Small 4, whose `tokenizer_config.json` lists none of its 1,000 added tokens).

A rank file's row may be empty, a line holding only its id: an added token numbered among the ranks, below the last id
that is not an added token's, takes that row, which Halo's gigatoken extension fills with the added token at load
(an empty row no added token fills, or an added token on a row that has bytes, refuses the load). Here the 1,000
special tokens at ids 0 to 999 are such rows; the `.pairs` file gives them no merge and the `.tables` file writes them
empty. Installed gigatoken refuses such a file, so the audit builds its checked encoder with the extension.

`ba86987d….tiktoken` and `ba86987d….added.json` come from the `tokenizer.json` of
[mistralai/Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) at revision
`a11f36bebf709121056b1dbcc943d1c6afbe494d`, released by Mistral AI under the Apache License 2.0. Its files were
audited on the 20,000 first texts of the reference row's FineWeb-Edu sample with the `nemotron` scheme.
