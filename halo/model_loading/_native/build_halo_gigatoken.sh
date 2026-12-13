#!/usr/bin/env bash
# Rebuild halo_gigatoken_rs.abi3.so: the gigatoken 0.9.0 sdist with halo-gigatoken-0.9.0.patch applied (the rank-file
# build releases the GIL; the module is renamed so it loads beside the installed gigatoken; it adds the int64 ids+EOS
# pass and the chunked int32 ids+EOS pass, the page decode, the seeded-cache copy, the merge-table build, the parallel
# seed merges and the build from encoder tables). Run inside the Halo image, whose glibc the build then links against:
# bash halo/model_loading/_native/build_halo_gigatoken.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
toolchain=nightly-2026-07-21
sdist=https://files.pythonhosted.org/packages/64/f6/ba85ab3fb76d27b8e9babf0244617ca3d4de331d5c0eabe413f1e297d278/gigatoken-0.9.0.tar.gz
sdist_sha256=5053ab0f5dcb03430d41951c120bf6a96531048741ff611f3e265ac4ac1aa52f
# The committed halo_gigatoken_rs.abi3.so, joined from its parts: a rebuild must match it bit for bit.
so_sha256=7a565ae521f57a2a0e62bb31ae859554f68f0a33e995e448187f6c3190b05d9a
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$toolchain"
export PATH="$HOME/.cargo/bin:$PATH"
command -v maturin >/dev/null || python -m pip install 'maturin==1.14.1'
cd "$work"
curl -sL -o gigatoken.tar.gz "$sdist"
echo "$sdist_sha256  gigatoken.tar.gz" | sha256sum -c
tar xzf gigatoken.tar.gz
cd gigatoken-0.9.0
patch -p0 < "$here/halo-gigatoken-0.9.0.patch"
printf '[toolchain]\nchannel = "%s"\n' "$toolchain" > rust-toolchain.toml
maturin build --release --locked --compatibility linux --out "$work/wheels"
cd "$work/wheels" && python -m zipfile -e ./*.whl .
built=$(find . -name "halo_gigatoken_rs*.so" | head -1)
sha256sum "$built"
echo "$so_sha256  $built" | sha256sum -c
# Committed in parts of at most 9 MB (halo/model_loading/file_parts.py), joined in memory at load.
built=$(readlink -f "$built")
cd "$here/../../.."
python -c 'import sys; from pathlib import Path; from halo.model_loading.file_parts import save_split_file
save_split_file(Path(sys.argv[2]), Path(sys.argv[1]).read_bytes())' "$built" "$here/halo_gigatoken_rs.abi3.so"
