# CK-14 transport comparison

Run from the Prism root with Python 3.11+ and the standalone [UORC 0.6.0 CLI](https://github.com/The-UOR-Foundation-Archive/compression/releases/tag/v0.6.0).

```sh
python3 tools/codec-comparison/measure.py /absolute/path/to/uorc
```

The tool reads [the committed symbol fixtures](../../uor-matmul/oracles/symbols/manifest.json), verifies input hashes, expands the symbols byte for byte and compares transport sizes. For each matrix it checks the dense and code-only archives against their originals, decompresses both, compares every byte and requires rejection of a last-byte mutation. Temporary files are removed on exit. No package dependency, network access or workflow change is required during measurement.

## Observations in bytes

Prism 2e34e3b61362a47cf6530629166a335bbc658795, Linux x86-64, UORC 0.6.0 with two threads. Release tarball SHA-256 was `9591940752fa2495f839957dd9b9e398bef998e0481a13c0ad03dee7d64f8821`. Gzip sizes can vary by runtime.

| Matrix | Dense f32 | Gzip level 6 | UORC dense | Codes plus book | UORC codes plus book |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13 × 257 | 13,364 | 5,425 | 3,672 | 4,365 | 4,410 |
| 1024 × 1024 | 4,194,304 | 1,635,071 | 1,052,829 | 1,049,600 | 1,049,647 |

The last two columns charge the full 1,024-byte codebook per matrix. The JSON output reports encoded codes separately. Sharing the book across matrices favors the existing symbol representation further. All comparisons exclude the common external fixture metadata and decoder.

UORC saved 693 bytes over codes plus book for the small matrix and cost 3,229 extra bytes for the large one. Wrapping existing codes added 45 and 47 bytes respectively. Keep the current CK-14 format. These two fixtures establish neither a general compression advantage nor a replacement for standalone CLI, Rust library and WebAssembly distribution.

## Container profiles

The UORC client in [`compression/`](../../compression) reads and writes one container: format 2, profile 1, sealed by UORC-SHA256-CHAIN-v1. Profile 2 is the Prism container that PrismPM wrote as holo v6 ([ADR-018](https://github.com/UOR-Foundation/prismpm/blob/main/docs/adr/018-blake3-content-address.md)): the same framing, sealed by unkeyed BLAKE3. The fold changes neither. The client refuses a profile 2 archive as undecodable (exit status 4, no output) and a reader of both profiles records which one it read.

[`containers.tsv`](../../compression/crates/uorc/tests/profiles/containers.tsv) holds 76 whole archives with the verdict of each side: 24 well-formed ones (12 of each profile over the same objects; the profile 2 archives are PrismPM's `tests/data/holo-v6-container.json`, byte for byte), 32 that are never well formed (wrong seal for the profile, unregistered profile or format byte, truncated, trailing byte) and 20 single-byte mutations with the seal left as it was, including each profile relabelled as the other. The client's test [`profile_boundary.rs`](../../compression/crates/uorc/tests/profile_boundary.rs) and the reader here both read that file.

```sh
python3 tools/codec-comparison/container_profiles.py
python3 tools/codec-comparison/container_profiles.py --uorc /absolute/path/to/uorc
```

The first command checks every line with a standard-library reader of profiles 1 and 2. The second also holds a `uorc` binary to its column: `uorc verify` exits 0 for a profile 1 archive and 4, with one diagnostic and no output, for everything else. Both fail if a class of vectors is missing.
