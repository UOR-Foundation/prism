# CK-14 transport comparison

Run from the Prism root with Python 3.11+ and the standalone [UORC 0.6.0 CLI](https://github.com/UOR-Foundation/compression/releases/tag/v0.6.0).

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
