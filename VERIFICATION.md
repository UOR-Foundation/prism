# Repository verification

The existing [repository definition](AGENTS.md) establishes the Prism
technical and verification obligations. This map names the actual
[CI workflow](.github/workflows/ci.yml) and [local recipes](justfile);
it adds no substitute or reduced product acceptance path.

| Existing check | Local entrypoint |
| --- | --- |
| cargo fmt | `just fmt-check` |
| cargo clippy | `just clippy` |
| cargo test | `just test` |
| no_std build | `just no-std` |
| cargo doc | `just doc` |
| wiki-link-check | `just lint-wiki` |
| cargo deny | `just deny` |

These checks cover the root workspace only. The folded components keep their
own maps: [uor-addr](uor-addr/VERIFICATION.md),
[uor-matmul](uor-matmul/VERIFICATION.md) and
[compression](compression/UORC-VERIFICATION.md).

Retain the existing release requirements and independently verify the actual
required provider check contexts. Record the exact tested revision, execution
results and applicable acceptance authority. Do not claim native Qortara
execution, product qualification, or merge admission from file presence.
