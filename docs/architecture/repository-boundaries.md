# Prism implementation boundaries

Status: implemented

Source inventory observed at `2356c191761b9c56f251cf71bab1cd48341a1087`. This status describes existing source boundaries, not a new design approval, claim of correctness or qualification.

The wiki remains normative. The workspace manifests establish crate composition; the root verification map separates root tests from folded components. A link to a crate cannot qualify its numerical, crypto or performance claims.

| Boundary | Existing owning source |
| --- | --- |
| Normative specification | [AGENTS.md](../../AGENTS.md) |
| Workspace and crate boundaries | [Cargo.toml](../../Cargo.toml) |
| Core implementation | [crates/uor-prism](../../crates/uor-prism) |
| Numeric, tensor and cryptographic packages | [crates](../../crates) |
| Root qualification | [VERIFICATION.md](../../VERIFICATION.md) |
| Folded address, matrix and compression projects | [uor-addr/ARCHITECTURE_INDEX.md](../../uor-addr/ARCHITECTURE_INDEX.md), [uor-matmul/ARCHITECTURE_INDEX.md](../../uor-matmul/ARCHITECTURE_INDEX.md), [compression/ARCHITECTURE_INDEX.md](../../compression/ARCHITECTURE_INDEX.md) |

Follow the existing [verification map](../../VERIFICATION.md) and [repository governance](../../GOVERNANCE.md). Record exact-revision tests separately; this page does not change product gates.
