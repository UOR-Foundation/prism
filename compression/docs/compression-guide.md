<!-- uorc:non-authoritative -->
# How compression works

UORC (Universal Object Reference Compression) is a lossless compression system for byte streams and collections of files. Its compressed representation describes how to reconstruct the input, using raw data, executable decoder graphs and references to shared content. This guide is an explanatory reading map, not a specification or an additional source of behavior. The [LexLean model](../src/Uorc/Specification.lex.tex) remains the semantic authority.

## Contents

- [Try the compressor](#try-the-compressor)
- [From input to archive](#from-input-to-archive)
- [Inside the context-mixing codec](#inside-the-context-mixing-codec)
- [Executable archives and bounded search](#executable-archives-and-bounded-search)
- [Streaming, repeated content and integrity](#streaming-repeated-content-and-integrity)
- [What the evidence establishes](#what-the-evidence-establishes)
- [Source reading map](#source-reading-map)
- [Related repositories and source ownership](#related-repositories-and-source-ownership)

## Try the compressor

The [browser client](https://uor-foundation.github.io/compression/) is a starting point for exploring compression without installing the native client. Its current deployment and reader journey have not been independently exercised for this guide.

The [published releases](https://github.com/UOR-Foundation/compression/releases) provide native Linux x86-64 and AArch64 archives (observed for v0.6.0), along with checksum files. Select an archive for your platform, verify its published checksum, extract it and make its `uorc` executable available on your shell's PATH. Other native binary platforms are not established by those release assets.

In a fresh scratch directory on a POSIX shell, a small round trip is:

```sh
printf 'compression example\ncompression example\n' > input.txt
uorc compress input.txt -o input.uorc
uorc inspect input.uorc
uorc verify input.uorc input.txt
uorc decompress input.uorc -o restored.txt
cmp input.txt restored.txt
```

Expected result: the archive verifies against the original, each command exits successfully, and `cmp` emits no differences. A very small input may be larger after archive framing; the demonstration establishes reconstruction rather than a compression ratio. These commands are grounded in the [CLI implementation](../crates/uorc/src/bin/uorc.rs) and [round-trip tests](../crates/uorc/tests/cli.rs); the example has not been executed for this guide.

## From input to archive

The following is a conceptual map of the client implementation, not an exhaustive statement of all scheduling paths.

```mermaid
flowchart TD
    A[Input bytes or ordered objects] --> B[Partition into frames]
    B --> C[Evaluate applicable coding strategies]
    B --> R[Find repeated content and reference candidates]
    C --> D[Compare archive sizes and decode work]
    R --> D
    S[Optional bounded program search] --> D
    D --> E[Serialize selected archive frames]
    E --> F[Decode and verify reconstruction]
```

The [client library](../crates/uorc/src/lib.rs) describes frames, epochs and streaming. The [portfolio implementation](../crates/uorc/src/portfolio.rs) describes a strategy as a transform, a context-mixing model profile and an optional named model state. Its schedule evaluates applicable strategies and compares complete archive sizes, using decode steps as a tie-breaker. The raw alternative avoids choosing an inferior coded representation. Frame and history decisions also account for the declared decode host's resources.

The [x86 filter](../crates/uorc/src/x86.rs) provides a reversible transform for executable branch instructions. The [engine](../crates/engine/src/lib.rs) evaluates candidate portfolio decisions; the shipped weights are data rather than a change to the decoding rules.

## Inside the context-mixing codec

The native [NCM codec](../crates/uorc/src/ncm.rs) describes adaptive prediction at the bit level. Different contexts estimate the next bit using information such as preceding bytes, words, learned record structure and matches in earlier data. Integer neural mixers combine context predictions; bounded adaptive updates change the model as it sees data. Probability maps refine the resulting prediction. A binary arithmetic coder converts those probabilities into a compact payload.

The decoder recreates the corresponding prediction process as it reads the coded bits. The codec sources, rather than this explanation, define the exact profiles, numeric arithmetic, initial states and update order.

For the model-level definitions, read [NcmEncode](../client/src/Uorc/Codec/NcmEncode.lex.tex), [NcmDecode](../client/src/Uorc/Codec/NcmDecode.lex.tex), [Table](../client/src/Uorc/Codec/Table.lex.tex) and [Neuromorphic](../src/Uorc/Neuromorphic.lex.tex). The older ULZ decoder remains part of the [native library](../crates/uorc/src/ulz.rs); this is distinct from claiming that the current default encoder uses ULZ for every input.

## Executable archives and bounded search

The formal [frame model](../src/Uorc/Wire/Frame.lex.tex) distinguishes raw bodies from program bodies, and self-contained scope from conditional scope. A linked archive can identify a decoder basis by identity and carry a program that applies a decoder to its payload, instead of repeating the complete decoder kernel in every frame.

The optional `--steps N` compression argument introduces a bounded program search. The [search engine](../src/Uorc/Search/Engine.lex.tex), [synthesis model](../src/Uorc/Search/Synthesis.lex.tex), [archive trials](../src/Uorc/Search/ArchiveTrial.lex.tex) and [certification model](../src/Uorc/Search/Certification.lex.tex) are the starting points for that path.

The research question is whether typed reconstruction programs, shared parameters, state evolution and residuals can improve lossless compression when representation costs are accounted for. A bounded search is not an unrestricted shortest-program solver. A scoped minimum certificate applies only to its declared universe and objective.

## Streaming, repeated content and integrity

A stream contains self-delimiting archives. Earlier frames can supply history within an epoch; repeated content can also be represented through reference frames. The [chunking implementation](../crates/uorc/src/chunk.rs), [frame implementation](../crates/uorc/src/frame.rs) and [client library](../crates/uorc/src/lib.rs) provide the implementation details. A directory archive represents ordered file objects and a manifest; the CLI skips symbolic links and special files rather than treating them as ordinary file data.

The [native archive module](../crates/uorc/src/archive.rs) explains the wire header, lengths, linked basis and SHA-256 chain seal. The [formal integrity model](../src/Uorc/Integrity/BoundedChain.lex.tex) describes the chain. The [CLI](../crates/uorc/src/bin/uorc.rs) distinguishes inspection of headers and seals from verification that decodes data and optionally compares it with an original. Integrity checking is not encryption or a claim of authenticated origin.

## What the evidence establishes

The [v0.6.0 release](https://github.com/UOR-Foundation/compression/releases/tag/v0.6.0) publishes named corpus results, comparator results and remaining performance distances. It reports an unmet comparator target against zpaq on Silesia. This is measured evidence for that release and accounting scope, not a universal compression superiority claim.

The [conformance register](../CONFORMANCE.md) and [verification summary](../UORC-VERIFICATION.md) provide the claim, proof and acceptance boundaries. They are complementary to the algorithm sources, not substitutes for an explanation of the codec. Current source inspection, successful round trips, formal theorems and published benchmark evidence establish different things. None alone establishes external record acceptance.

## Source reading map

| Reader question | Starting point |
| --- | --- |
| How do I use the client? | [CLI](../crates/uorc/src/bin/uorc.rs), [CLI tests](../crates/uorc/tests/cli.rs) |
| How do frames and history fit together? | [Client library](../crates/uorc/src/lib.rs), [formal client](../client/src/Uorc/Client.lex.tex) |
| How is a strategy selected? | [Portfolio](../crates/uorc/src/portfolio.rs), [engine](../src/Uorc/Engine.lex.tex) |
| How does bit-level prediction work? | [NCM](../crates/uorc/src/ncm.rs), [formal encoder](../client/src/Uorc/Codec/NcmEncode.lex.tex), [formal decoder](../client/src/Uorc/Codec/NcmDecode.lex.tex) |
| What is actually serialized? | [Archive](../crates/uorc/src/archive.rs), [frame model](../src/Uorc/Wire/Frame.lex.tex), [frame parser](../src/Uorc/Wire/FrameParse.lex.tex), [varint](../UORC-VARINT.md) |
| What does program search do? | [Search engine](../src/Uorc/Search/Engine.lex.tex), [synthesis](../src/Uorc/Search/Synthesis.lex.tex), [certification](../src/Uorc/Search/Certification.lex.tex) |
| What is proved and what is measured? | [Claim authority](../src/Uorc/Claims.lex.tex), [performance model](../src/Uorc/Performance.lex.tex), [conformance](../CONFORMANCE.md), [verification](../UORC-VERIFICATION.md), [releases](https://github.com/UOR-Foundation/compression/releases) |

## Related repositories and source ownership

Keep the compression algorithm, archive layout and product behavior in this repository's LexLean sources. For details maintained upstream, consult their canonical repositories:

| Upstream project | Where to look |
| --- | --- |
| [LexLean](https://github.com/UOR-Foundation/lexlean) | Language, compiler, production export and verification machinery |
| [PrismPM](https://github.com/UOR-Foundation/prismpm) | SDK, project template, packaging and execution contracts |

The compression repository's [compiler pin](../lexlean.pin.json), [language lock](../lexlean.lock) and [SDK lock](../prismpm.lock) identify the versions relevant to this checkout. Upstream default branches may move independently; follow the pinned revisions when reproducing a specific release or proof. These links describe tooling dependencies, not additional compression specifications.

This explanatory guide was prepared against source revision `f3587217f2a6ee41ee096a0573f18f38221957a8`. For exact current behavior, consult the linked authority and implementation at the revision being evaluated.
