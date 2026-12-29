# Migration history

This page covers `compression`. The history kept for `uor-matmul` is described in
[uor-matmul.md](uor-matmul.md).

[`compression/`](../compression) is
[UOR-Foundation/compression](https://github.com/The-UOR-Foundation-Archive/compression)
(UORC, now archived read-only in The-UOR-Foundation-Archive) folded in at its `main`,
`bb4d8334cf946201bef6a00bfe4d5624ae8e510e`, as it stood on 2026-12-22. The
files here keep every other ref of that repository recoverable from this one.

## What is kept, and where

The source repository had 242 refs: 111 branches, 7 tags and the heads of 124
pull requests (`refs/pull/<number>/head`), 1,782 commits in all.
`compression.refs` lists each ref with the object it names. GitHub's synthetic
`refs/pull/<number>/merge` refs are not included.

- The 81 commits of `main` are in this repository's own history: the fold is a
  merge whose second parent is `bb4d8334cf94`. `git log bb4d8334cf94` shows
  them, and `compression/` at the fold commit is that commit's tree, byte for
  byte (487 files).
- `compression.bundle` holds the other 1,701 commits and 239 of the refs,
  including the annotated release tags `v0.1.0` to `v0.6.0`. It is a thin
  bundle: it builds on commits of `main`, so it is restored on top of this
  repository's history and not on its own.
- Three refs name commits of `main` and so are not in the bundle. They are
  restored from `compression.refs`: `refs/heads/main`,
  `refs/heads/copilot/uorc-implementation-prismpm-lexlean` and the lightweight
  tag `refs/tags/corpora`.
- SHA-256 of `compression.bundle`:
  `60576ef0557680a87b8759996e73416f88bcbebab6c0f8d2220b95ad8226b9c2`
  (26,595,823 bytes).

The tags are kept out of this repository's own tag namespace on purpose.
`v0.1.0` to `v0.4.0` already name Prism releases here, and a pushed `v*` tag
starts the Prism release workflow. Restore them into a separate repository, as
below.
Releases cut from this repository use `uorc-v<version>` tags instead; see
[`compression/RELEASING.md`](../compression/RELEASING.md).

Issues, pull request discussion, releases and their assets, and workflow runs
are not Git objects and are not in the bundle. They stay readable in the source
repository.

## Check and restore

Run from the root of a full clone of this repository (not a shallow one).

```sh
sha256sum migration-history/compression.bundle
git init --bare compression.git
git -C compression.git fetch "$(pwd)" bb4d8334cf946201bef6a00bfe4d5624ae8e510e:refs/heads/main
git -C compression.git bundle verify ../migration-history/compression.bundle
git -C compression.git fetch ../migration-history/compression.bundle '+refs/*:refs/*'
git -C compression.git update-ref refs/heads/copilot/uorc-implementation-prismpm-lexlean f9b1f17ce890c860c251b38be88e8e9f4c2e4e70
git -C compression.git update-ref refs/tags/corpora 5aeeb04c01730fdd1ec93383c1d25c493f4722d0
git -C compression.git fsck --full
git -C compression.git for-each-ref --format='%(objectname) %(refname)' | sort -k2 | diff - migration-history/compression.refs
```

The last command prints nothing when every ref was restored.
