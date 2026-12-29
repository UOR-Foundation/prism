# Migration history: uor-matmul

[`uor-matmul/`](../uor-matmul) is the repository
[uor-matmul](https://github.com/The-UOR-Foundation-Archive/uor-matmul), folded
in at its `main`, `e29563588544e9f76c6c3df0dc4fc7f760b2226b`. The source
repository is archived. The files here keep every ref of it recoverable from
this repository alone, with the original commit ids.

| File | What it is |
| --- | --- |
| `uor-matmul.bundle` | A complete Git bundle of the source repository: all 76 refs, 216 commits. 8,640,735 bytes. |
| `uor-matmul.refs` | The 76 refs, one per line, each with the commit it names. |
| `uor-matmul.md` | This file. |

SHA-256 of `uor-matmul.bundle`:
`4917881df52aeb2afc99427674b12331456ded3b43881cf57ce23aefc0c6ab2f`

## What is kept, and where

The source repository had 76 refs when it was captured on 2026-12-22: 33
branches, 1 tag (`v0.1.0`, lightweight) and the heads of 42 pull requests
(`refs/pull/<number>/head`). They reach 216 commits: 196 on `main` and 20 on
other refs. 17 of the 76 refs name commits that are not on `main`.

- **The folder.** The fold is commit
  `481f70827efded0fe794532a6e64360447a19488`. At that commit `uor-matmul/` is
  the tree of source `main`, byte for byte (712 files, tree
  `e35b27bfaabb212d2a2faaf9fa21394dcd410509`). One later commit here,
  `2215803`, renamed identifiers in 25 files of four crates under
  `uor-matmul/crates/` (`uor-matmul-validate`, `uor-matmul-gemm`,
  `uor-matmul-kernels`, `uor-matmul-executor`). That was the only change to
  the folder between the fold and the commit that added these files.
- **This repository's own history** holds the 196 commits of source `main`,
  but as copies with different commit ids. The second parent of the fold is
  `41316f6b632329475b10be194abe5e07c77b4f18`, not `e29563588544`. Each copy
  has the same tree, author, committer, dates and message as its original and
  differs in one thing: the `gpgsig` header (the commit signature) is gone.
  39 of the 196 originals are signed, the first commit among them, so every
  id on the line differs. No original commit id of the source is reachable
  from `main` here.
- **The bundle** holds the originals: all 216 commits under their own ids,
  signatures included, and all 76 refs. It is a complete bundle. It does not
  build on this repository's history, so it restores on its own.

Keep the tag out of this repository's own tag namespace. `v0.1.0` already
names a Prism release here, and a pushed `v*` tag starts the Prism release
workflow. Do not fetch the bundle into a clone of this repository; restore it
into a separate repository, as below.

Issues, pull request discussion, the `v0.1.0` release entry and workflow runs
are not Git objects and are not in the bundle. They stay readable in the
archived source repository.

## Check and restore

Run in bash from the root of a full clone of this repository (not a shallow
one).

```sh
echo "4917881df52aeb2afc99427674b12331456ded3b43881cf57ce23aefc0c6ab2f  migration-history/uor-matmul.bundle" | sha256sum -c -
git bundle verify migration-history/uor-matmul.bundle
git init --bare uor-matmul.git
git -C uor-matmul.git fetch ../migration-history/uor-matmul.bundle '+refs/*:refs/*'
git -C uor-matmul.git symbolic-ref HEAD refs/heads/main
git -C uor-matmul.git fsck --full
git -C uor-matmul.git for-each-ref --format='%(objectname) %(refname)' | diff - migration-history/uor-matmul.refs
test "$(git -C uor-matmul.git rev-parse 'refs/heads/main^{tree}')" = "$(git rev-parse 481f70827efded0fe794532a6e64360447a19488:uor-matmul)" && echo "fold tree is source main"
git -C uor-matmul.git log --format='%T %at %ct %ae %s' refs/heads/main | diff - <(git log --format='%T %at %ct %ae %s' 41316f6b632329475b10be194abe5e07c77b4f18)
```

What to expect:

1. `sha256sum` prints `migration-history/uor-matmul.bundle: OK`.
2. `git bundle verify` says the bundle records a complete history.
3. `git fsck --full` reports no error.
4. The first `diff` prints nothing: every ref was restored to the commit the
   manifest names.
5. The `test` line prints `fold tree is source main`.
6. The last `diff` prints nothing: the 196 commits of `main` in this
   repository match the originals one for one in tree, dates, author address
   and subject.

`uor-matmul.git` is then a full copy of the source repository's Git content.
