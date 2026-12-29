<!-- uorc:non-authoritative -->
# Releasing from Prism

This is a procedure note. It says how a release of this component is cut now
that the component lives in `compression/` of
[UOR-Foundation/prism](https://github.com/UOR-Foundation/prism). It defines
nothing about the codec or its claims: those stay in the LexLean graph under
`src/Uorc`.

## What stays where

| What | Where | State |
|---|---|---|
| Releases `v0.1.0` to `v0.6.0` and their assets | [The-UOR-Foundation-Archive/compression releases](https://github.com/The-UOR-Foundation-Archive/compression/releases) | Kept as published. That repository is the read-only source this folder came from. |
| The `corpora` pre-release (the Canterbury and Silesia archives) | the same page | Kept. `scripts/corpora.mjs` reads it first and falls back to the corpus hosts and the Internet Archive. |
| The hosted browser client | <https://the-uor-foundation-archive.github.io/compression/> (the old address <https://uor-foundation.github.io/compression/> redirects there) | Stays at `v0.6.0`. A read-only repository deploys no new site. |
| Releases after `v0.6.0` | [UOR-Foundation/prism releases](https://github.com/UOR-Foundation/prism/releases), tagged `uorc-v<version>` | Cut by the procedure below. |

## Tag names

Prism's own releases are tagged `v<version>`. A pushed tag that matches `v*`
starts Prism's release workflow, which publishes the Prism crates to crates.io,
and `v0.1.0` to `v0.4.0` already name Prism releases. So this component has a
tag namespace of its own.

- A release of this component is tagged `uorc-v<version>`, where `<version>` is
  `[workspace.package] version` in `compression/Cargo.toml`. The name does not
  match `v*`, and no workflow in this repository starts when it is pushed.
- The source repository's tags `v0.1.0` to `v0.6.0` and `corpora` are never
  pushed to this repository. They are kept in
  `migration-history/compression.bundle`, and `migration-history/README.md`
  restores them into a separate repository.
- Versions 0.1.0 to 0.6.0 are not released a second time. The release workflow
  refuses them, so the first release cut here is `uorc-v0.7.0` or above.

The commits the old tags named are in this repository's history, because the
fold kept the history of the source repository's `main`:

| Old tag | Commit |
|---|---|
| `v0.1.0` | `994cd0deeb0ca9284ba64a7a3abecc36a6a8e41b` |
| `v0.2.0` | `3ba0dc4eebf3df37c6ee542c027e62ded9608157` |
| `v0.3.0` | `a4e2222371194b80f7b817922e44c148a9024efa` |
| `v0.4.0` | `fc151ec9bea775659ac0689072b66269e0713874` |
| `v0.5.0` and `corpora` | `5aeeb04c01730fdd1ec93383c1d25c493f4722d0` |
| `v0.6.0` | `e713d1c1bb2669a3b4fa85f57e93702dde4eb6da` |

In those commits the component is the repository root, not `compression/`.

## No registry publication

Every package of this workspace is `publish = false`. A release is a set of
GitHub release assets and nothing else: no crate goes to crates.io and no
package goes to npm. The release workflow checks the `publish = false` line of
each manifest before it builds, and it has no publication step.

## Cutting a release

Two workflows at the root of this repository do the work, and both start by
hand only: `.github/workflows/uorc-gate.yml` and
`.github/workflows/uorc-release.yml`. While either file is absent from `main`,
no release can be cut from this repository.

1. Raise `[workspace.package] version` in `compression/Cargo.toml` through a
   pull request to `main`, with everything `just vv` asks of a version change.
2. Run the gate on `main` once the change is merged and note the run id. The
   gate takes the commit it is started on, so start it before anything else
   lands on `main`, and read the gated commit from the run summary.

   ```sh
   gh workflow run uorc-gate.yml -R UOR-Foundation/prism --ref main
   ```

   The gate checks `compression/` out as a repository root of its own, because
   the Justfile, the factory and the template check all take the repository
   root to be the component. It then runs the legs of
   `.github/workflows/bootstrap.yml`, with the same recipes, inside the PrismPM
   SDK image that `prismpm.lock` pins by digest, and the browser acceptance of
   the page.
3. Rehearse. This builds and packages everything and publishes nothing.

   ```sh
   gh workflow run uorc-release.yml -R UOR-Foundation/prism --ref main \
     -f gate_run=<run id> -f mode=rehearsal
   ```

4. Tag the gated commit and publish from the tag.

   ```sh
   git tag -a uorc-v<version> <commit> -m "uorc v<version>"
   git push origin uorc-v<version>
   gh workflow run uorc-release.yml -R UOR-Foundation/prism --ref uorc-v<version> \
     -f gate_run=<run id> -f mode=publish
   ```

   Pushing the tag starts nothing. Publication is refused unless the tag is
   `uorc-v<version>` for the version in `compression/Cargo.toml`, the tagged
   commit is on `main`, and the gate run passed on the same `compression/`
   tree.

The assets keep the names the source repository used, where `<v>` is
`v<version>`:

- `uorc-<v>-x86_64-unknown-linux-gnu.tar.gz` and
  `uorc-<v>-aarch64-unknown-linux-gnu.tar.gz`, each with a `.sha256` file
- `uorc-<v>-wasm.tar.gz` and `uorc-<v>-src.tar.gz`
- `uorc-<v>-bench.json`, `uorc-<v>-frontier.toml` and `uorc-<v>-model.json`
- `SHA256SUMS-wasm-src`
- `uorc-<v>-site.tar.gz` with a `.sha256` file, which is new

## What differs from a release of the source repository

- **No site is deployed.** This repository's GitHub Pages site is the Prism
  documentation. The browser client of a release is the asset
  `uorc-<v>-site.tar.gz`, the whole page with its WebAssembly module, for
  anyone who hosts it.
- **The release is not marked latest.** The latest release of this repository
  stays a Prism release.
- **Every gate leg runs.** In the source repository the factory kept receipts
  on a `factory-receipts` branch and skipped a leg whose inputs it had already
  seen pass. Here no receipt is written, so `scripts/factory.mjs route` answers
  `observe` for every leg and each one is executed.
- **One corpus is passed by directory.** `frontier.toml` names the corpus
  `uorc-v0.3.0` as `git:v0.3.0`. In this repository `v0.3.0` is a Prism
  release, so `frontier decide` cannot read that corpus from the tag and stops.
  The release workflow extracts commit
  `a4e2222371194b80f7b817922e44c148a9024efa` to a directory and passes
  `--corpus uorc-v0.3.0=<directory>`. Each member is still checked against the
  SHA-256 that `frontier.toml` pins. A run of `frontier decide` by hand in this
  repository takes the same argument.
- **Nothing is written to the `corpora` release.** The corpora job reads and
  verifies the pinned archives and does not pass `--publish`.

## Files here that look unused

`compression/.github/` and `compression/.devcontainer/` do nothing in Prism:
GitHub reads workflows, Dependabot configuration and dev containers from the
repository root only. They stay, byte for byte, because the gate reads them.
`xtask audit-bootstrap` and `prismpm template check` read
`.github/workflows/bootstrap.yml`, `.github/workflows/prismpm.yml`,
`.github/workflows/template-update.yml` and `.github/dependabot.yml`, and
`template.lock` binds the bytes of `.devcontainer/devcontainer.json`,
`.github/workflows/bootstrap.yml`, `AGENTS.md`, `VERIFICATION.md`,
`prismpm.lock` and `template-contract.json`. Removing or editing one of them
fails `just template-check`.

## An outside branch the gate depends on

`lexlean.pin.json` pins LexLean at revision
`c06c769c044335a3e87d5d1ac96ee255687f493b`, the head of the LexLean branch
`claude/export-parallel-store-2`. That revision is not on LexLean's `main`.
The gate installs LexLean from it, so the branch has to stay in the LexLean
repository until the pin moves to a revision that is on `main`.
