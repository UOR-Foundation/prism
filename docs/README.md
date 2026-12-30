# `docs/`

Holds static assets: at present one cover image, `cover.png`. The rustdoc
surface is the operational C4 view of the system — see
[`AGENTS.md` § 5.2](../AGENTS.md#52-module-hierarchy--wiki-components).

The architecture spec is normative at the
[UOR-Framework wiki](https://github.com/UOR-Foundation/UOR-Framework/wiki).
Anything here is illustrative only; the wiki is the source of truth.


## Repository architecture register

The authoritative specification remains the UOR-Framework wiki. The following
entrypoints identify existing implementation and assurance surfaces; this
register does not duplicate or amend the normative specification.

- [Repository definition](../AGENTS.md): component hierarchy and technical
  constraints; architecture changes follow the existing wiki process.
- [Workspace manifest](../Cargo.toml): implementation package boundaries of
  the root workspace. `uor-addr/`, `uor-matmul/` and `compression/` have their
  own.
- [Repository verification](../VERIFICATION.md): actual existing CI and local
  checks.
- [Repository governance](../GOVERNANCE.md): applicable authority and change
  control.
- [Maintainer directory](../MAINTAINERS.md): recorded ownership routing and
  evidence, not new appointments.

## Repository implementation boundaries

- [Repository architecture and source boundaries](architecture/repository-boundaries.md).

## Embedded architecture registers

These are existing component entrypoints and retain their own local verification scope. They do not inherit root qualification.

- [compression/ARCHITECTURE_INDEX.md](../compression/ARCHITECTURE_INDEX.md)
- [uor-addr/ARCHITECTURE_INDEX.md](../uor-addr/ARCHITECTURE_INDEX.md)
- [uor-matmul/ARCHITECTURE_INDEX.md](../uor-matmul/ARCHITECTURE_INDEX.md)
