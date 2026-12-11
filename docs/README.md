# `docs/`

Holds C4 diagrams, illustrations, and other static assets that the
crate-level rustdoc references. The rustdoc surface itself is the
operational C4 view of the system — see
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
- [Workspace manifest](../Cargo.toml): implementation package boundaries.
- [Repository verification](../VERIFICATION.md): actual existing CI and local
  checks.
- [Repository governance](../GOVERNANCE.md): applicable authority and change
  control.
- [Maintainer directory](../MAINTAINERS.md): recorded ownership routing and
  evidence, not new appointments.
