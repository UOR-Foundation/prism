# Repository instructions

## Project scope and technical authority

Typed content-addressing library with format-specific canonicalization, Rust/C/WASM and other bindings. The normative architecture and conformance sources retain their technical authority; do not infer arbitrary semantic equivalence or product guarantees.

Read [ARCHITECTURE.md](ARCHITECTURE.md), [CONFORMANCE.md](CONFORMANCE.md), [STANDARDS.md](STANDARDS.md), [VERIFICATION.md](VERIFICATION.md), and [RELEASING.md](RELEASING.md) as applicable. Preserve the complete `just vv` acceptance and existing release requirements; common governance does not substitute for product verification.

Read the accepted [governance](GOVERNANCE.md), [security](SECURITY.md),
[architecture index](ARCHITECTURE_INDEX.md) and [verification](VERIFICATION.md)
at the actual repository root before governed work. Apply the
[Foundation Framework](https://github.com/UOR-Foundation/.github/blob/main/governance/GOVERNANCE.md)
and repository-specific accepted requirements. Nested product instructions
may add applicable technical detail, not waive higher-authority controls.

## Choose the supported governance access path

Qortara Logic is the preferred automation integration, not a product runtime
dependency or a prerequisite for reading and applying repository policy.

- Connected host: discover available Qortara tools; if desired, consult the
  [canonical plugin](https://github.com/MythologIQ-Labs-LLC/qortara-logic-plugin)
  and [connection guide](https://github.com/MythologIQ-Labs-LLC/qortara-logic-plugin/blob/main/CONNECT.md).
  Install or authenticate only with operator authorization. The canonical
  hosted endpoint is `https://api.qortara.com/mcp`. Actually invoke
  `qortara_capabilities`, then use the available Orient/Govern/Deliver/Assure
  workflows as applicable. A visible tool or installed skill is not proof of
  native execution, authorization or compliance.
- Qualified native host: use the installed, authorized Qortara CLI and actual
  supported repository-document, architecture-index and lifecycle checks.
  Verify version, repository identity, revision and results. Do not invent
  an installation command or write journals manually.
- Portable host or human: use the accepted repository documents, issue/PR
  decisions, Git, actual relevant checks and authenticated provider evidence.
  No plugin, account, external governance service or Qortara CLI is required
  to read, plan and perform otherwise authorized ordinary work under available
  accepted policy. If required Foundation policy is not accessible and is not
  already available in an accepted local record, do not guess its contents. A
  specifically mandatory native or hosted capability must be supplied by an authorized
  host or CI path; do not substitute a manual PASS.

## Common work procedure

1. Orient: identify the actual repository, base/head, authorized scope,
   accepted authority and applicable requirements. Classify the issue or PR
   using accepted work metadata; record unknowns.
2. Plan: identify affected files, risks, required approvals, relevant checks
   and completion evidence. Preserve existing stricter accepted controls.
3. Implement: make only scoped authorized changes. Update affected
   architecture and verification records with the change.
4. Assure: run applicable checks, including meaningful failure controls
   where required. Verify results against the actual revision and trusted
   check producer. Failed, missing, stale or unexpectedly skipped required
   work blocks admission. Labels cannot waive checks.
5. Record: report change, evidence, exceptions, blockers and actual delivery
   state in the existing authorized issue/PR or repository records. Do not
   claim merge, publication or deployment without readback.

Do not grant yourself approvals, infer authority from copied files or a tool
verdict, bypass required controls, disclose secrets, or manually fabricate
Qortara ledger or Shadow Genome records. Missing authority or unavailable
mandatory capability blocks the affected operation, not unrelated work that
is explicitly permitted by accepted policy. Surface conflicts to the
accountable owner.

## Portable execution details

When no plugin or native Qortara is available, use these steps directly.
Do not install a substitute engine or contact a service without authorization.

- Read the actual repository instructions and accepted authority records
  before editing. Verify the repository identity and current branch/revision
  with your host; for Git, `git rev-parse --show-toplevel`,
  `git rev-parse HEAD` and `git status --short` are useful read-only checks.
  Identify the accepted base using trusted repository/provider evidence,
  not an assumed branch name or an untrusted issue statement.
- Record intended scope and work classification in the actual issue/PR.
  Inspect the exact change and its affected dependencies; distinguish
  ordinary work from policy, ownership, security and release changes.
  If authority or a mandatory verifier is absent, record the affected hold.
- Run the commands in the accepted verification map. Record the actual
  execution and trusted provider check identity when applicable, including
  missing/failed/skipped outcomes. Review the diff and rebind evidence
  after any material change. Use the PR evidence template; never write
  substitute Qortara ledger entries.
- If policy requires a Qortara-produced result, use an authorized qualified
  operator or CI path for that result. The portable path does not grant a
  waiver. Do not request credentials, bypass protection, or mislabel an
  unavailable result as passing.

The local hygiene workflow is not the source of policy or permission.
A modified workflow cannot approve its own weakening. Check its accepted
source, actual required status and applicable reviewer authority before
protected admission.
