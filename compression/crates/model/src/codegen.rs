//! Generated projections of the UORC LexLean authority graph.
//!
//! The committed TOML and Markdown files are reviewable outputs. `xtask
//! check-model` regenerates them in memory and rejects drift, so none can become
//! a second source for project semantics or claim truth.

use core::fmt::Write as _;

use crate::authority::AuthorityGraph;
use crate::Model;

/// Generated conformance register.
pub const CONFORMANCE_PATH: &str = "CONFORMANCE.md";
/// Generated project README.
pub const README_PATH: &str = "README.md";
/// Generated project verification summary.
pub const PROJECT_VERIFICATION_PATH: &str = "UORC-VERIFICATION.md";
/// Generated ID projection.
pub const IDS_PATH: &str = "model/ids.toml";
/// Generated authority projection.
pub const AUTHORITIES_PATH: &str = "model/authorities.toml";
/// Generated honesty-ledger projection.
pub const LEDGER_PATH: &str = "model/ledger.toml";

/// Render every committed projection of the LexLean graph.
#[must_use]
pub fn render_all(graph: &AuthorityGraph) -> Vec<(String, String)> {
    let model = graph.model();
    let mut out = vec![
        (IDS_PATH.to_string(), render_ids(&model)),
        (AUTHORITIES_PATH.to_string(), render_authorities(&model)),
        (LEDGER_PATH.to_string(), render_ledger(&model)),
        (
            "model/varint.toml".to_string(),
            format!(
                "# @generated from the UORC LexLean varint graph; do not edit.\n{}",
                toml::to_string_pretty(&graph.varint).expect("serializable varint contract")
            ),
        ),
        ("UORC-VARINT.md".to_string(), render_varint(graph)),
        (
            "model/claim-policy.toml".to_string(),
            format!(
                "# @generated from src/Uorc/Claims.lex.tex; do not edit.\n{}",
                toml::to_string_pretty(&model.claim_policy).expect("serializable claim policy")
            ),
        ),
        (CONFORMANCE_PATH.to_string(), render_conformance(&model)),
        (README_PATH.to_string(), render_readme(graph)),
        (
            PROJECT_VERIFICATION_PATH.to_string(),
            render_project_verification(graph),
        ),
    ];
    out.extend(render_feature_suites(graph));
    out.push((crate::page::PAGE_PATH.to_string(), graph.page.render()));
    out
}

fn render_varint(graph: &AuthorityGraph) -> String {
    let mut out = String::from(
        "<!-- @generated from the UORC LexLean authority graph. -->\n# UORC ULEB128 contract\n\n",
    );
    for (name, text) in &graph.varint.contract {
        let _ = writeln!(out, "## {name}\n\n{text}\n");
    }
    let _ = writeln!(
        out,
        "## Typed failures\n\n| Variant | Meaning | Negative family |\n| --- | --- | --- |"
    );
    for row in &graph.varint.failure {
        let _ = writeln!(
            out,
            "| `{}` | {} | `{}` |",
            row["variant"], row["meaning"], row["negativeFamily"]
        );
    }
    let _ = writeln!(out, "\n## General kernel roots\n");
    for name in &graph.varint.theorem {
        let _ = writeln!(out, "- `{name}`");
    }
    let _ = writeln!(
        out,
        "\n{} closed vector theorems are inventoried in `model/varint.toml`.",
        graph.varint.vector.len()
    );
    out
}

fn render_feature_suites(graph: &AuthorityGraph) -> Vec<(String, String)> {
    let mut suites = graph
        .scenarios
        .iter()
        .map(|scenario| scenario.suite.as_str())
        .collect::<Vec<_>>();
    suites.sort_unstable();
    suites.dedup();

    suites
        .into_iter()
        .map(|suite| {
            let mut out = String::new();
            let _ = writeln!(
                out,
                "# @generated from src/Uorc/Registry.lex.tex by `cargo xtask check-model --write`."
            );
            let _ = writeln!(out, "Feature: {suite}");
            for scenario in graph.scenarios.iter().filter(|row| row.suite == suite) {
                let _ = writeln!(out);
                let _ = writeln!(out, "  @{} @{}", scenario.id, scenario.level);
                let _ = writeln!(out, "  Scenario: {}", scenario.statement);
                let _ = writeln!(out, "    Given {}", scenario.given);
                let _ = writeln!(out, "    When {}", scenario.when);
                let _ = writeln!(out, "    Then {}", scenario.then);
            }
            (format!("features/suites/{suite}.feature"), out)
        })
        .collect()
}

/// Render `model/ids.toml`.
#[must_use]
pub fn render_ids(model: &Model) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# @generated from src/Uorc/Registry.lex.tex by `cargo xtask check-model --write`."
    );
    let _ = writeln!(
        out,
        "# Do not edit: the LexLean graph is the project authority."
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "spec = \"template/1\"");
    for row in &model.ids.id {
        let _ = writeln!(out);
        let _ = writeln!(out, "[[id]]");
        let _ = writeln!(out, "id = {}", quoted(&row.id));
        let _ = writeln!(out, "level = {}", quoted(row.level.as_str()));
        let _ = writeln!(out, "suite = {}", quoted(&row.suite));
        let _ = writeln!(out, "statement = {}", quoted(&row.statement));
    }
    out
}

/// Render `model/authorities.toml`.
#[must_use]
pub fn render_authorities(model: &Model) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# @generated from the UORC LexLean authority graph by `cargo xtask check-model --write`."
    );
    let _ = writeln!(
        out,
        "# Do not edit: this is the generated authority projection for the current LexLean authority slice."
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "spec = \"template/1\"");
    if model.authorities.authority.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "authority = []");
        return out;
    }
    for row in &model.authorities.authority {
        let _ = writeln!(out);
        let _ = writeln!(out, "[[authority]]");
        let _ = writeln!(out, "id = {}", quoted(&row.id));
        let _ = writeln!(out, "name = {}", quoted(&row.name));
        let _ = writeln!(out, "citation = {}", quoted(&row.citation));
        let _ = writeln!(out, "checksum = {}", quoted(&row.checksum));
        if !row.checksum_reason.is_empty() {
            let _ = writeln!(out, "checksum_reason = {}", quoted(&row.checksum_reason));
        }
        let _ = writeln!(out, "statement = {}", quoted(&row.statement));
        if !row.realized_by.is_empty() {
            let values = row
                .realized_by
                .iter()
                .map(|value| quoted(value))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "realized_by = [{values}]");
        }
    }
    out
}

/// Render `model/ledger.toml`.
#[must_use]
pub fn render_ledger(model: &Model) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# @generated from the UORC LexLean authority graph by `cargo xtask check-model --write`."
    );
    let _ = writeln!(
        out,
        "# Do not edit: this is the generated claim-disposition projection for the current LexLean authority slice."
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "spec = \"template/1\"");
    if model.ledger.claim.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(out, "claim = []");
        return out;
    }
    for row in &model.ledger.claim {
        let _ = writeln!(out);
        let _ = writeln!(out, "[[claim]]");
        let _ = writeln!(out, "id = {}", quoted(&row.id));
        let _ = writeln!(out, "level = {}", quoted(row.level.as_str()));
        let _ = writeln!(out, "statement = {}", quoted(&row.statement));
        let _ = writeln!(out, "evidence_kind = {}", quoted(&row.evidence_kind));
        let _ = writeln!(
            out,
            "research_disposition = {}",
            quoted(&row.research_disposition)
        );
        if let Some(feature) = &row.feature {
            let _ = writeln!(out, "feature = {}", quoted(feature));
        }
        if let Some(authority) = &row.authority {
            let _ = writeln!(out, "authority = {}", quoted(authority));
        }
        if let Some(sample_size) = row.sample_size {
            let _ = writeln!(out, "sample_size = {sample_size}");
        }
        if let Some(seed) = row.seed {
            let _ = writeln!(out, "seed = {seed}");
        }
    }
    out
}

/// Render `CONFORMANCE.md` from the generated model projection.
#[must_use]
pub fn render_conformance(model: &Model) -> String {
    let mut out = String::new();
    let w = &mut out;
    let _ = writeln!(
        w,
        "<!-- @generated from src/Uorc/Registry.lex.tex by `cargo xtask check-model --write`. -->"
    );
    let _ = writeln!(
        w,
        "<!-- Do not edit. R1: the LexLean graph is the project authority. -->"
    );
    let _ = writeln!(w);
    let _ = writeln!(w, "# CONFORMANCE");
    let _ = writeln!(w);
    let _ = writeln!(
        w,
        "Every registered ID has one generated projection here, one scenario, and"
    );
    let _ = writeln!(
        w,
        "at least one executed test whose name ends in the normalized ID."
    );
    let _ = writeln!(w);
    let _ = writeln!(w, "The three honesty levels (R2):");
    let _ = writeln!(w);
    let _ = writeln!(w, "| Level | Meaning |");
    let _ = writeln!(w, "| --- | --- |");
    let _ = writeln!(
        w,
        "| `some-true` | A fact reproduced from an authority. **Not established here.** |"
    );
    let _ = writeln!(
        w,
        "| `build` | Constructed here and validated against its oracle. Evidence, not a proof. |"
    );
    let _ = writeln!(w, "| `open` | Measured and reported. **Never asserted.** |");

    let mut suites: Vec<&str> = model.ids.id.iter().map(|r| r.suite.as_str()).collect();
    suites.sort_unstable();
    suites.dedup();

    for suite in suites {
        let rows: Vec<_> = model.ids.id.iter().filter(|r| r.suite == suite).collect();
        if rows.is_empty() {
            continue;
        }
        let _ = writeln!(w);
        let _ = writeln!(w, "## {suite}");
        let _ = writeln!(w);
        let _ = writeln!(w, "| ID | Level | Statement |");
        let _ = writeln!(w, "| --- | --- | --- |");
        for row in rows {
            let statement = markdown_cell(&row.statement);
            let _ = writeln!(
                w,
                "| `{}` | `{}` | {} |",
                row.id,
                row.level.as_str(),
                statement
            );
        }
    }

    let _ = writeln!(w);
    let _ = writeln!(w, "## Cited authorities");
    let _ = writeln!(w);
    let _ = writeln!(w, "| Authority | Citation | Evidence here |");
    let _ = writeln!(w, "| --- | --- | --- |");
    for row in &model.authorities.authority {
        let realized = if row.realized_by.is_empty() {
            "--".to_string()
        } else {
            row.realized_by
                .iter()
                .map(|id| format!("`{id}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(
            w,
            "| `{}` | {} | {realized} |",
            row.id,
            markdown_cell(&row.citation)
        );
    }

    let _ = writeln!(w);
    let _ = writeln!(w, "## Registered claim dispositions");
    let _ = writeln!(w);
    let _ = writeln!(
        w,
        "| ID | Level | Evidence class | Research disposition | Claim |"
    );
    let _ = writeln!(w, "| --- | --- | --- | --- | --- |");
    for row in &model.ledger.claim {
        let _ = writeln!(
            w,
            "| `{}` | `{}` | `{}` | `{}` | {} |",
            row.id,
            row.level.as_str(),
            row.evidence_kind,
            row.research_disposition,
            markdown_cell(&row.statement)
        );
    }

    out
}

/// Render the repository README from the charter.
#[must_use]
pub fn render_readme(graph: &AuthorityGraph) -> String {
    let c = &graph.charter;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<!-- @generated from src/Uorc/Specification.lex.tex and src/Uorc/Registry.lex.tex. -->"
    );
    let _ = writeln!(
        out,
        "<!-- Regenerate with `just model-write`; do not edit by hand. -->"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "<picture>");
    let _ = writeln!(
        out,
        r#"  <source srcset="assets/readme-banner.webp" type="image/webp">"#
    );
    let _ = writeln!(
        out,
        r#"  <img src="assets/readme-banner.png" alt="UORC compression project banner">"#
    );
    let _ = writeln!(out, "</picture>");
    let _ = writeln!(out);
    let _ = writeln!(out, "# {}", c.product_name);
    let _ = writeln!(out);
    let _ = writeln!(out, "Storing and moving large files costs space and time. A lossless compressor reduces the representation while letting you recover every original byte.");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.purpose);
    let _ = writeln!(out);
    let _ = writeln!(out, "[Try in your browser](https://uor-foundation.github.io/compression/) · [Native releases](https://github.com/UOR-Foundation/compression/releases) · [How compression works](docs/compression-guide.md)");
    let _ = writeln!(out);
    let _ = writeln!(out, "[Quick start](#quick-start) · [Compression scheme](#compression-scheme) · [Status](#current-status) · [Authority](#authority) · [Scope](#scope) · [Claim boundaries](#claim-boundaries) · [Evidence classification](#evidence-classification)");
    let _ = writeln!(out, "[Research dispositions](#current-research-dispositions) · [Dependency boundaries](#evidence-and-dependency-boundaries) · [Research position](#research-position) · [Repository evidence](#repository-evidence)");
    let _ = writeln!(out);
    let _ = writeln!(out, "## Quick start");
    let _ = writeln!(out);
    let _ = writeln!(out, "Open the [browser client](https://uor-foundation.github.io/compression/) or choose a compatible native archive from [GitHub Releases](https://github.com/UOR-Foundation/compression/releases). See the [compression guide](docs/compression-guide.md#try-the-compressor) for installation context and verification steps.");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "With `uorc` available on your PATH, use a small file in a fresh scratch directory:"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "```sh");
    let _ = writeln!(out, "uorc compress input.txt -o input.uorc");
    let _ = writeln!(out, "uorc verify input.uorc input.txt");
    let _ = writeln!(out, "uorc decompress input.uorc -o restored.txt");
    let _ = writeln!(out, "```");
    let _ = writeln!(out);
    let _ = writeln!(out, "A successful verification checks the archive against the original file. The restored file can then be compared byte for byte. This example demonstrates reconstruction, not a promised compression ratio.");
    let _ = writeln!(out);
    let _ = writeln!(out, "## Compression scheme");
    let _ = writeln!(out);
    let _ = writeln!(out, "The client partitions input into frames, evaluates applicable coding strategies and chooses a representation using archive size and decode work. The context-mixing codec learns from the input as it encodes; reference frames can represent repeated data, and optional bounded program search considers additional reconstruction programs. A raw representation remains an alternative when coding would increase archive size.");
    let _ = writeln!(out);
    let _ = writeln!(out, "Start with the [compression guide](docs/compression-guide.md) for the encoder-to-decoder journey, executable archives, streaming, integrity and benchmark limitations. It links directly to the [native client](crates/uorc/src/lib.rs), [strategy portfolio](crates/uorc/src/portfolio.rs), [context-mixing codec](crates/uorc/src/ncm.rs) and [formal client model](client/src/Uorc/Client.lex.tex). The guide explains these sources without replacing their authority.");
    let _ = writeln!(out);
    let _ = writeln!(out, "## Current status");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.implementation_status);
    let _ = writeln!(out);
    let _ = writeln!(out, "## Authority");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.authority_source);
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.precedence);
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.source_ownership);
    let _ = writeln!(out);
    let _ = writeln!(out, "## Scope");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.scope);
    let _ = writeln!(out);
    let _ = writeln!(out, "### Non-scope");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", c.non_scope);

    render_claim_table(&mut out, graph);
    render_dispositions(&mut out, graph);
    let _ = writeln!(out, "\nThe source-owned bounded ULEB128 codec, errors, and proof inventory are projected in [UORC-VARINT.md](UORC-VARINT.md).\n");
    render_evidence_table(&mut out, graph);

    let r = &graph.research_position;
    let _ = writeln!(out);
    let _ = writeln!(out, "## Research position");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", r.prior_art);
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", r.hypothesis);
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", r.novelty_status);
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", r.performance_status);

    let _ = writeln!(out);
    let _ = writeln!(out, "## Repository evidence");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- [CONFORMANCE.md](CONFORMANCE.md) is the generated claim projection."
    );
    let _ = writeln!(
        out,
        "- [UORC-VERIFICATION.md](UORC-VERIFICATION.md) is the generated project verification summary."
    );
    let _ = writeln!(
        out,
        "- [AGENTS.md](AGENTS.md), [TEMPLATE-CONTRACT.md](TEMPLATE-CONTRACT.md), and [VERIFICATION.md](VERIFICATION.md) are inherited repository policy."
    );
    let _ = writeln!(
        out,
        "- `just vv` is the complete repository acceptance gate; targeted commands are subsets only."
    );

    let _ = writeln!(out, "- [LexLean](https://github.com/UOR-Foundation/lexlean) and [PrismPM](https://github.com/UOR-Foundation/prismpm) maintain the upstream compiler and SDK tooling. See the project locks for the exact selected revisions.");
    let _ = writeln!(out, "- License: [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), as declared in the workspace manifest.");

    out
}

/// Render a project-specific verification summary without modifying the
/// template-owned universal `VERIFICATION.md`.
#[must_use]
pub fn render_project_verification(graph: &AuthorityGraph) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "<!-- @generated from src/Uorc/Specification.lex.tex and src/Uorc/Registry.lex.tex. -->"
    );
    let _ = writeln!(
        out,
        "<!-- Regenerate with `just model-write`; do not edit by hand. -->"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "# UORC verification summary");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "This project-owned summary states evidence boundaries from the LexLean"
    );
    let _ = writeln!(
        out,
        "authority graph. It does not replace the template-owned `VERIFICATION.md`."
    );

    let _ = writeln!(out);
    let _ = writeln!(out, "## Current status");
    let _ = writeln!(out);
    let _ = writeln!(out, "{}", graph.charter.implementation_status);

    render_claim_table(&mut out, graph);
    render_dispositions(&mut out, graph);
    let _ = writeln!(out, "\nThe source-owned bounded ULEB128 codec, errors, and proof inventory are projected in [UORC-VARINT.md](UORC-VARINT.md).\n");
    render_evidence_table(&mut out, graph);

    let _ = writeln!(out);
    let _ = writeln!(out, "## Source and projection checks");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- `lexlean lock --check` binds the authority project to the exact compiler semantics and workspace inputs."
    );
    let _ = writeln!(
        out,
        "- `lexlean fmt --check --all` requires the authority source to be canonical before it is projected."
    );
    let _ = writeln!(
        out,
        "- `lexlean check --all` requires the locked LexLean compiler to accept every authority module before repository projection checks run."
    );
    let _ = writeln!(
        out,
        "- `cargo xtask check-model` mechanically projects the exact closed semantic-data payload from that canonical source and rejects stale generated projections; this is a projection check, not a claim that the current LexLean CLI exports its semantic snapshot."
    );
    let _ = writeln!(
        out,
        "- `cargo xtask audit-source-authority` rejects a second handwritten UORC specification or BCP-14 semantic rule in project prose."
    );
    let _ = writeln!(
        out,
        "- `just bdd` reconciles every registered ID with its scenario, honesty level, and executed test root."
    );
    let _ = writeln!(
        out,
        "- `just vv` remains the only complete implementation-acceptance boundary."
    );

    out
}

fn render_dispositions(out: &mut String, graph: &AuthorityGraph) {
    let _ = writeln!(out, "\n## Evidence classification\n");
    let _ = writeln!(out, "{}\n", graph.claim_policy.summary);
    let _ = writeln!(out, "| Evidence | Supported claim | Level | Research disposition | Implementation evidence eligible |\n| --- | --- | --- | --- | --- |");
    for row in &graph.claim_policy.evidence {
        let _ = writeln!(
            out,
            "| `{}` | `{}` | `{}` | `{}` | {} |",
            row.kind, row.claim, row.level, row.disposition, row.implementation_evidence
        );
    }
    let _ = writeln!(out, "\n## Current research dispositions\n");
    for row in &graph.claim_policy.open_claim {
        let _ = writeln!(
            out,
            "- `{}`: `{}`; evidence `{}`; honesty level `{}`.",
            row.id, row.disposition, row.evidence, row.level
        );
    }
}

fn render_claim_table(out: &mut String, graph: &AuthorityGraph) {
    let c = &graph.claim_boundaries;
    let _ = writeln!(out);
    let _ = writeln!(out, "## Claim boundaries");
    let _ = writeln!(out);
    let _ = writeln!(out, "| Claim | Meaning |");
    let _ = writeln!(out, "| --- | --- |");
    let rows = [
        ("Implementation acceptance", &c.implementation_acceptance),
        ("Losslessness", &c.losslessness),
        ("Scoped minimum certification", &c.scoped_minimum),
        ("Benchmark improvement", &c.benchmark_improvement),
        ("External record acceptance", &c.external_record_acceptance),
    ];
    for (name, value) in rows {
        let _ = writeln!(out, "| {name} | {} |", markdown_cell(value));
    }
}

fn render_evidence_table(out: &mut String, graph: &AuthorityGraph) {
    let e = &graph.evidence_boundaries;
    let _ = writeln!(out);
    let _ = writeln!(out, "## Evidence and dependency boundaries");
    let _ = writeln!(out);
    let _ = writeln!(out, "| Class | Boundary |");
    let _ = writeln!(out, "| --- | --- |");
    let rows = [
        ("Production dependencies", &e.production_dependencies),
        ("Validation authorities", &e.validation_authorities),
        ("Authority bindings", &e.authority_bindings),
        ("Measurements", &e.measurements),
        ("Open research claims", &e.open_research_claims),
    ];
    for (name, value) in rows {
        let _ = writeln!(out, "| {name} | {} |", markdown_cell(value));
    }
}

fn quoted(value: &str) -> String {
    serde_json::to_string(value).expect("serializing a Rust string cannot fail")
}

fn markdown_cell(value: &str) -> String {
    value.replace('\n', " ").replace('|', "\\|")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AuthorityGraph, Level};

    #[test]
    fn conformance_uc_hon_02() {
        let graph = AuthorityGraph::load(&crate::repo_root()).expect("authority graph loads");
        assert_eq!(graph.ledger.claim.len(), graph.ids.id.len());
        for id in ["UC-PERF-01", "UC-REC-01"] {
            let mut model = graph.model();
            model
                .ids
                .id
                .iter_mut()
                .find(|row| row.id == id)
                .unwrap()
                .level = Level::Build;
            assert!(model.check().is_err(), "promoted {id} was accepted");
        }
    }

    #[test]
    fn generated_readme_navigation_and_asset_are_consistent() {
        let graph = AuthorityGraph::load(&crate::repo_root()).expect("authority graph loads");
        let readme = render_readme(&graph);
        assert!(readme.starts_with("<!-- @generated from"));
        assert!(readme.contains(r#"srcset="assets/readme-banner.webp""#));
        assert!(readme.contains(r#"src="assets/readme-banner.png""#));
        assert!(!readme.contains("readme-banner-PLACEHOLDER"));
        assert!(!readme.contains("project branding has not been approved"));
        for asset in ["assets/readme-banner.webp", "assets/readme-banner.png"] {
            assert!(crate::repo_root().join(asset).is_file(), "missing {asset}");
        }
        assert!(!readme.contains(".svg"));
        assert!(readme.contains(&format!("# {}", graph.charter.product_name)));
        assert!(readme.contains("](docs/compression-guide.md)"));
        assert!(crate::repo_root()
            .join("docs/compression-guide.md")
            .is_file());
        for (label, heading) in [
            ("#quick-start", "## Quick start"),
            ("#compression-scheme", "## Compression scheme"),
            ("#current-status", "## Current status"),
            ("#authority", "## Authority"),
            ("#scope", "## Scope"),
            ("#claim-boundaries", "## Claim boundaries"),
            ("#evidence-classification", "## Evidence classification"),
            (
                "#current-research-dispositions",
                "## Current research dispositions",
            ),
            (
                "#evidence-and-dependency-boundaries",
                "## Evidence and dependency boundaries",
            ),
            ("#research-position", "## Research position"),
            ("#repository-evidence", "## Repository evidence"),
        ] {
            assert!(
                readme.contains(&format!("]({label})")),
                "missing navigation target {label}"
            );
            assert!(readme.contains(heading), "missing section {heading}");
        }
    }

    #[test]
    fn generated_projections_are_exact_uc_chr_01() {
        let root = crate::repo_root();
        let graph = AuthorityGraph::load(&root).expect("authority graph loads");
        for (path, expected) in render_all(&graph) {
            let actual = std::fs::read_to_string(root.join(&path))
                .unwrap_or_else(|error| panic!("reading {path}: {error}"));
            assert_eq!(actual, expected, "{path} is not the LexLean projection");
        }
    }

    #[test]
    fn performance_claim_is_open_uc_perf_01() {
        let graph = AuthorityGraph::load(&crate::repo_root()).expect("authority graph loads");
        let row = graph
            .ids
            .get("UC-PERF-01")
            .expect("performance claim is registered");
        assert_eq!(row.level, Level::Open);
    }

    #[test]
    fn record_claim_is_open_uc_rec_01() {
        let graph = AuthorityGraph::load(&crate::repo_root()).expect("authority graph loads");
        let row = graph
            .ids
            .get("UC-REC-01")
            .expect("record claim is registered");
        assert_eq!(row.level, Level::Open);
    }
}
