//! The uor-jcs-nfc 1.1 conformance corpus through
//! [`uor_addr::json::jcs_nfc`], from raw bytes.
//!
//! Rows are the replayable vectors of
//! `profiles/uor-jcs-nfc/conformance/uor-jcs-nfc-vectors-v0.1-rc5.json` in
//! UOR-Foundation/uor-framework (Apache-2.0), SHA-256
//! `63b2bc42f69058731475372f3d1a97fc01862692c6900a036861a155c0e95e1b`.
//! The three `leaf_oracle` rows are number-formatter inputs, not
//! documents, and are not here. Expected digests and codes are the
//! corpus's own; nothing in this file was produced by this crate.
//!
//! `admit-fail-json-01` and `-02` (`01`, `+1`) may be reported as
//! `E_JSON` or `E_NUM_TOKEN` (SPEC §3.8). This implementation reports
//! `E_JSON`, as the reference does.

use uor_addr::json::jcs_nfc::{address, admit, canonicalize, Failure, Refusal};

enum Expect {
    /// Admitted; the corpus pins no digest for the row.
    Admit,
    /// Admitted with this label.
    Digest(&'static str),
    /// Refused with this code.
    Refuse(&'static str),
}

const CORPUS: &[(&str, &[u8], Expect)] = &[
    ("admit-ok-01", b"{\"n\":0}", Expect::Admit),
    ("admit-ok-02", b"{\"n\":-0}", Expect::Admit),
    ("admit-ok-03", b"{\"n\":9007199254740991}", Expect::Admit),
    ("admit-ok-04", b"{\"n\":-9007199254740991}", Expect::Admit),
    ("admit-ok-05", b"{\"n\":-1}", Expect::Admit),
    ("admit-ok-06", b"{\"a\":1,\"b\":2}", Expect::Admit),
    ("admit-ok-07", b"{\"A\xcc\x8a\":1}", Expect::Admit),
    (
        "admit-ok-08",
        b"{\"a\":null,\"b\":[],\"c\":{},\"d\":\"\"}",
        Expect::Admit,
    ),
    ("admit-ok-09", b"{\"a\":1}   ", Expect::Admit),
    (
        "admit-ok-10",
        b"{\"o\":{\"z\":0,\"a\":[true,null,\"x\"]}}",
        Expect::Admit,
    ),
    ("admit-ok-11", b"{\"a\":\"\\ud83d\\ude00\"}", Expect::Admit),
    ("admit-ok-12", b"{\"\\ud83d\\ude00\":1}", Expect::Admit),
    ("admit-ok-13", b" \x09\x0d\x0a{\"a\":1}", Expect::Admit),
    ("admit-ok-14", b"1", Expect::Admit),
    ("admit-ok-15", b"\"x\"", Expect::Admit),
    ("admit-ok-16", b"[1,true,null]", Expect::Admit),
    (
        "admit-fail-num-01",
        b"{\"n\":1.5}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-num-02",
        b"{\"n\":1.0}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-num-03",
        b"{\"n\":1e0}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-num-04",
        b"{\"n\":1.00}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-num-05",
        b"{\"n\":10e-1}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-num-06",
        b"{\"n\":1E2}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-num-07",
        b"{\"n\":1e30}",
        Expect::Refuse("E_NUM_TOKEN"),
    ),
    (
        "admit-fail-rng-01",
        b"{\"n\":9007199254740992}",
        Expect::Refuse("E_NUM_RANGE"),
    ),
    (
        "admit-fail-rng-02",
        b"{\"n\":-9007199254740992}",
        Expect::Refuse("E_NUM_RANGE"),
    ),
    (
        "admit-fail-json-01",
        b"{\"n\":01}",
        Expect::Refuse("E_JSON"),
    ),
    (
        "admit-fail-json-02",
        b"{\"n\":+1}",
        Expect::Refuse("E_JSON"),
    ),
    ("admit-fail-json-03", b"{\"a\":1,", Expect::Refuse("E_JSON")),
    (
        "admit-fail-str-01",
        b"{\"a\":1,\"a\":2}",
        Expect::Refuse("E_DUP_NAME"),
    ),
    (
        "admit-fail-str-02",
        b"{\"a\":1,\"\\u0061\":2}",
        Expect::Refuse("E_DUP_NAME"),
    ),
    (
        "admit-fail-str-02b",
        b"{\"x\":{\"a\":1,\"\\u0061\":2}}",
        Expect::Refuse("E_DUP_NAME"),
    ),
    (
        "admit-fail-str-03",
        b"{\"a\":1}{}",
        Expect::Refuse("E_TRAILING"),
    ),
    (
        "admit-fail-str-04",
        b"{\"a\":1}x",
        Expect::Refuse("E_TRAILING"),
    ),
    (
        "admit-fail-str-07",
        b"{\"a\":\"\\ud800\"}",
        Expect::Refuse("E_SURROGATE"),
    ),
    (
        "admit-fail-str-08",
        b"{\"\\ud800\":1}",
        Expect::Refuse("E_SURROGATE"),
    ),
    (
        "admit-fail-str-09",
        b"{\"a\":[\"x\",\"\\udc00\"]}",
        Expect::Refuse("E_SURROGATE"),
    ),
    (
        "admit-fail-str-10",
        b"{\"n\":NaN}",
        Expect::Refuse("E_CONSTANT"),
    ),
    (
        "admit-fail-str-11",
        b"{\"n\":Infinity}",
        Expect::Refuse("E_CONSTANT"),
    ),
    (
        "admit-fail-str-12",
        b"{\"n\":-Infinity}",
        Expect::Refuse("E_CONSTANT"),
    ),
    (
        "admit-fail-str-05",
        b"\xef\xbb\xbf{\"a\":1}",
        Expect::Refuse("E_BOM"),
    ),
    (
        "admit-fail-str-06",
        b"{\"a\":\"\xed\xa0\x80\"}",
        Expect::Refuse("E_UTF8"),
    ),
    (
        "uor-jcs-nfc-kat-01",
        b"{\"b\":2,\"a\":1}",
        Expect::Digest("sha256:43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"),
    ),
    (
        "uor-jcs-nfc-kat-02",
        b"{\"Cafe\xcc\x81\":1}",
        Expect::Digest("sha256:8e11dc346f1baa43c60bd58c82600158e0158ef5fccb16215b764931eb6a8914"),
    ),
    (
        "uor-jcs-nfc-kat-03",
        b"{\"Caf\xc3\xa9\":1}",
        Expect::Digest("sha256:8e11dc346f1baa43c60bd58c82600158e0158ef5fccb16215b764931eb6a8914"),
    ),
    (
        "uor-jcs-nfc-kat-04",
        b"{\"k\":\"Cafe\xcc\x81\"}",
        Expect::Digest("sha256:002087e0ee128f362c87f1bfc1ece4ee094ec60b21a3799dd651e3d8544a5ea8"),
    ),
    (
        "uor-jcs-nfc-kat-04b",
        b"{\"k\":\"Caf\xc3\xa9\"}",
        Expect::Digest("sha256:002087e0ee128f362c87f1bfc1ece4ee094ec60b21a3799dd651e3d8544a5ea8"),
    ),
    (
        "uor-jcs-nfc-kat-05",
        b"{\"cafe\xcc\x81\":1,\"caff\":2}",
        Expect::Digest("sha256:850b986adabc26a12d3c0e7571099d5ed2b903251793bc0219a4cd9e6bfe916a"),
    ),
    (
        "uor-jcs-nfc-kat-08",
        b"{\"a\":null,\"b\":[],\"c\":{},\"d\":\"\"}",
        Expect::Digest("sha256:25742d8c3c8b8d69c03074d4a2925e9063bf8db71522b5bd46a3587159b9e9d4"),
    ),
    (
        "uor-jcs-nfc-kat-10",
        b"{\"o\":{\"z\":0,\"a\":[true,null,\"x\"]}}",
        Expect::Digest("sha256:0e2780bfe13df43c710ac7e5814e9d9f3ca8f97f11ea3858d6d902adb1c1d6be"),
    ),
    (
        "uor-jcs-nfc-kat-11",
        b"{\"n\":-0}",
        Expect::Digest("sha256:f3013f933b9fb80ab6d995e7ad9da36f683837ba1d81e950c943d40111eac2f0"),
    ),
    (
        "uor-jcs-nfc-kat-12",
        b"{\"n\":0}",
        Expect::Digest("sha256:f3013f933b9fb80ab6d995e7ad9da36f683837ba1d81e950c943d40111eac2f0"),
    ),
    (
        "uor-jcs-nfc-kat-09",
        b"{\"n\":9007199254740991}",
        Expect::Admit,
    ),
    (
        "uor-jcs-nfc-fail-03",
        b"{\"A\\u030A\":1,\"\\u00C5\":2}",
        Expect::Refuse("E_NFC_COLLISION"),
    ),
    (
        "uor-jcs-nfc-kat-06",
        b"{\"\\ud83d\\ude00\":1,\"\\uff00\":2}",
        Expect::Digest("sha256:6dc365617ce85847b89a0303d89d1ab8c9967ffaa3909584c9cef6fb901cb6eb"),
    ),
    (
        "uor-jcs-nfc-kat-07",
        b"{\"k\":\"a\\tb\\nc\\u001bd\"}",
        Expect::Digest("sha256:392d1e6881ff8feb62b38da208ae5fc5e160db33bfd99d9f8f942c221c0221ae"),
    ),
    (
        "uor-jcs-nfc-kat-13",
        b"{\"k\":\"caf\\u00e9 \\u00e5\"}",
        Expect::Digest("sha256:0080200c97045179176b02d58ee93bfea64242ad0b497c4fc6daf16ebef4b1dd"),
    ),
];

#[test]
fn corpus_row_count() {
    assert_eq!(CORPUS.len(), 56);
}

#[test]
fn every_corpus_row_holds_from_raw_bytes() {
    for (id, raw, expect) in CORPUS {
        let got = address(raw);
        match (expect, got) {
            (Expect::Admit, Ok(_)) => {}
            (Expect::Digest(want), Ok(outcome)) => {
                assert_eq!(outcome.address.as_bytes(), want.as_bytes(), "{id}");
            }
            (Expect::Refuse(want), Err(Failure::Refused(refusal))) => {
                assert_eq!(refusal.code(), *want, "{id}");
            }
            (_, other) => panic!("{id}: unexpected {:?}", other.map(|o| o.address)),
        }
    }
}

/// The lexical rule of §3.5: a value test would admit these.
#[test]
fn integral_valued_float_tokens_are_refused() {
    for token in ["1.0", "1e0", "1.00", "10e-1", "1E2", "1e30"] {
        let document = format!("{{\"n\":{token}}}");
        assert_eq!(
            admit(document.as_bytes()),
            Err(Failure::Refused(Refusal::NumToken)),
            "{token}"
        );
        // The RFC 8785 entry point still admits the same bytes.
        assert!(uor_addr::json::address_sha256(document.as_bytes()).is_ok());
    }
}

/// An admitted document gets the label the SHA-256 axis gives it.
#[test]
fn admitted_documents_share_the_sha256_axis_label() {
    for (id, raw, expect) in CORPUS {
        if matches!(expect, Expect::Refuse(_)) {
            continue;
        }
        let strict = address(raw).unwrap_or_else(|_| panic!("{id}"));
        let plain = uor_addr::json::address_sha256(raw).unwrap_or_else(|_| panic!("{id}"));
        assert_eq!(strict.address.as_bytes(), plain.address.as_bytes(), "{id}");
    }
}

/// Nesting beyond the depth bound is a limit, not a refusal (§3.10).
#[test]
fn depth_limit_is_not_a_refusal() {
    let deep = ["[".repeat(5000), "1".into(), "]".repeat(5000)].concat();
    assert_eq!(canonicalize(deep.as_bytes()), Err(Failure::ResourceLimit));
    let shallow = ["[".repeat(100), "1".into(), "]".repeat(100)].concat();
    assert!(canonicalize(shallow.as_bytes()).is_ok());
}
