//! RFC 8785 JCS conformance suite for the JSON realization.
//!
//! Pins [`uor_addr::json::canonicalize`] against the JSON
//! Canonicalization Scheme published as IETF RFC 8785
//! (<https://datatracker.ietf.org/doc/rfc8785/>): the §3.2 normative
//! rules, with number serialization per §3.2.2.3 (ECMA-262).
//!
//! The suite organizes vectors by RFC section:
//!
//! - §3.2.1 (whitespace: none emitted between tokens)
//! - §3.2.2.1 (literal serialization: true / false / null)
//! - §3.2.2.2 (string serialization, including the control-character
//!   escape table)
//! - §3.2.2.3 (ECMA-262 number-to-string)
//! - §3.2.3 (object property sorting by UTF-16 code units, applied
//!   recursively; array element order is preserved)
//! - §3.2.4 (UTF-8 output)
//! - Unicode NFC composition (UAX #15) applied to all strings. This is
//!   a uor-addr addition: RFC 8785 §3.1 itself preserves strings as is.
//!
//! ## Conformance reading
//!
//! RFC 8785 §3.2's canonical-form output is the byte sequence the
//! `canonicalize` function emits. Each fixture below is a normative
//! `(raw_input, expected_canonical_bytes)` pair.

use uor_addr::json::{address, address_sha256, canonicalize};

/// Canonical-form fixtures pinned against the rules in RFC 8785 §3.2.
/// Vectors are grouped by the RFC 8785 section they exercise.
const JCS_FIXTURES: &[(&[u8], &[u8])] = &[
    // ── §3.2.2.1 — JSON literals ─────────────────────────────────────
    (b"null", b"null"),
    (b"true", b"true"),
    (b"false", b"false"),
    // ── §3.2.3 — object property sorting (UTF-16 code unit order) ────
    // RFC 8785 §3.2.3 sorts property names as arrays of UTF-16 code
    // units. For ASCII keys this is equivalent to byte-lexicographic
    // ordering.
    (br#"{"b":1,"a":2}"#, br#"{"a":2,"b":1}"#),
    (br#"{"c":3,"a":1,"b":2}"#, br#"{"a":1,"b":2,"c":3}"#),
    // Empty object passes through unchanged.
    (b"{}", b"{}"),
    // Nested object — every level sorted.
    (
        br#"{"z":{"b":1,"a":2},"a":{"d":1,"c":2}}"#,
        br#"{"a":{"c":2,"d":1},"z":{"a":2,"b":1}}"#,
    ),
    // A key starting in U+E000..U+FFFF sorts after an astral-plane key:
    // UTF-16 writes U+1D400 as the surrogate pair D835 DC00, and
    // 0xD835 < 0xFF11, even though U+FF11 < U+1D400 as code points.
    (
        "{\"\u{FF11}\":1,\"\u{1D400}\":2}".as_bytes(),
        "{\"\u{1D400}\":2,\"\u{FF11}\":1}".as_bytes(),
    ),
    (
        "{\"o\":{\"\u{FF11}\":1,\"\u{1D400}\":2}}".as_bytes(),
        "{\"o\":{\"\u{1D400}\":2,\"\u{FF11}\":1}}".as_bytes(),
    ),
    // UOR-JCS-NFC kat-06: U+1F600 (D83D DE00) sorts before U+FF00.
    (
        "{\"\u{1F600}\":1,\"\u{FF00}\":2}".as_bytes(),
        "{\"\u{1F600}\":1,\"\u{FF00}\":2}".as_bytes(),
    ),
    // Private use U+E000 sorts after U+1F600 (D83D DE00).
    (
        "{\"\u{E000}\":1,\"\u{1F600}\":2}".as_bytes(),
        "{\"\u{1F600}\":2,\"\u{E000}\":1}".as_bytes(),
    ),
    // ── §3.2.3 — arrays preserve declaration order ───────────────────
    (b"[]", b"[]"),
    (b"[1,2,3]", b"[1,2,3]"),
    // Whitespace stripped.
    (b"[ 1, 2 , 3 ]", b"[1,2,3]"),
    // Heterogeneous element types.
    (
        b"[null,true,false,42,\"x\",[],{}]",
        b"[null,true,false,42,\"x\",[],{}]",
    ),
    // ── §3.2.2.2 — string serialization ──────────────────────────────
    // Empty string.
    (b"\"\"", b"\"\""),
    // ASCII content passes through unescaped.
    (b"\"hello\"", b"\"hello\""),
    // Quote and backslash require escaping.
    (br#""he said \"hi\"""#, br#""he said \"hi\"""#),
    // ── §3.2.2.3 — ECMA-262 number serialization ─────────────────────
    // Integer values.
    (b"0", b"0"),
    (b"42", b"42"),
    (b"-1", b"-1"),
    // Decimal values use the shortest round-trip digits.
    (b"1.5", b"1.5"),
    (b"-2.5", b"-2.5"),
    // Integral values carry no fraction, whatever the input spelling.
    (b"1.0", b"1"),
    (b"1e2", b"100"),
    // Both zeros serialize as `0`.
    (b"-0", b"0"),
    // Exponent form above 1e21 and below 1e-6, with an explicit sign.
    (b"1e30", b"1e+30"),
    (b"1e-7", b"1e-7"),
    // ── Top-level types ──────────────────────────────────────────────
    // RFC 8259 §2 allows any JSON value at the top level.
    (b"\"a string\"", b"\"a string\""),
];

#[test]
fn jcs_rfc8785_section_3_2_canonicalization_rules() {
    for (raw, expected) in JCS_FIXTURES {
        let canonical = canonicalize(raw).unwrap_or_else(|_| panic!("canonicalize {raw:?}"));
        assert_eq!(
            canonical,
            *expected,
            "RFC 8785 §3.2 conformance failed for {} (expected {}, got {})",
            core::str::from_utf8(raw).unwrap_or("<binary>"),
            core::str::from_utf8(expected).unwrap_or("<binary>"),
            core::str::from_utf8(&canonical).unwrap_or("<binary>"),
        );
    }
}

/// Object members come out in the order of a reference sort over the
/// keys' UTF-16 encodings, across ASCII, Latin-1, the top of the BMP
/// below the surrogates, private use, full-width forms, the replacement
/// character, astral keys, shared prefixes and the empty key.
#[test]
fn object_members_follow_reference_utf16_sort() {
    let keys = [
        "\u{1F600}",
        "\u{FFFD}",
        "a\u{1D400}",
        "z",
        "",
        "\u{E000}",
        "\u{D7FF}",
        "a\u{FF11}",
        "\u{1D400}",
        "a",
        "\u{FF11}",
        "\u{E9}",
    ];
    let mut raw = String::from("{");
    for (i, k) in keys.iter().enumerate() {
        if i > 0 {
            raw.push(',');
        }
        raw.push_str(&format!("\"{k}\":{i}"));
    }
    raw.push('}');

    let mut sorted: Vec<(usize, &str)> = keys.iter().copied().enumerate().collect();
    sorted.sort_by(|a, b| a.1.encode_utf16().cmp(b.1.encode_utf16()));
    let mut expected = String::from("{");
    for (n, (i, k)) in sorted.iter().enumerate() {
        if n > 0 {
            expected.push(',');
        }
        expected.push_str(&format!("\"{k}\":{i}"));
    }
    expected.push('}');

    assert_eq!(
        String::from_utf8(canonicalize(raw.as_bytes()).expect("valid")).expect("utf-8"),
        expected
    );
}

#[test]
fn jcs_rfc8785_canonicalize_is_idempotent() {
    // §3.2 — canonical form is the unique representative; idempotent
    // by construction.
    for (raw, _expected) in JCS_FIXTURES {
        let once = canonicalize(raw).expect("canonicalize");
        let twice = canonicalize(&once).expect("re-canonicalize");
        assert_eq!(once, twice, "idempotence broken for {raw:?}");
    }
}

/// UAX #15 NFC normalization is applied to all JSON strings before
/// canonicalization. RFC 8785 does not normalize (§3.1 keeps strings
/// as is); this realization applies NFC inside the typed-iso surface
/// so callers cannot accidentally hash NFD bytes.
#[test]
fn nfc_normalization_per_uax15_collapses_equivalent_strings() {
    // U+00E9 (é) ≡ U+0065 (e) + U+0301 (combining acute) under NFC.
    let composed = "{\"name\":\"caf\u{00E9}\"}".as_bytes();
    let decomposed = "{\"name\":\"cafe\u{0301}\"}".as_bytes();
    assert_eq!(
        canonicalize(composed).expect("composed"),
        canonicalize(decomposed).expect("decomposed"),
        "NFC normalization must collapse composed/decomposed forms"
    );

    // Hangul syllable U+AC00 (가) ≡ U+1100 (ᄀ) + U+1161 (ᅡ).
    let precomposed_hangul = "{\"k\":\"\u{AC00}\"}".as_bytes();
    let conjoining_jamo = "{\"k\":\"\u{1100}\u{1161}\"}".as_bytes();
    assert_eq!(
        canonicalize(precomposed_hangul).expect("precomposed"),
        canonicalize(conjoining_jamo).expect("conjoining"),
        "NFC must canonicalize Hangul-Jamo composition (UAX #15 §3)"
    );

    // U+1E9B (LATIN SMALL LETTER LONG S WITH DOT ABOVE) is one of
    // UAX #15's "singleton" mappings — under NFC it stays as the
    // composed character, NOT decomposed. We test that NFC doesn't
    // over-normalize.
    let singleton = "{\"k\":\"\u{1E9B}\"}".as_bytes();
    let canon = canonicalize(singleton).expect("singleton");
    // The canonical form contains the same singleton character.
    assert!(
        core::str::from_utf8(&canon).unwrap().contains('\u{1E9B}'),
        "UAX #15 singleton mapping must round-trip"
    );
}

/// RFC 8785 §3.2.2.2 — escape table for ASCII control characters
/// (U+0000 through U+001F) plus the canonical escapes `\b`, `\f`,
/// `\n`, `\r`, `\t`.
#[test]
fn rfc8785_section_3_2_2_2_escape_table() {
    // Newline within a string.
    let raw = "\"a\\nb\"".as_bytes(); // JSON-source: "a\nb"
    let canon = canonicalize(raw).expect("canonicalize");
    // RFC 8785 §3.2.2.2 — newline serializes as the two-char escape \n.
    assert_eq!(canon, b"\"a\\nb\"");

    // Tab.
    let raw = "\"a\\tb\"".as_bytes();
    let canon = canonicalize(raw).expect("canonicalize");
    assert_eq!(canon, b"\"a\\tb\"");

    // Backslash.
    let raw = "\"a\\\\b\"".as_bytes();
    let canon = canonicalize(raw).expect("canonicalize");
    assert_eq!(canon, b"\"a\\\\b\"");
}

/// RFC 8785 §3.2 — every well-formed JSON value produces a κ-label,
/// and two semantically-equal inputs (differing only in whitespace,
/// key order, or NFC vs NFD) produce the same κ-label.
#[test]
fn semantic_equality_yields_identical_kappa_labels() {
    // Key order — JCS §3.2.3.
    let a = address(br#"{"a":1,"b":2}"#).expect("κ-label").address;
    let b = address(br#"{"b":2,"a":1}"#).expect("κ-label").address;
    assert_eq!(a, b);

    // Whitespace — JCS §3.2.1.
    let a = address(br#"{"a":1,"b":2}"#).expect("κ-label").address;
    let b = address(br#"{  "a" :   1  , "b":2}"#)
        .expect("κ-label")
        .address;
    assert_eq!(a, b);

    // NFC — UAX #15.
    let composed = address("{\"name\":\"caf\u{00E9}\"}".as_bytes())
        .expect("κ-label")
        .address;
    let decomposed = address("{\"name\":\"cafe\u{0301}\"}".as_bytes())
        .expect("κ-label")
        .address;
    assert_eq!(composed, decomposed);

    // Array order is significant — different order, different κ-label.
    let a = address(b"[1,2,3]").expect("κ-label").address;
    let b = address(b"[3,2,1]").expect("κ-label").address;
    assert_ne!(a, b);
}

/// RFC 8259 syntactic validity is required; malformed JSON is rejected
/// at parse time with `AddressFailure::InvalidJson`.
#[test]
fn rfc8259_invalid_json_rejected() {
    use uor_addr::json::AddressFailure;
    let cases: &[&[u8]] = &[
        b"",
        b"{",
        b"}",
        b"[1,2,",
        b"{\"unterminated",
        b"truex",        // trailing junk after literal
        b"\x00\x01\x02", // arbitrary bytes
    ];
    for raw in cases {
        match address(raw) {
            Err(AddressFailure::InvalidJson) => {} // expected
            other => panic!("expected InvalidJson for {raw:?}, got {other:?}"),
        }
    }
}

/// Deeply-nested structures within the typed-input depth bound parse
/// cleanly; anything past the bound is rejected with a typed-input
/// violation (CT-B class).
#[test]
fn depth_bound_is_strict() {
    use uor_addr::json::{AddressFailure, MAX_JSON_DEPTH};

    // Well within the bound — accepted.
    let mut s = String::new();
    for _ in 0..MAX_JSON_DEPTH {
        s.push('[');
    }
    for _ in 0..MAX_JSON_DEPTH {
        s.push(']');
    }
    address(s.as_bytes()).expect("within-bound depth admits");

    // Sufficiently past the bound — rejected (depth guard remains).
    let mut s = String::new();
    for _ in 0..(MAX_JSON_DEPTH + 4) {
        s.push('[');
    }
    for _ in 0..(MAX_JSON_DEPTH + 4) {
        s.push(']');
    }
    match address(s.as_bytes()) {
        Err(AddressFailure::InvalidJson) => {}
        other => panic!("expected InvalidJson: {other:?}"),
    }
}

/// RFC 8785 Appendix B — the number serialization examples, given there
/// as IEEE 754 binary64 bit patterns with the expected ECMA-262 output.
/// The NaN and Infinity rows are left out: JSON text cannot spell them.
const APPENDIX_B_NUMBERS: &[(u64, &str)] = &[
    (0x0000_0000_0000_0000, "0"),
    (0x8000_0000_0000_0000, "0"),
    (0x0000_0000_0000_0001, "5e-324"),
    (0x8000_0000_0000_0001, "-5e-324"),
    (0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"),
    (0xffef_ffff_ffff_ffff, "-1.7976931348623157e+308"),
    (0x4340_0000_0000_0000, "9007199254740992"),
    (0xc340_0000_0000_0000, "-9007199254740992"),
    (0x4430_0000_0000_0000, "295147905179352830000"),
    (0x44b5_2d02_c7e1_4af5, "9.999999999999997e+22"),
    (0x44b5_2d02_c7e1_4af6, "1e+23"),
    (0x44b5_2d02_c7e1_4af7, "1.0000000000000001e+23"),
    (0x444b_1ae4_d6e2_ef4e, "999999999999999700000"),
    (0x444b_1ae4_d6e2_ef4f, "999999999999999900000"),
    (0x444b_1ae4_d6e2_ef50, "1e+21"),
    (0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"),
    (0x3eb0_c6f7_a0b5_ed8d, "0.000001"),
    (0x41b3_de43_5555_5553, "333333333.3333332"),
    (0x41b3_de43_5555_5554, "333333333.33333325"),
    (0x41b3_de43_5555_5555, "333333333.3333333"),
    (0x41b3_de43_5555_5556, "333333333.3333334"),
    (0x41b3_de43_5555_5557, "333333333.33333343"),
    (0xbecb_f647_612f_3696, "-0.0000033333333333333333"),
    (0x4314_3ff3_c1cb_0959, "1424953923781206.2"),
];

#[test]
fn rfc8785_appendix_b_number_serialization() {
    for &(bits, expected) in APPENDIX_B_NUMBERS {
        let value = f64::from_bits(bits);
        // The expected text denotes the same double (zero's sign aside).
        assert_eq!(expected.parse::<f64>().unwrap(), value, "{bits:016x}");
        // Feed the value spelled three ways: the expected text itself,
        // Rust's exponent form (`1e23`) and its plain form (`1e23` /
        // `9007199254740992.0`). All must canonicalize to the RFC text.
        for input in [
            expected.to_string(),
            format!("{value:e}"),
            format!("{value:?}"),
        ] {
            let canonical = canonicalize(input.as_bytes()).expect("accepted");
            assert_eq!(
                core::str::from_utf8(&canonical).unwrap(),
                expected,
                "{bits:016x} given as {input}"
            );
        }
    }
}

/// RFC 8785 §3.2.2 — the example document, with its members sorted
/// (§3.2.3).
#[test]
fn rfc8785_section_3_2_2_example() {
    let raw = br#"{
      "numbers": [333333333.33333329, 1E30, 4.50,
                  2e-3, 0.000000000000000000000000001],
      "string": "\u20ac$\u000F\u000aA'\u0042\u0022\u005c\\\"\/",
      "literals": [null, true, false]
    }"#;
    let expected = concat!(
        r#"{"literals":[null,true,false],"#,
        r#""numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],"#,
        r#""string":"€$\u000f\nA'B\"\\\\\"/"}"#,
    );
    assert_eq!(
        core::str::from_utf8(&canonicalize(raw).expect("accepted")).unwrap(),
        expected
    );
}

/// The RFC 8785 number rows of the uor-jcs-nfc RC5 corpus and of the
/// re-run on issue #20, as ECMAScript `JSON.stringify` writes them.
#[test]
fn rfc8785_numbers_match_ecmascript_on_issue_20_vectors() {
    let cases: &[(&str, &str)] = &[
        // Corpus `admit-fail-num-02` .. `-07`.
        (r#"{"n":1.0}"#, r#"{"n":1}"#),
        (r#"{"n":1e0}"#, r#"{"n":1}"#),
        (r#"{"n":1.00}"#, r#"{"n":1}"#),
        (r#"{"n":10e-1}"#, r#"{"n":1}"#),
        (r#"{"n":1E2}"#, r#"{"n":100}"#),
        (r#"{"n":1e30}"#, r#"{"n":1e+30}"#),
        // Corpus `uor-jcs-nfc-kat-11`.
        (r#"{"n":-0}"#, r#"{"n":0}"#),
        // Beyond the corpus.
        (r#"{"n":0.0}"#, r#"{"n":0}"#),
        (r#"{"n":-0.0}"#, r#"{"n":0}"#),
        (r#"{"n":-0e5}"#, r#"{"n":0}"#),
        (r#"{"n":1e16}"#, r#"{"n":10000000000000000}"#),
        (r#"{"n":1e20}"#, r#"{"n":100000000000000000000}"#),
        (r#"{"n":1e21}"#, r#"{"n":1e+21}"#),
        (r#"{"n":1000000000000000000000}"#, r#"{"n":1e+21}"#),
        (r#"{"n":1.5e300}"#, r#"{"n":1.5e+300}"#),
        (r#"{"n":0.000001}"#, r#"{"n":0.000001}"#),
        (r#"{"n":1e-6}"#, r#"{"n":0.000001}"#),
        (r#"{"n":1e-7}"#, r#"{"n":1e-7}"#),
        (r#"{"n":1e-400}"#, r#"{"n":0}"#),
        (r#"{"n":9007199254740993}"#, r#"{"n":9007199254740992}"#),
        (r#"{"n":-1.25E-10}"#, r#"{"n":-1.25e-10}"#),
        (
            r#"{"n":123456789012345678901}"#,
            r#"{"n":123456789012345680000}"#,
        ),
        // Accepted by RFC 8785 as they stand; only UOR-JCS-NFC refuses
        // them (`admit-fail-num-01`, `admit-fail-rng-01`, `-02`).
        (r#"{"n":1.5}"#, r#"{"n":1.5}"#),
        (r#"{"n":9007199254740992}"#, r#"{"n":9007199254740992}"#),
        (r#"{"n":-9007199254740992}"#, r#"{"n":-9007199254740992}"#),
    ];
    for (raw, expected) in cases {
        let canonical = canonicalize(raw.as_bytes()).expect("accepted");
        assert_eq!(
            core::str::from_utf8(&canonical).unwrap(),
            *expected,
            "input {raw}"
        );
        // The label is the label of the canonical text.
        assert_eq!(
            address_sha256(raw.as_bytes()).expect("label").address,
            address_sha256(expected.as_bytes()).expect("label").address,
            "input {raw}"
        );
    }
}

/// The SHA-256 labels the issue #20 re-run gives for the RFC 8785
/// outputs of `{"n":1.0}`, `{"n":1E2}`, `{"n":1e30}` and `{"n":-0}`.
#[test]
fn rfc8785_number_labels_match_issue_20() {
    let cases: &[(&[u8], &str, &str)] = &[
        (br#"{"n":1.0}"#, "2bfd14f4", "71bd"),
        (br#"{"n":1E2}"#, "b39022c4", "5b2c"),
        (br#"{"n":1e30}"#, "53bcca85", "8f93"),
        (br#"{"n":-0}"#, "f3013f93", "c2f0"),
    ];
    for (raw, head, tail) in cases {
        let label = address_sha256(raw).expect("label").address;
        let hex = label.as_str().strip_prefix("sha256:").expect("sha256 axis");
        assert!(
            hex.starts_with(head) && hex.ends_with(tail),
            "{} -> {}",
            core::str::from_utf8(raw).unwrap(),
            label.as_str()
        );
    }
}
