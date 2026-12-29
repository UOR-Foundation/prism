//! C ABI parity tests — verify each `uor_addr_<realization>` extern
//! function produces a κ-label byte-for-byte identical to the
//! pure-Rust `uor_addr::<realization>::address(input).address` path.
//!
//! Tests call the extern "C" symbols through the rlib's normal Rust
//! linkage; no C toolchain needed.

use uor_addr_c::*;

/// Helper: run the extern function and return `Ok(label_bytes)` or
/// `Err(error_code)`.
fn call_ffi<F>(input: &[u8], f: F) -> Result<[u8; 71], i32>
where
    F: FnOnce(*const u8, usize, *mut u8, usize, *mut usize) -> i32,
{
    let mut out = [0u8; 71];
    let mut written: usize = 0;
    let rc = f(
        input.as_ptr(),
        input.len(),
        out.as_mut_ptr(),
        out.len(),
        &mut written,
    );
    if rc == UOR_ADDR_OK {
        assert_eq!(written, 71, "successful call must report 71 bytes written");
        Ok(out)
    } else {
        Err(rc)
    }
}

#[test]
fn json_ffi_matches_rust_path() {
    let input = br#"{"foo":"bar","baz":42}"#;
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_json(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::json::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn sexp_ffi_matches_rust_path() {
    let input = b"(a b c)";
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_sexp(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::sexp::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn xml_ffi_matches_rust_path() {
    let input = br#"<root a="1" b="2"/>"#;
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_xml(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::xml::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn asn1_ffi_matches_rust_path() {
    // DER-encoded INTEGER 42: 02 01 2A.
    let input: &[u8] = &[0x02, 0x01, 0x2A];
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_asn1(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::asn1::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn ring_ffi_matches_rust_path() {
    // Amendment 43 canonical bytes: witt_level=1, coeff=0x0102.
    let input: &[u8] = &[1, 0x02, 0x01];
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_ring(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::ring::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn codemodule_ffi_matches_rust_path() {
    let input = b"(3:mod 5:empty)";
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_codemodule(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::codemodule::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn schema_photo_ffi_matches_rust_path() {
    let input = br#"{
        "@context": "https://schema.org",
        "@type": "Photograph",
        "contentUrl": "https://example.org/photo.jpg",
        "creator": "Ada Lovelace"
    }"#;
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_schema_photo(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::schema::photo::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn schema_document_ffi_matches_rust_path() {
    let input = br#"{
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": "Hello",
        "author": "Ada Lovelace",
        "datePublished": "2025-01-15"
    }"#;
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_schema_document(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::schema::document::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

#[test]
fn schema_codemodule_signed_ffi_matches_rust_path() {
    let input = br#"{
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{
            "name": "test",
            "digest": {
                "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            }
        }],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {}
    }"#;
    let ffi = call_ffi(input, |i, il, o, ol, ow| unsafe {
        uor_addr_schema_codemodule_signed(i, il, o, ol, ow)
    })
    .expect("FFI ok");
    let rust = uor_addr::schema::codemodule_signed::address(input).expect("Rust ok");
    assert_eq!(ffi.as_slice(), rust.address.as_bytes());
}

// ─── Error-path coverage ───────────────────────────────────────────

#[test]
fn rejects_buffer_too_small() {
    let input = br#"{"a":1}"#;
    let mut small = [0u8; 10];
    let rc = unsafe {
        uor_addr_json(
            input.as_ptr(),
            input.len(),
            small.as_mut_ptr(),
            small.len(),
            core::ptr::null_mut(),
        )
    };
    assert_eq!(rc, UOR_ADDR_ERR_BUFFER_TOO_SMALL);
}

#[test]
fn rejects_null_output_pointer() {
    let input = br#"{"a":1}"#;
    let rc = unsafe {
        uor_addr_json(
            input.as_ptr(),
            input.len(),
            core::ptr::null_mut(),
            71,
            core::ptr::null_mut(),
        )
    };
    assert_eq!(rc, UOR_ADDR_ERR_NULL_POINTER);
}

#[test]
fn rejects_null_input_with_nonzero_len() {
    let mut out = [0u8; 71];
    let rc = unsafe {
        uor_addr_json(
            core::ptr::null(),
            7,
            out.as_mut_ptr(),
            out.len(),
            core::ptr::null_mut(),
        )
    };
    assert_eq!(rc, UOR_ADDR_ERR_NULL_POINTER);
}

#[test]
fn rejects_invalid_input() {
    let input = b"not json";
    let mut out = [0u8; 71];
    let rc = unsafe {
        uor_addr_json(
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
            core::ptr::null_mut(),
        )
    };
    assert_eq!(rc, UOR_ADDR_ERR_INVALID_INPUT);
}

/// CT-B05 across the C ABI: duplicate member names (plain, NFC-equivalent,
/// escape-spelled, nested) are invalid input for every binding built on it.
#[test]
fn rejects_duplicate_member_names() {
    let cases: &[&[u8]] = &[
        br#"{"a":1,"a":2}"#,
        "{\"caf\u{00E9}\":1,\"cafe\u{0301}\":2}".as_bytes(),
        br#"{"a":1,"a":2}"#,
        br#"{"outer":{"x":1,"x":2}}"#,
    ];
    for input in cases {
        let rc = call_ffi(input, |i, il, o, ol, w| unsafe {
            uor_addr_json(i, il, o, ol, w)
        });
        assert_eq!(rc, Err(UOR_ADDR_ERR_INVALID_INPUT), "{input:?}");
    }
}

/// CT-E05 across the C ABI: members sort by UTF-16 code units, so both
/// input orders mint the RFC 8785 κ-labels on the default (BLAKE3) and
/// SHA-256 axes for every binding built on it.
#[test]
fn json_members_sort_by_utf16_code_units() {
    // (input orders, sha256 label, blake3 label)
    let cases: &[([&str; 2], &[u8], &[u8])] = &[
        (
            [
                "{\"\u{FF11}\":1,\"\u{1D400}\":2}",
                "{\"\u{1D400}\":2,\"\u{FF11}\":1}",
            ],
            b"sha256:05c7d52a4d1707689b620f9672547238ad89696481cd125cf838266fb86a6c69",
            b"blake3:46af4815844f84fa4d6d16754603ff0fe19586bff3fef23fd6839dde6a5de38e",
        ),
        (
            [
                "{\"\u{1F600}\":1,\"\u{FF00}\":2}",
                "{\"\u{FF00}\":2,\"\u{1F600}\":1}",
            ],
            b"sha256:6dc365617ce85847b89a0303d89d1ab8c9967ffaa3909584c9cef6fb901cb6eb",
            b"blake3:f7b8577af21b510ed9013d7ead23fd021562541df47f772b89880331729559bb",
        ),
        (
            [
                "{\"\u{E000}\":1,\"\u{1F600}\":2}",
                "{\"\u{1F600}\":2,\"\u{E000}\":1}",
            ],
            b"sha256:28c95d1bbb2209223307e62f489020e8f9e0cfa16adf2daf6d88127a1e8dd22a",
            b"blake3:0776750a1835f47c953eac436a0991c2bced534a742b6e5b8893205a1469f3b9",
        ),
    ];
    for (inputs, sha256, blake3) in cases {
        for input in inputs {
            let label = call_ffi(input.as_bytes(), |i, il, o, ol, w| unsafe {
                uor_addr_json(i, il, o, ol, w)
            })
            .expect("valid input");
            assert_eq!(&label[..], *blake3, "{input}");
            let label = call_ffi(input.as_bytes(), |i, il, o, ol, w| unsafe {
                uor_addr_json_with_hash(UOR_ADDR_HASH_SHA256, i, il, o, ol, w)
            })
            .expect("valid input");
            assert_eq!(&label[..], *sha256, "{input}");
        }
    }
}

/// uor-jcs-nfc 1.1 across the C ABI: one return code per refusal code of
/// SPEC §3.8, in the precedence of §3.9, and the SHA-256 axis label for an
/// admitted document. A depth limit is not a refusal.
#[test]
fn json_jcs_nfc_refusal_codes_and_labels() {
    let cases: &[(&[u8], i32)] = &[
        (b"\xef\xbb\xbf{}", UOR_ADDR_ERR_JCS_NFC_BOM),
        (b"{\"a\":\"\xff\"}", UOR_ADDR_ERR_JCS_NFC_UTF8),
        (br#"{"a":1,}"#, UOR_ADDR_ERR_JCS_NFC_JSON),
        (br#"{"n":1.0}"#, UOR_ADDR_ERR_JCS_NFC_NUM_TOKEN),
        (br#"{"n":1e0}"#, UOR_ADDR_ERR_JCS_NFC_NUM_TOKEN),
        (br#"{"n":9007199254740992}"#, UOR_ADDR_ERR_JCS_NFC_NUM_RANGE),
        (br#"{"n":NaN}"#, UOR_ADDR_ERR_JCS_NFC_CONSTANT),
        (br#"{"a":1} x"#, UOR_ADDR_ERR_JCS_NFC_TRAILING),
        (b"{\"a\":1}\x0b", UOR_ADDR_ERR_JCS_NFC_TRAILING),
        (br#"{"a":1,"a":2}"#, UOR_ADDR_ERR_JCS_NFC_DUP_NAME),
        (br#"{"a":"\ud800"}"#, UOR_ADDR_ERR_JCS_NFC_SURROGATE),
        (
            "{\"caf\u{00E9}\":1,\"cafe\u{0301}\":2}".as_bytes(),
            UOR_ADDR_ERR_JCS_NFC_COLLISION,
        ),
        // Precedence: a number-token refusal comes before a duplicate name.
        (br#"{"a":1.5,"a":2}"#, UOR_ADDR_ERR_JCS_NFC_NUM_TOKEN),
    ];
    for (input, want) in cases {
        let rc = call_ffi(input, |i, il, o, ol, w| unsafe {
            uor_addr_json_jcs_nfc(i, il, o, ol, w)
        });
        assert_eq!(rc, Err(*want), "{input:?}");
    }

    let admitted = br#"{"b":2,"a":1}"#;
    let strict = call_ffi(admitted, |i, il, o, ol, w| unsafe {
        uor_addr_json_jcs_nfc(i, il, o, ol, w)
    })
    .expect("admitted");
    let plain = uor_addr::json::address_sha256(admitted).expect("valid");
    assert_eq!(&strict[..], plain.address.as_bytes());

    let deep = ["[".repeat(5000), "1".into(), "]".repeat(5000)].concat();
    let rc = call_ffi(deep.as_bytes(), |i, il, o, ol, w| unsafe {
        uor_addr_json_jcs_nfc(i, il, o, ol, w)
    });
    assert_eq!(rc, Err(UOR_ADDR_ERR_JCS_NFC_LIMIT));
}

#[test]
fn allows_null_out_written() {
    let input = br#"{"a":1}"#;
    let mut out = [0u8; 71];
    let rc = unsafe {
        uor_addr_json(
            input.as_ptr(),
            input.len(),
            out.as_mut_ptr(),
            out.len(),
            core::ptr::null_mut(),
        )
    };
    assert_eq!(rc, UOR_ADDR_OK);
    let rust = uor_addr::json::address(input).expect("Rust ok");
    assert_eq!(&out[..], rust.address.as_bytes());
}

#[test]
fn label_byte_width_matches_const() {
    assert_eq!(UOR_ADDR_LABEL_BYTES, 71);
}
