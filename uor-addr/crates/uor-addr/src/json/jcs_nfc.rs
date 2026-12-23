//! **`uor_addr::json::jcs_nfc` — the `uor-jcs-nfc` digest context.**
//!
//! [`crate::json::address_sha256`] implements RFC 8785 with Unicode NFC
//! and admits every RFC 8259 number. The `uor-jcs-nfc` profile
//! (`profiles/uor-jcs-nfc/SPEC.md` in UOR-Foundation/uor-framework,
//! version 1.1) is narrower in admission and identical in canonical
//! form for every document it admits. This module is that admission
//! stage, written from the specification, in front of the existing
//! canonicalizer.
//!
//! | Stage | Clause | Here |
//! |---|---|---|
//! | Admission | §3 | [`admit`]: byte-order mark, strict UTF-8, integer number tokens only within ±(2^53 − 1), non-standard constants, trailing content, duplicate names after escape decoding, unpaired surrogate escapes |
//! | Collision refusal | §4.3 | [`admit`]: two names that differ before NFC and are equal after it |
//! | Canonical form | §4 | [`crate::json::canonicalize`] (UTF-16 member order, `-0` written `0`) |
//! | Digest | §5 | the SHA-256 σ-axis, `sha256:<64 hex>` |
//!
//! Refusals carry the stable codes of SPEC §3.8 and are reported in the
//! precedence of §3.9: byte-order mark, UTF-8, the positional parse-time
//! codes in input order, trailing content, duplicate names, surrogates.
//! `E_NFC_COLLISION` belongs to canonicalization and comes last.
//!
//! Every other JSON entry point of this crate is unchanged. A label
//! minted by [`address`] equals the `address_sha256` label of the same
//! bytes; what differs is which documents get one.
//!
//! # Limits that are not refusals
//!
//! SPEC §3.10 leaves depth and size limits to the implementation and
//! classes exhaustion as a failure without a code. Two limits apply
//! here and surface as [`Failure::ResourceLimit`]: nesting beyond
//! [`MAX_JSON_DEPTH`], and a run of more than 30 combining marks, which
//! the in-crate NFC normalizer does not process.
//!
//! # Unicode version
//!
//! SPEC §1.3 pins Unicode 15.0.0. The in-crate NFC tables are generated
//! from UCD 15.1.0 ([`crate::canonical::nfc`]). Unicode 15.1.0 added no
//! canonical decomposition, composition or combining-class data for a
//! code point that 15.0.0 assigns, and the code points it newly assigns
//! are starters without decompositions, so NFC output is the same under
//! both versions for every input.

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use crate::canonical::nfc;
use crate::json::shapes::bounds::MAX_JSON_DEPTH;
use crate::outcome::AddressOutcome;

/// Profile name, as written in the specification.
pub const PROFILE: &str = "uor-jcs-nfc";
/// Specification version this module was written from.
pub const PROFILE_VERSION: &str = "1.1";

/// Largest magnitude an admitted integer token may have (2^53 − 1).
const SAFE_INTEGER_DIGITS: &[u8] = b"9007199254740991";

/// A refusal under `uor-jcs-nfc`, one variant per stable code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// `E_BOM` — leading byte-order mark (§3.2).
    Bom,
    /// `E_UTF8` — not well-formed UTF-8, raw surrogate bytes included (§3.1).
    Utf8,
    /// `E_JSON` — malformed JSON.
    Json,
    /// `E_NUM_TOKEN` — a number token with a fraction or an exponent (§3.5).
    NumToken,
    /// `E_NUM_RANGE` — an integer token beyond ±(2^53 − 1) (§3.5).
    NumRange,
    /// `E_CONSTANT` — `NaN`, `Infinity` or `-Infinity` (§3.6).
    Constant,
    /// `E_TRAILING` — content other than whitespace after the value (§3.3).
    Trailing,
    /// `E_DUP_NAME` — a member name repeated after escape decoding (§3.4).
    DupName,
    /// `E_SURROGATE` — an unpaired surrogate written as an escape (§3.7).
    Surrogate,
    /// `E_NFC_COLLISION` — two member names equal after NFC (§4.3).
    NfcCollision,
}

impl Refusal {
    /// The stable code of SPEC §3.8 (and `E_NFC_COLLISION` for §4.3).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Bom => "E_BOM",
            Self::Utf8 => "E_UTF8",
            Self::Json => "E_JSON",
            Self::NumToken => "E_NUM_TOKEN",
            Self::NumRange => "E_NUM_RANGE",
            Self::Constant => "E_CONSTANT",
            Self::Trailing => "E_TRAILING",
            Self::DupName => "E_DUP_NAME",
            Self::Surrogate => "E_SURROGATE",
            Self::NfcCollision => "E_NFC_COLLISION",
        }
    }
}

/// Why no label was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// The document is inadmissible. This is the profile's answer.
    Refused(Refusal),
    /// An implementation limit was reached (SPEC §3.10). Not a refusal:
    /// the document may be admissible, and no value is returned.
    ResourceLimit,
    /// Defensive: the canonicalizer or the pipeline disagreed with
    /// admission. Unreachable for an admitted document.
    PipelineFailure,
}

impl From<Refusal> for Failure {
    fn from(refusal: Refusal) -> Self {
        Self::Refused(refusal)
    }
}

/// Admission (§3) and collision refusal (§4.3) over raw bytes.
///
/// # Errors
///
/// [`Failure::Refused`] with the first code that applies under §3.9, or
/// [`Failure::ResourceLimit`] beyond [`MAX_JSON_DEPTH`] levels.
pub fn admit(input: &[u8]) -> Result<(), Failure> {
    if input.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(Refusal::Bom.into());
    }
    let text = core::str::from_utf8(input).map_err(|_| Refusal::Utf8)?;
    let mut scan = Scan {
        text,
        bytes: text.as_bytes(),
        pos: 0,
        duplicate: false,
        surrogate: false,
        collision: false,
        limit: false,
    };
    scan.skip_ws();
    scan.value(0)?;
    scan.skip_ws();
    if scan.pos != scan.bytes.len() {
        return Err(Refusal::Trailing.into());
    }
    // Post-parse findings, in the order of §3.9.
    if scan.duplicate {
        return Err(Refusal::DupName.into());
    }
    if scan.surrogate {
        return Err(Refusal::Surrogate.into());
    }
    if scan.collision {
        return Err(Refusal::NfcCollision.into());
    }
    if scan.limit {
        return Err(Failure::ResourceLimit);
    }
    Ok(())
}

/// The canonical form (§4) of an admitted document, as UTF-8 bytes.
///
/// # Errors
///
/// As [`admit`].
pub fn canonicalize(input: &[u8]) -> Result<Vec<u8>, Failure> {
    admit(input)?;
    crate::json::value::canonicalize(input).map_err(|violation| {
        if is_limit(&violation) {
            Failure::ResourceLimit
        } else {
            Failure::PipelineFailure
        }
    })
}

/// The `sha256:<64 hex>` κ-label of an admitted document (§5).
///
/// # Errors
///
/// As [`admit`].
pub fn address(input: &[u8]) -> Result<AddressOutcome<71>, Failure> {
    // Establishes admission and separates a limit from a refusal before
    // the pipeline runs.
    canonicalize(input)?;
    crate::json::address_sha256(input).map_err(|_| Failure::PipelineFailure)
}

fn is_limit(violation: &prism::pipeline::ShapeViolation) -> bool {
    violation.constraint_iri == "https://uor.foundation/addr/JsonValue/depthBound"
}

struct Scan<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    duplicate: bool,
    surrogate: bool,
    collision: bool,
    limit: bool,
}

/// A decoded member name: UTF-16-style units as scalar values, with an
/// unpaired surrogate escape kept as its own unit so that two names
/// spelled with the same unpaired escape still compare equal (§3.4).
type Name = Vec<u32>;

impl Scan<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.pos += 1;
        }
    }

    fn literal(&mut self, word: &[u8]) -> bool {
        if self.bytes[self.pos..].starts_with(word) {
            self.pos += word.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<(), Failure> {
        if depth > MAX_JSON_DEPTH {
            return Err(Failure::ResourceLimit);
        }
        match self.peek() {
            Some(b'"') => {
                let mut units = Name::new();
                self.string(Some(&mut units))?;
                // A value is never compared, but the canonicalizer will
                // normalize it, so its limit is found here and reported as
                // a limit instead of surfacing later as a failure.
                if let Some(utf8) = scalar_utf8(&units) {
                    if normalize(&utf8).is_none() {
                        self.limit = true;
                    }
                }
                Ok(())
            }
            Some(b'{') => self.object(depth + 1),
            Some(b'[') => self.array(depth + 1),
            Some(b'n') if self.literal(b"null") => Ok(()),
            Some(b't') if self.literal(b"true") => Ok(()),
            Some(b'f') if self.literal(b"false") => Ok(()),
            Some(b'N') if self.literal(b"NaN") => Err(Refusal::Constant.into()),
            Some(b'I') if self.literal(b"Infinity") => Err(Refusal::Constant.into()),
            Some(b'-') if self.bytes[self.pos..].starts_with(b"-Infinity") => {
                Err(Refusal::Constant.into())
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(Refusal::Json.into()),
        }
    }

    /// §3.5. The token is judged as text: an integer part, then a
    /// fraction or an exponent only if it is complete, so `1.` and `1e`
    /// end the token at `1` and fail on the next character as malformed
    /// JSON, as they do for a JSON parser.
    fn number(&mut self) -> Result<(), Failure> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
            }
            _ => return Err(Refusal::Json.into()),
        }
        let digits = &self.bytes[digits_start..self.pos];
        let mut not_integer = false;
        if self.peek() == Some(b'.') && self.digit_at(self.pos + 1) {
            not_integer = true;
            self.pos += 1;
            self.skip_digits();
        }
        if let Some(b'e' | b'E') = self.peek() {
            let mut after = self.pos + 1;
            if let Some(b'+' | b'-') = self.bytes.get(after) {
                after += 1;
            }
            if self.digit_at(after) {
                not_integer = true;
                self.pos = after;
                self.skip_digits();
            }
        }
        if not_integer {
            return Err(Refusal::NumToken.into());
        }
        let beyond = digits.len() > SAFE_INTEGER_DIGITS.len()
            || (digits.len() == SAFE_INTEGER_DIGITS.len() && digits > SAFE_INTEGER_DIGITS);
        if beyond {
            return Err(Refusal::NumRange.into());
        }
        Ok(())
    }

    fn digit_at(&self, at: usize) -> bool {
        matches!(self.bytes.get(at), Some(b'0'..=b'9'))
    }

    fn skip_digits(&mut self) {
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
    }

    fn array(&mut self, depth: usize) -> Result<(), Failure> {
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            self.value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(Refusal::Json.into()),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<(), Failure> {
        self.pos += 1; // '{'
        let mut names: BTreeSet<Name> = BTreeSet::new();
        let mut normalized: BTreeSet<Vec<u8>> = BTreeSet::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(Refusal::Json.into());
            }
            let mut name = Name::new();
            self.string(Some(&mut name))?;
            self.note_name(name, &mut names, &mut normalized);
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(Refusal::Json.into());
            }
            self.pos += 1;
            self.skip_ws();
            self.value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(Refusal::Json.into()),
            }
        }
    }

    /// Record a duplicate (§3.4, before normalization) or a collision
    /// (§4.3, after it). Neither stops the parse: a later malformed
    /// token or trailing content outranks both (§3.9).
    fn note_name(
        &mut self,
        name: Name,
        names: &mut BTreeSet<Name>,
        normalized: &mut BTreeSet<Vec<u8>>,
    ) {
        if names.contains(&name) {
            self.duplicate = true;
            return;
        }
        let utf8 = scalar_utf8(&name);
        names.insert(name);
        // A name with an unpaired surrogate is refused as E_SURROGATE,
        // which outranks a collision, so it needs no normalized form.
        let Some(utf8) = utf8 else {
            return;
        };
        match normalize(&utf8) {
            Some(form) => {
                if !normalized.insert(form) {
                    self.collision = true;
                }
            }
            None => self.limit = true,
        }
    }

    /// A string token. With `keep`, the decoded units are appended to it.
    fn string(&mut self, mut keep: Option<&mut Name>) -> Result<(), Failure> {
        self.pos += 1; // opening quote
        loop {
            let Some(byte) = self.peek() else {
                return Err(Refusal::Json.into());
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(());
                }
                0x00..=0x1F => return Err(Refusal::Json.into()),
                b'\\' => {
                    self.pos += 1;
                    let unit = match self.peek() {
                        Some(b'"') => 0x22,
                        Some(b'\\') => 0x5C,
                        Some(b'/') => 0x2F,
                        Some(b'b') => 0x08,
                        Some(b'f') => 0x0C,
                        Some(b'n') => 0x0A,
                        Some(b'r') => 0x0D,
                        Some(b't') => 0x09,
                        Some(b'u') => {
                            let unit = self.unicode_escape()?;
                            if let Some(name) = keep.as_deref_mut() {
                                name.push(unit);
                            }
                            continue;
                        }
                        _ => return Err(Refusal::Json.into()),
                    };
                    self.pos += 1;
                    if let Some(name) = keep.as_deref_mut() {
                        name.push(unit);
                    }
                }
                _ => {
                    // The input is validated UTF-8, so a character starts here.
                    let Some(c) = self.text[self.pos..].chars().next() else {
                        return Err(Refusal::Json.into());
                    };
                    self.pos += c.len_utf8();
                    if let Some(name) = keep.as_deref_mut() {
                        name.push(c as u32);
                    }
                }
            }
        }
    }

    /// `\uXXXX` with the cursor on the `u`. A high surrogate followed by
    /// an escaped low surrogate is one scalar value. Any other surrogate
    /// is unpaired: it is recorded for `E_SURROGATE` and the parse goes
    /// on, because a later parse-time error outranks it (§3.9).
    fn unicode_escape(&mut self) -> Result<u32, Failure> {
        let first = self.hex4(self.pos + 1)?;
        self.pos += 5;
        if !(0xD800..=0xDFFF).contains(&first) {
            return Ok(first);
        }
        if first <= 0xDBFF && self.bytes[self.pos..].starts_with(b"\\u") {
            if let Ok(second) = self.hex4(self.pos + 2) {
                if (0xDC00..=0xDFFF).contains(&second) {
                    self.pos += 6;
                    return Ok(0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00));
                }
            }
        }
        self.surrogate = true;
        Ok(first)
    }

    fn hex4(&self, at: usize) -> Result<u32, Failure> {
        let Some(digits) = self.bytes.get(at..at + 4) else {
            return Err(Refusal::Json.into());
        };
        let mut value = 0u32;
        for &digit in digits {
            let nibble = match digit {
                b'0'..=b'9' => digit - b'0',
                b'a'..=b'f' => digit - b'a' + 10,
                b'A'..=b'F' => digit - b'A' + 10,
                _ => return Err(Refusal::Json.into()),
            };
            value = (value << 4) | u32::from(nibble);
        }
        Ok(value)
    }
}

/// The UTF-8 form of decoded string units, or `None` when one of them
/// is an unpaired surrogate.
fn scalar_utf8(units: &[u32]) -> Option<Vec<u8>> {
    let mut utf8 = Vec::with_capacity(units.len());
    for &unit in units {
        let c = char::from_u32(unit)?;
        let mut buffer = [0u8; 4];
        utf8.extend_from_slice(c.encode_utf8(&mut buffer).as_bytes());
    }
    Some(utf8)
}

/// NFC of a UTF-8 string, or `None` when the normalizer's combining-run
/// limit is reached.
fn normalize(utf8: &[u8]) -> Option<Vec<u8>> {
    let mut capacity = utf8.len().saturating_mul(3).max(64);
    loop {
        let mut buffer = alloc::vec![0u8; capacity];
        match nfc::normalize_into(utf8, &mut buffer) {
            Ok(written) => {
                buffer.truncate(written);
                return Some(buffer);
            }
            Err(nfc::NfcError::OutputOverflow) => capacity = capacity.saturating_mul(2),
            Err(_) => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(input: &[u8]) -> &'static str {
        match admit(input) {
            Ok(()) => "ok",
            Err(Failure::Refused(refusal)) => refusal.code(),
            Err(Failure::ResourceLimit) => "limit",
            Err(Failure::PipelineFailure) => "pipeline",
        }
    }

    #[test]
    fn number_tokens_are_judged_as_text() {
        for admitted in ["0", "-0", "9007199254740991", "-9007199254740991", "-1"] {
            assert_eq!(code(admitted.as_bytes()), "ok", "{admitted}");
        }
        for token in [
            "1.5", "1.0", "1e0", "1.00", "10e-1", "1E2", "1e30", "0.0", "-0.0",
        ] {
            assert_eq!(code(token.as_bytes()), "E_NUM_TOKEN", "{token}");
        }
        for token in ["9007199254740992", "-9007199254740992", "10000000000000000"] {
            assert_eq!(code(token.as_bytes()), "E_NUM_RANGE", "{token}");
        }
        // An incomplete fraction or exponent ends the token at the integer.
        assert_eq!(code(b"[1.]"), "E_JSON");
        assert_eq!(code(b"[1e]"), "E_JSON");
        assert_eq!(code(b"[01]"), "E_JSON");
        assert_eq!(code(b"[+1]"), "E_JSON");
        assert_eq!(code(b"01"), "E_TRAILING");
    }

    #[test]
    fn precedence_follows_section_3_9() {
        assert_eq!(code(b"\xEF\xBB\xBF{\"a\":\"\xED\xA0\x80\"}"), "E_BOM");
        assert_eq!(code(b"{\"a\":1,\"a\":\"\xED\xA0\x80\"}"), "E_UTF8");
        // A duplicate, then a malformed token: the parse-time code wins.
        assert_eq!(code(br#"{"a":1,"a":2,"b":1.5}"#), "E_NUM_TOKEN");
        assert_eq!(code(br#"{"a":1,"a":2}x"#), "E_TRAILING");
        assert_eq!(code(br#"{"a":"\ud800","b":1,"b":2}"#), "E_DUP_NAME");
        assert_eq!(code(br#"{"A\u030A":1,"\u00C5":"\ud800"}"#), "E_SURROGATE");
        assert_eq!(code(br#"{"A\u030A":1,"\u00C5":2}"#), "E_NFC_COLLISION");
    }

    #[test]
    fn combining_run_limit_is_a_limit_not_a_refusal() {
        let run = |marks: usize, in_name: bool| {
            let text = ["a", &"\u{301}".repeat(marks)].concat();
            let document = if in_name {
                format!("{{\"{text}\":1}}")
            } else {
                format!("{{\"k\":\"{text}\"}}")
            };
            (
                code(document.as_bytes()),
                address(document.as_bytes()).is_ok(),
            )
        };
        for in_name in [false, true] {
            assert_eq!(run(30, in_name), ("ok", true));
            assert_eq!(run(64, in_name), ("limit", false));
        }
    }

    #[test]
    fn surrogate_escapes() {
        assert_eq!(code(br#"{"a":"\ud83d\ude00"}"#), "ok");
        assert_eq!(code(br#"{"\ud83d\ude00":1}"#), "ok");
        assert_eq!(code(br#"{"a":"\ud800"}"#), "E_SURROGATE");
        assert_eq!(code(br#"{"a":"\ude00\ud83d"}"#), "E_SURROGATE");
        assert_eq!(code(br#"{"a":"\ud83d\u0041"}"#), "E_SURROGATE");
        assert_eq!(code(br#"{"\ud800":1,"\ud800":2}"#), "E_DUP_NAME");
    }

    #[test]
    fn labels_equal_the_sha256_axis_for_admitted_documents() {
        let document = br#"{"b":2,"a":1}"#;
        let strict = address(document).expect("admitted");
        let plain = crate::json::address_sha256(document).expect("valid");
        assert_eq!(strict.address.as_bytes(), plain.address.as_bytes());
        assert_eq!(
            canonicalize(document).expect("admitted"),
            br#"{"a":1,"b":2}"#
        );
        assert_eq!(
            canonicalize(br#"{"n":-0}"#).expect("admitted"),
            br#"{"n":0}"#
        );
    }
}
