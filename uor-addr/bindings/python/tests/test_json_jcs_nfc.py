"""The uor-jcs-nfc admission entry point through the Python binding.

Pinned invariants (mirror `json_jcs_nfc_refusal_codes_and_labels` on the C
side and `tests/uor_jcs_nfc.rs` on the Rust side):

- **PY-JCS-NFC-01**: a refusal raises `AddressError` with kind
  `'invalid-input'` and the profile's code in `.code`.
- **PY-JCS-NFC-02**: an admitted document gets the label the SHA-256 axis
  gives the same bytes.
- **PY-JCS-NFC-03**: a nesting limit raises kind `'too-large'` with no code.

Run with `python -m pytest bindings/python/tests/` (the bundled
`libuor_addr_c.so` must be current).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from uor_addr import HASH_SHA256, AddressError, kappa  # noqa: E402

REFUSALS = [
    pytest.param(b"\xef\xbb\xbf{}", "E_BOM", id="bom"),
    pytest.param(b'{"a":"\xff"}', "E_UTF8", id="utf8"),
    pytest.param(b'{"a":1,}', "E_JSON", id="json"),
    pytest.param(b'{"n":1.0}', "E_NUM_TOKEN", id="fraction"),
    pytest.param(b'{"n":1e0}', "E_NUM_TOKEN", id="exponent"),
    pytest.param(b'{"n":9007199254740992}', "E_NUM_RANGE", id="range"),
    pytest.param(b'{"n":NaN}', "E_CONSTANT", id="constant"),
    pytest.param(b'{"a":1} x', "E_TRAILING", id="trailing"),
    pytest.param(b'{"a":1}\x0b', "E_TRAILING", id="trailing_vt"),
    pytest.param(b'{"a":1,"a":2}', "E_DUP_NAME", id="duplicate"),
    pytest.param(b'{"a":"\\ud800"}', "E_SURROGATE", id="surrogate"),
    pytest.param(
        '{"caf\u00e9":1,"cafe\u0301":2}'.encode("utf-8"), "E_NFC_COLLISION", id="nfc_collision"
    ),
]


@pytest.mark.parametrize("raw,code", REFUSALS)
def test_py_jcs_nfc_01_refusal_codes(raw, code):
    with pytest.raises(AddressError) as excinfo:
        kappa.json_address_jcs_nfc(raw)
    assert excinfo.value.kind == "invalid-input"
    assert excinfo.value.code == code


def test_py_jcs_nfc_02_label_is_the_sha256_axis_label():
    raw = b'{"b":2,"a":1}'
    assert kappa.json_address_jcs_nfc(raw) == kappa.json_address_with_hash(raw, HASH_SHA256)
    assert kappa.json_address_jcs_nfc(raw).startswith("sha256:")


def test_py_jcs_nfc_03_depth_limit_is_not_a_refusal():
    raw = b"[" * 5000 + b"1" + b"]" * 5000
    with pytest.raises(AddressError) as excinfo:
        kappa.json_address_jcs_nfc(raw)
    assert excinfo.value.kind == "too-large"
    assert excinfo.value.code is None
