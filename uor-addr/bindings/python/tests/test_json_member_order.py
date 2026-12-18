"""JSON object members sort by UTF-16 code units through the Python binding.

Pinned invariant (mirrors CT-E05 on the Rust side and
`json_members_sort_by_utf16_code_units` on the C side):

- **PY-JSON-03**: members are ordered by the UTF-16 code units of their
  names (RFC 8785 section 3.2.3), at any depth. A name starting in
  U+E000..U+FFFF sorts after an astral-plane name, so both input orders of
  `{"１":1,"\U0001d400":2}` mint the labels of the canonical bytes
  `{"\U0001d400":2,"１":1}`, on the SHA-256 axis and on the default
  BLAKE3 axis.

Run with `python -m pytest bindings/python/tests/` (the bundled
`libuor_addr_c.so` must be current, see the release workflow / the
local `cargo build -p uor-addr-c --release` + copy step).
"""

import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from uor_addr import HASH_SHA256, kappa  # noqa: E402

CASES = [
    pytest.param(
        '{"１":1,"\U0001d400":2}',
        '{"\U0001d400":2,"１":1}',
        "sha256:05c7d52a4d1707689b620f9672547238ad89696481cd125cf838266fb86a6c69",
        "blake3:46af4815844f84fa4d6d16754603ff0fe19586bff3fef23fd6839dde6a5de38e",
        id="flat",
    ),
    pytest.param(
        '{"outer":{"１":1,"\U0001d400":2}}',
        '{"outer":{"\U0001d400":2,"１":1}}',
        "sha256:8c5a8c983233c60a5d2f078ecd92c1671b90b2f812285eb3e3b995a6b550b261",
        "blake3:b4921ab23a8fae41cd5dd727b792acdbe73ccf18fd6691fd5619d5217a0a1e14",
        id="nested",
    ),
    pytest.param(
        '{"\U0001f600":1,"＀":2}',
        '{"\U0001f600":1,"＀":2}',
        "sha256:6dc365617ce85847b89a0303d89d1ab8c9967ffaa3909584c9cef6fb901cb6eb",
        "blake3:f7b8577af21b510ed9013d7ead23fd021562541df47f772b89880331729559bb",
        id="uor-jcs-nfc-kat-06",
    ),
    pytest.param(
        '{"\ue000":1,"\U0001f600":2}',
        '{"\U0001f600":2,"\ue000":1}',
        "sha256:28c95d1bbb2209223307e62f489020e8f9e0cfa16adf2daf6d88127a1e8dd22a",
        "blake3:0776750a1835f47c953eac436a0991c2bced534a742b6e5b8893205a1469f3b9",
        id="private-use",
    ),
]


@pytest.mark.parametrize("raw, canonical, sha256, blake3", CASES)
def test_py_json_03_members_sort_by_utf16_code_units(raw, canonical, sha256, blake3):
    assert sha256 == "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    for doc in (raw, canonical):
        data = doc.encode("utf-8")
        assert kappa.json_address_with_hash(data, HASH_SHA256) == sha256
        assert kappa.json_address(data) == blake3
