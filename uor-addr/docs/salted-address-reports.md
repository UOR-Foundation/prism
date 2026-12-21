# Reporting a salted address check

A UOR address needs no key, so anyone can recompute it. For a personal or guessable payload, that lets anyone link records or test a guess. uor-addr 0.4.0 has no salted mode. This page describes a reporting pattern that works with the library as it is.

## The pattern

Add a random salt to the payload before addressing it. Share the salt only with the verifier. The report names who holds the salt and never records the salt.

| Payload | Address (SHA256) |
|---|---|
| `{"payee":"Alice"}` | `sha256:f5f13a9b35d1a23026408f86401df5b5a130a5d99c0bb1a0fa883f35c86f0e63` |
| `{"payee":"Alice","salt":"9f3a1c0b5d7e42a8c41e07b3d5a6f812"}` (ALLOW) | `sha256:fdccc7932eac4ef7b74f876233c93c10d495d4015be74f865bbb625d9f449a19` |
| same, last salt character changed to 3 (REFUSE) | `sha256:4808e18b279c40b486c50ebbb34145aebf8c45534f0d1e0df057ac6b7871e7c2` |
| same, salt of 32 zeros (REFUSE) | `sha256:1eb218dd93144a771168cd90cbcf5280890810d0ea871157ff0130d39c92893d` |
| salt `"00"`, a deliberate wrong control, not a suggested salt (REFUSE) | `sha256:c35ad3a8187f0bc37003127e447cbc3457ac1e37699498bad5178d17248faaa6` |
| empty salt `""`, supplied and wrong (REFUSE) | `sha256:60dde38abb8744fd37f9182972f90b28adb78a52a094b6c5e47987de8b032e5e` |

Check with `pip install uor-addr==0.4.0`, then:

```python
from uor_addr import kappa, HASH_SHA256

payload_bytes = b'{"payee":"Alice","salt":"9f3a1c0b5d7e42a8c41e07b3d5a6f812"}'
expected = "sha256:fdccc7932eac4ef7b74f876233c93c10d495d4015be74f865bbb625d9f449a19"
assert kappa.json_address_with_hash(payload_bytes, HASH_SHA256) == expected
```

For these ASCII payloads, which are already in canonical form, `printf '%s' '<payload>' | sha256sum` gives the same digest. That shortcut is not a general RFC 8785 implementation: number formatting and Unicode differ. For anything beyond these examples, use uor-addr.

A check of this page shows that the pattern's own examples reproduce under uor-addr 0.4.0. It does not show that uor-addr supports salted addressing.

## Report fields

`address`, `method`, `result`, `salted`, `salt_holder`, `salt_recorded` (always false), `claim`.

## Result values

| Result | Meaning |
|---|---|
| ALLOW | Payload and held salt reproduce the address. |
| REFUSE | A salt was supplied and the address does not reproduce. An empty salt that was supplied counts as supplied. A report that does not state whether a salt was supplied is not REFUSE; it is NOT EVALUABLE. |
| NOT EVALUABLE | The salt is withheld or missing, the report does not state whether a salt was supplied, the method or canonicalisation is not stated, or the hash axis is unknown. The check cannot run. Missing evidence is not a pass, and it is not a failure. |
| STALE | The report is older than the reporter's freshness rule. The address itself never ages. The age belongs to the report and the authority behind it. |

## When two results apply

Use this order: REFUSE, then NOT EVALUABLE, then STALE, then ALLOW. A withheld salt in an old report is NOT EVALUABLE, because refreshing the date would not make the check runnable. A proven mismatch in an old report stays REFUSE. A match in a report past its freshness rule is STALE, never quietly ALLOW.

## What a mismatch proves

A mismatch proves only that the supplied payload and salt do not reproduce the address. Unless the payload is independently fixed, the report should not claim that the salt was the wrong part. The same salt with a changed payload also refuses: `{"payee":"alice","salt":"9f3a1c0b5d7e42a8c41e07b3d5a6f812"}`, with `"alice"` in lower case, gives `sha256:4161a749f8040010800902ffa9501a6aadac39df0bae417ae98cc712edf4cd78`, and `{"payee":"Alice ","salt":"9f3a1c0b5d7e42a8c41e07b3d5a6f812"}`, with a trailing space after Alice, gives `sha256:51102d4addaae89e429a5da76cb3c7bcca64dba44b364114d953729565a26560`.

## Credit

The result values, the priority order, the empty salt control and the rule that the salt holder is named and the salt is never recorded come from Xinghua Zhao (SynomosAI, https://github.com/SynomosAI/open-review-bench). Thomas Lancaster raised the correlation and guessing question on public-credentials.

## Limits

This is a reporting pattern, a documentation page and not a feature. It does not make the address private by itself, and it does not give a salted mode in uor-addr 0.4.0.
