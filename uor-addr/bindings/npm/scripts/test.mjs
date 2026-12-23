// Smoke test for the transpiled npm package. Mints κ-labels for one
// input per realization and asserts each is a well-formed 71-byte
// ASCII blake3:<64hex>.
//
// The reference byte-for-byte κ-labels are pinned by the Rust
// cross-realization test suite (tests/all_realizations.rs); this test
// only confirms the npm package wires up to the same wasm component
// and the format-specific entry points are reachable.

import { existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const distEntry = resolve(__dirname, "..", "dist", "uor-addr.js");

if (!existsSync(distEntry)) {
  console.error("error: dist/ not built. run `npm run build` first.");
  process.exit(1);
}

const mod = await import(distEntry);
const kappa = mod.kappa ?? mod["uor:addr/kappa"] ?? mod;

const cases = [
  ["jsonAddress",     new TextEncoder().encode('{"foo":"bar"}')],
  ["sexpAddress",     new TextEncoder().encode("(a b c)")],
  ["xmlAddress",      new TextEncoder().encode("<root/>")],
  ["ringAddress",     new Uint8Array([0, 0x42])],
];

const witnessCases = [
  ["jsonAddressWithWitness",     new TextEncoder().encode('{"foo":"bar"}')],
  ["sexpAddressWithWitness",     new TextEncoder().encode("(a b c)")],
  ["xmlAddressWithWitness",      new TextEncoder().encode("<root/>")],
  ["ringAddressWithWitness",     new Uint8Array([0, 0x42])],
];

const KAPPA_LABEL_RE = /^blake3:[0-9a-f]{64}$/;
let failed = 0;

for (const [fnName, input] of cases) {
  const fn = kappa[fnName];
  if (typeof fn !== "function") {
    console.error(`fail: ${fnName} is not a function`);
    failed += 1;
    continue;
  }
  let result;
  try {
    result = fn(input);
  } catch (e) {
    console.error(`fail: ${fnName} threw: ${e.message}`);
    failed += 1;
    continue;
  }
  if (typeof result !== "string" || result.length !== 71 || !KAPPA_LABEL_RE.test(result)) {
    console.error(`fail: ${fnName} returned ${JSON.stringify(result)} (not a 71-byte blake3:<64hex>)`);
    failed += 1;
    continue;
  }
  console.log(`ok:   ${fnName} → ${result}`);
}

// TC-05 cross-language round-trip: each *AddressWithWitness call
// returns a Grounded whose verify() returns the same κ-label
// byte-for-byte (without re-invoking SHA-256).
for (const [fnName, input] of witnessCases) {
  const fn = kappa[fnName];
  if (typeof fn !== "function") {
    console.error(`fail: ${fnName} is not a function`);
    failed += 1;
    continue;
  }
  let grounded;
  try {
    grounded = fn(input);
  } catch (e) {
    console.error(`fail: ${fnName} threw: ${e.message}`);
    failed += 1;
    continue;
  }
  let mintLabel, verifyLabel, fingerprint;
  try {
    mintLabel = grounded.kappaLabel();
    verifyLabel = grounded.verify();
    fingerprint = grounded.contentFingerprint();
  } catch (e) {
    console.error(`fail: ${fnName} resource accessor threw: ${e.message}`);
    failed += 1;
    continue;
  }
  if (!KAPPA_LABEL_RE.test(mintLabel)) {
    console.error(`fail: ${fnName} kappaLabel returned ${JSON.stringify(mintLabel)}`);
    failed += 1;
    continue;
  }
  if (mintLabel !== verifyLabel) {
    console.error(`fail: ${fnName}: TC-05 round-trip mismatch — mint=${mintLabel}, verify=${verifyLabel}`);
    failed += 1;
    continue;
  }
  if (!(fingerprint instanceof Uint8Array) || fingerprint.length !== 32) {
    console.error(`fail: ${fnName}: contentFingerprint expected 32-byte Uint8Array, got ${fingerprint?.length}`);
    failed += 1;
    continue;
  }
  console.log(`ok:   ${fnName} → mint==verify (TC-05) → ${mintLabel}`);
}

// ADR-061 κ-label composition: compose two operand κ-labels through
// each of the five categorical operations, asserting the named laws.
let composeChecks = 0;
{
  const a = kappa.jsonAddress(new TextEncoder().encode('{"role":"left"}'));
  const b = kappa.jsonAddress(new TextEncoder().encode('{"role":"right"}'));

  // CS-G2 commutativity.
  try {
    const ab = kappa.composeG2(a, b, "blake3");
    const ba = kappa.composeG2(b, a, "blake3");
    if (!KAPPA_LABEL_RE.test(ab)) throw new Error(`g2 not well-formed: ${ab}`);
    if (ab !== ba) throw new Error(`g2 not commutative: ${ab} != ${ba}`);
    console.log(`ok:   composeG2 (commutative) → ${ab}`);
    composeChecks += 1;
  } catch (e) {
    console.error(`fail: composeG2: ${e.message}`);
    failed += 1;
  }

  // The four unary ops, each well-formed + witness round-trip.
  const unary = [
    ["composeF4", "composeF4WithWitness"],
    ["composeE6", "composeE6WithWitness"],
    ["composeE7", "composeE7WithWitness"],
    ["composeE8", "composeE8WithWitness"],
  ];
  for (const [labelFn, witnessFn] of unary) {
    try {
      const label = kappa[labelFn](a, "blake3");
      if (!KAPPA_LABEL_RE.test(label)) throw new Error(`not well-formed: ${label}`);
      const g = kappa[witnessFn](a, "blake3");
      if (g.kappaLabel() !== label) throw new Error("witness label mismatch");
      if (g.verify() !== label) throw new Error("TC-05 round-trip mismatch");
      console.log(`ok:   ${labelFn} → mint==verify (TC-05) → ${label}`);
      composeChecks += 1;
    } catch (e) {
      console.error(`fail: ${labelFn}: ${e.message}`);
      failed += 1;
    }
  }
}

// CT-B05 must-reject vectors: repeated member names fail as invalid
// input, the same as in the Rust core and the C and Python bindings.
const duplicateCases = [
  ["plain",          '{"a":1,"a":2}'],
  ["nfc-equivalent", '{"café":1,"café":2}'],
  ["escape-spelled", '{"a":1,"\\u0061":2}'],
  ["nested",         '{"outer":{"x":1,"x":2}}'],
];
for (const [name, json] of duplicateCases) {
  let label;
  try {
    label = kappa.jsonAddress(new TextEncoder().encode(json));
  } catch (e) {
    if (e?.payload?.tag === "invalid-input") {
      console.log(`ok:   jsonAddress rejects ${name} duplicate member names (CT-B05)`);
    } else {
      console.error(`fail: jsonAddress ${name} duplicate: expected invalid-input, got ${e?.payload?.tag ?? e?.message}`);
      failed += 1;
    }
    continue;
  }
  console.error(`fail: jsonAddress accepted ${name} duplicate member names → ${label}`);
  failed += 1;
}

// CT-E05: members sort by UTF-16 code units, so both input orders mint
// the RFC 8785 labels on the default (BLAKE3) and SHA-256 axes, the same
// as in the Rust core and the C and Python bindings.
const utf16OrderCases = [
  ["U+FF11/U+1D400", ['{"\uFF11":1,"\u{1D400}":2}', '{"\u{1D400}":2,"\uFF11":1}'],
   "sha256:05c7d52a4d1707689b620f9672547238ad89696481cd125cf838266fb86a6c69",
   "blake3:46af4815844f84fa4d6d16754603ff0fe19586bff3fef23fd6839dde6a5de38e"],
  ["kat-06 U+1F600/U+FF00", ['{"\u{1F600}":1,"\uFF00":2}', '{"\uFF00":2,"\u{1F600}":1}'],
   "sha256:6dc365617ce85847b89a0303d89d1ab8c9967ffaa3909584c9cef6fb901cb6eb",
   "blake3:f7b8577af21b510ed9013d7ead23fd021562541df47f772b89880331729559bb"],
  ["U+E000/U+1F600", ['{"\uE000":1,"\u{1F600}":2}', '{"\u{1F600}":2,"\uE000":1}'],
   "sha256:28c95d1bbb2209223307e62f489020e8f9e0cfa16adf2daf6d88127a1e8dd22a",
   "blake3:0776750a1835f47c953eac436a0991c2bced534a742b6e5b8893205a1469f3b9"],
];
let utf16OrderChecks = 0;
for (const [name, inputs, sha256, blake3] of utf16OrderCases) {
  for (const json of inputs) {
    const bytes = new TextEncoder().encode(json);
    utf16OrderChecks += 1;
    let got;
    try {
      got = [kappa.jsonAddress(bytes), kappa.jsonAddressWithHash(bytes, "sha256")];
    } catch (e) {
      console.error(`fail: jsonAddress threw on ${name} input ${json}: ${e?.payload?.tag ?? e?.message}`);
      failed += 1;
      continue;
    }
    if (got[0] === blake3 && got[1] === sha256) {
      console.log(`ok:   jsonAddress sorts members by UTF-16 code units (${name}, CT-E05)`);
    } else {
      console.error(`fail: ${name} input ${json} → ${got.join(" ")}, expected ${blake3} ${sha256}`);
      failed += 1;
    }
  }
}

if (failed > 0) {
  console.error(`\n${failed} failure(s)`);
  process.exit(1);
}

const total = cases.length + witnessCases.length + composeChecks + duplicateCases.length + utf16OrderChecks;
console.log(`\nall ${total} smoke tests passed`);
