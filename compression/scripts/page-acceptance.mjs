#!/usr/bin/env node
// UC-WEB-01: the browser acceptance of the Pages client against its Prism
// product model (src/Uorc/Page.lex.tex, carried as JSON by the built page).
//
// It serves a built site, drives headless Chromium over the DevTools protocol
// (no dependency beyond Node), walks every journey of the model in a fresh
// page, runs each feature's acceptance cases, records every state transition
// and checks every control's enabled state in every state reached, and holds
// every gated quality measure to its threshold. Measured-only measures are
// reported. Any failure exits 1.
//
//   node scripts/page-acceptance.mjs <site> [--chrome <path>] [--report <file>]
import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const [site, ...rest] = process.argv.slice(2);
const opt = (key) => { const i = rest.indexOf(key); return i < 0 ? undefined : rest[i + 1]; };
if (!site) { console.error('usage: node scripts/page-acceptance.mjs <site> [--chrome <path>] [--report <file>]'); process.exit(2); }
const chrome = opt('--chrome') ?? process.env.CHROME ?? ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser', '/opt/pw-browsers/chromium'].find((p) => fs.existsSync(p));
if (!chrome) { console.error('page acceptance: no Chrome or Chromium found; pass --chrome'); process.exit(2); }

const html = fs.readFileSync(path.join(site, 'index.html'), 'utf8');
const model = JSON.parse(html.match(/<script type="application\/json" id="page-model">(.*?)<\/script>/s)[1].replace(/<\\\//g, '</'));
const sha = (bytes) => crypto.createHash('sha256').update(bytes).digest('hex');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Inputs.
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'uorc-page-'));
const words = 'archive frame object reference integrity window decode encode model stream byte seal header context mixer weight'.split(' ');
let seed = 1;
const prose = Array.from({ length: 40000 }, () => { seed = (seed * 1103515245 + 12345) >>> 0; return words[seed % words.length]; }).join(' ');
const file = (name, bytes) => { const p = path.join(dir, name); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, bytes); return p; };
const inputs = {
  text: file('text.txt', Buffer.from(prose)),
  // 10 MiB of text: two frames, for the throughput measures.
  large: file('large.txt', Buffer.from(prose.repeat(40)).subarray(0, 10 * 1048576)),
  other: file('other.bin', crypto.randomBytes(3000)),
  // 24 MiB of zeros: each second half repeats its first, so the span is cut
  // into frames whose later ones are reference frames.
  frames: file('frames.bin', Buffer.alloc(3 * 8 * 1048576)),
  folder: path.join(dir, 'folder'),
};
file('folder/a.txt', Buffer.from('alpha\n'));
file('folder/sub/b.bin', crypto.randomBytes(700));

// The site, and the same site without its WebAssembly module.
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.webmanifest': 'application/manifest+json' };
const server = http.createServer((req, res) => {
  let url = decodeURIComponent(req.url.split('?')[0]);
  const broken = url.startsWith('/no-wasm/');
  if (broken) url = url.slice('/no-wasm'.length);
  // The same site with a register whose claims name the codec points the
  // acceptance has just written, so the inspect table must find them.
  const claimed = url.startsWith('/claimed/');
  if (claimed) url = url.slice('/claimed'.length);
  const name = url === '/' ? 'index.html' : url.slice(1);
  if (claimed && name === 'model.json') { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(claimedModel)); return; }
  const p = path.join(site, name);
  if (name.includes('/') || !fs.existsSync(p) || (broken && name.endsWith('.wasm'))) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': types[path.extname(name)] ?? 'application/octet-stream' });
  res.end(fs.readFileSync(p));
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const origin = `http://127.0.0.1:${server.address().port}`;

const published = JSON.parse(fs.readFileSync(path.join(site, 'model.json'), 'utf8'));
let claimedModel = published;

// Chromium over the DevTools protocol.
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'uorc-chrome-'));
const browser = spawn(chrome, ['--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wsUrl = await new Promise((resolve, reject) => {
  let err = '';
  browser.stderr.on('data', (d) => { err += d; const m = err.match(/DevTools listening on (ws:\/\/\S+)/); if (m) resolve(m[1]); });
  browser.on('exit', () => reject(new Error(`chrome exited: ${err}`)));
});
const ws = new WebSocket(wsUrl);
await new Promise((r) => ws.addEventListener('open', r));
let nextId = 0;
const pending = new Map();
const listeners = [];
ws.addEventListener('message', ({ data }) => {
  const msg = JSON.parse(data);
  if (msg.id !== undefined && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(msg.error.message)); else resolve(msg.result);
  } else for (const l of listeners) l(msg);
});
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params, sessionId }));
});

let page;
let pageTarget;
let workerSession;
listeners.push((msg) => {
  if (msg.method === 'Target.attachedToTarget' && msg.params.targetInfo.type === 'worker') workerSession = msg.params.sessionId;
});
const evaluate = async (expression, session = page) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, session);
  if (r.exceptionDetails) throw new Error(`${expression.slice(0, 80)}: ${r.exceptionDetails.exception?.description ?? r.exceptionDetails.text}`);
  return r.result.value;
};
const waitFor = async (expression, timeout = 120000) => {
  const end = Date.now() + timeout;
  for (;;) {
    if (await evaluate(expression)) return;
    if (Date.now() > end) throw new Error(`timed out waiting for ${expression}`);
    await sleep(50);
  }
};
const state = () => evaluate('document.body.dataset.state');

// What the page records for the acceptance: every state change with its time
// and whether the enabled controls match the model, and every long task.
const RECORDER = `(() => {
  const model = JSON.parse(document.getElementById('page-model')?.textContent ?? 'null');
  window.__acceptance = { changes: [], violations: [], longTasks: [] };
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) __acceptance.longTasks.push([e.startTime, e.duration]); }).observe({ type: 'longtask', buffered: true }); } catch {}
  const check = (s) => {
    const m = JSON.parse(document.getElementById('page-model').textContent);
    const on = (id) => m.Control.find((c) => c.id === id).enabledIn.includes(s);
    const expect = (what, el, enabled) => { if (el && el.disabled === enabled) __acceptance.violations.push(s + ': ' + what + ' is ' + (el.disabled ? 'disabled' : 'enabled')); };
    expect('cancel', document.getElementById('cancel'), on('cancel'));
    if (!on('run')) expect('run', document.getElementById('run'), false);
    for (const t of document.querySelectorAll('[role=tab]')) expect('tab ' + t.dataset.operation, t, on('operation'));
    for (const i of document.querySelectorAll('.field input')) expect('field ' + i.id, i, on('field'));
    for (const b of document.querySelectorAll('[data-example]')) expect('example ' + b.dataset.example, b, on('example'));
  };
  const start = () => {
    let last = document.body.dataset.state;
    __acceptance.changes.push([performance.now(), null, last]);
    new MutationObserver(() => {
      const s = document.body.dataset.state;
      if (s === last) return;
      __acceptance.changes.push([performance.now(), last, s]);
      last = s;
      check(s);
    }).observe(document.body, { attributes: true, attributeFilter: ['data-state'] });
  };
  if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
})();`;

const transitions = new Set();
const violations = [];
const gates = {};
const measured = {};
let longTasksSeen = 0;
// The page shows the worker's memory in bytes; the measure's unit is MiB.
const workerMiB = async () => Math.round(Number(await evaluate("document.querySelector('#result .memory').dataset.bytes")) / 2 ** 20);
const raise = (key, value) => { gates[key] = Math.max(gates[key] ?? 0, value); };

async function harvest() {
  if (!page) return;
  const a = await evaluate('window.__acceptance ?? null').catch(() => null);
  if (!a) return;
  for (const [, from, to] of a.changes) if (from) transitions.add(`${from}->${to}`);
  violations.push(...a.violations);
  // Long tasks that started while an operation ran.
  const running = [];
  a.changes.forEach(([t, , to], i) => { if (to === 'running') running.push([t, a.changes[i + 1]?.[0] ?? Infinity]); });
  longTasksSeen += a.longTasks.length;
  for (const [start, duration] of a.longTasks) if (running.some(([s, e]) => start >= s && start < e)) raise('longestPageTask', Math.round(duration));
}

async function open(url = `${origin}/`) {
  await harvest();
  if (pageTarget) await send('Target.closeTarget', { targetId: pageTarget }).catch(() => {});
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  page = sessionId;
  pageTarget = targetId;
  await send('Page.enable', {}, page);
  await send('Runtime.enable', {}, page);
  await send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, page);
  await send('Page.addScriptToEvaluateOnNewDocument', { source: RECORDER }, page);
  const started = Date.now();
  await send('Page.navigate', { url }, page);
  await waitFor("document.body && document.body.dataset.state && document.body.dataset.state !== 'loading'", 30000);
  return Date.now() - started;
}

const setFiles = async (id, files) => {
  const { result } = await send('Runtime.evaluate', { expression: `document.getElementById(${JSON.stringify(id)})` }, page);
  await send('DOM.setFileInputFiles', { files, objectId: result.objectId }, page);
  await evaluate(`document.getElementById(${JSON.stringify(id)}).files.length`);
};
const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
const tab = (op) => click(`#tab-${op}`);
const text = (id) => evaluate(`document.getElementById(${JSON.stringify(id)}).textContent`);
// Run the chosen operation to its end, watching the progress bar: the
// longest time it stands still is the progressGap measure.
async function runAndWait() {
  const t = Date.now();
  await click('#run');
  let value, moved = Date.now();
  for (;;) {
    const [now, running, at] = [Date.now(), ...await evaluate("[document.body.dataset.state === 'running', document.getElementById('progress').value]")];
    if (!running) break;
    if (at !== value) { value = at; moved = now; } else raise('progressGap', now - moved);
    if (now - t > 600000) throw new Error('the operation did not end within 10 minutes');
    await sleep(100);
  }
  return { state: await state(), ms: Date.now() - t };
}
// Transfer actual browser bytes in bounded CDP messages. A large JSON array
// can exceed a transport or serialization limit even when the file is valid.
// Preserve every byte and all existing archive/round-trip comparisons.
async function readBrowserBlob(expression, label) {
  const key = '__uorcAcceptanceTransfer';
  const chunkSize = 256 * 1024;
  try {
    const size = await evaluate(`(async () => {
      const blob = await (${expression});
      if (!(blob instanceof Blob)) throw new Error('expected a Blob');
      globalThis.${key} = blob;
      return blob.size;
    })()`);
    if (!Number.isSafeInteger(size) || size < 0) throw new Error('invalid blob size');
    const bytes = Buffer.alloc(size);
    for (let offset = 0; offset < size; offset += chunkSize) {
      const end = Math.min(size, offset + chunkSize);
      const encoded = await evaluate(`(async () => {
        const data = new Uint8Array(await globalThis.${key}.slice(${offset}, ${end}).arrayBuffer());
        let text = '';
        for (let i = 0; i < data.length; i += 16384) text += String.fromCharCode(...data.subarray(i, i + 16384));
        return btoa(text);
      })()`);
      if (typeof encoded !== 'string') throw new Error('missing byte chunk');
      const chunk = Buffer.from(encoded, 'base64');
      if (chunk.length !== end - offset || chunk.toString('base64') !== encoded) throw new Error('invalid byte chunk');
      chunk.copy(bytes, offset);
    }
    return bytes;
  } catch (error) {
    throw new Error(`browser byte transfer (${label}): ${error.message}`, { cause: error });
  } finally {
    await evaluate(`delete globalThis.${key}`);
  }
}
// The files the result offers: name and bytes.
async function downloads() {
  const list = await evaluate(`[...document.querySelectorAll('#result a[download]')].map(a => [a.download, a.textContent, a.href])`);
  const results = [];
  for (const [name, label, href] of list) {
    const bytes = await readBrowserBlob(`(async () => {
      const response = await fetch(${JSON.stringify(href)});
      if (!response.ok) throw new Error('download failed: ' + response.status);
      return response.blob();
    })()`, name);
    results.push({ name, label, bytes });
  }
  return results;
}
const expect = (ok, what) => { if (!ok) throw new Error(what); };
async function expectHint(code) {
  const hint = model.ErrorHint.find((h) => h.code === code);
  expect(await evaluate("!document.getElementById('error').hidden"), `${code}: the error box is hidden`);
  expect((await text('error-title')) === hint.title, `${code}: title differs from the model`);
  expect((await text('error-explanation')).startsWith(hint.explanation), `${code}: explanation differs from the model`);
  expect((await text('error-recovery')) === hint.recovery, `${code}: recovery differs from the model`);
}
// The library's archive for a chosen file, computed in the page by uorc.js.
const libraryArchive = (inputId) => readBrowserBlob(`(async () => {
  const { load } = await import('./uorc.js');
  const u = await load('./uorc_bg.wasm');
  const f = document.getElementById(${JSON.stringify(inputId)}).files[0];
  return new Blob([u.compress(new Uint8Array(await f.arrayBuffer()))]);
})()`, 'library archive');

const saved = {};
async function compressAndCompare(input, name) {
  await tab('compress');
  await setFiles('field-files', [input]);
  const r = await runAndWait();
  expect(r.state === 'done', `compress ${name}: ${await text('status')}`);
  const [out] = await downloads();
  expect(out.name === `${path.basename(input)}.uorc`, `compress ${name}: offered ${out.name}`);
  saved[name] = file(`out/${out.name}`, out.bytes);
  const lib = await libraryArchive('field-files');
  raise('differingArchives', sha(lib) === sha(out.bytes) ? 0 : 1);
  return r;
}

const cases = {
  async 'compress-file'() {
    await compressAndCompare(inputs.text, 'text');
    // A visitor's first file comes a few seconds after the page loads, once
    // the pool has started.
    await sleep(3000);
    const r = await compressAndCompare(inputs.large, 'large');
    measured.compressThroughput = Math.round(fs.statSync(inputs.large).size / r.ms);
    const workers = Number(await evaluate("document.querySelector('#result .memory').dataset.workers"));
    const memory = await evaluate('navigator.deviceMemory');
    const may = Math.min(await evaluate('navigator.hardwareConcurrency'), 16, memory ? Math.floor(memory * 2) : 4);
    raise('coresUnused', may < 2 ? 0 : Math.max(0, may - workers));
  },
  async 'compress-matches-library'() {
    await compressAndCompare(inputs.frames, 'frames');
    expect(gates.differingArchives === 0, 'a page archive differs from the library archive');
  },
  async 'decompress-file'() {
    await need('compress-file');
    await tab('decompress');
    await setFiles('field-archive', [saved.text]);
    const r = await runAndWait();
    expect(r.state === 'done', `decompress: ${await text('status')}`);
    const [out] = await downloads();
    expect(out.name === 'text.txt' && sha(out.bytes) === sha(fs.readFileSync(inputs.text)), `decompress restored ${out.name} with other bytes`);
    await setFiles('field-archive', [saved.large]);
    const big = await runAndWait();
    expect(big.state === 'done', `decompress large: ${await text('status')}`);
    const [restored] = await downloads();
    expect(restored.name === 'large.txt' && sha(restored.bytes) === sha(fs.readFileSync(inputs.large)), `decompress restored ${restored.name} with other bytes`);
    measured.decompressThroughput = Math.round(fs.statSync(inputs.large).size / big.ms);
    // The large archive's frames step their tables to the page worker's
    // share (Uorc.Page::pageWorker), so the worker's memory is gated here too.
    raise('workerMemory', await workerMiB());
  },
  async 'decompress-reference-frames'() {
    await need('compress-matches-library');
    await tab('decompress');
    await setFiles('field-archive', [saved.frames]);
    const r = await runAndWait();
    expect(r.state === 'done', `decompress frames: ${await text('status')}`);
    const [out] = await downloads();
    expect(sha(out.bytes) === sha(fs.readFileSync(inputs.frames)), 'reference frames restored other bytes');
    raise('workerMemory', await workerMiB());
  },
  // Archives the released v0.2.0 and v0.3.0 binaries wrote (crates/uorc/tests/compat).
  async 'decompress-released'() {
    const compat = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'crates/uorc/tests/compat');
    const frame = Buffer.from(Array.from({ length: 8 * 1048576 }, (_, i) => ((((i >> 4) * 7 + (i >> 12)) & 0x3f) + 0x20)));
    const originals = { text: fs.readFileSync(path.join(compat, 'text.bin')), x86: fs.readFileSync(path.join(compat, 'x86.bin')), stream: Buffer.concat([frame, frame, frame.subarray(1000, 5096)]) };
    await tab('decompress');
    for (const name of fs.readdirSync(compat).filter((n) => n.endsWith('.uorc') && n.includes('-v0.')).sort()) {
      await setFiles('field-archive', [path.join(compat, name)]);
      const r = await runAndWait();
      expect(r.state === 'done', `${name}: ${await text('status')}`);
      const [out] = await downloads();
      expect(sha(out.bytes) === sha(originals[name.split('-')[0]]), `${name} restored other bytes`);
    }
  },
  async 'compress-files'() {
    await tab('compress');
    await setFiles('field-files', [inputs.text, inputs.other]);
    const r = await runAndWait();
    expect(r.state === 'done', `compress files: ${await text('status')}`);
    const [out] = await downloads();
    expect(out.name === 'files.uorc', `several files offered ${out.name}`);
    saved.files = file('out/files.uorc', out.bytes);
  },
  async 'compress-folder'() {
    await tab('compress');
    await setFiles('field-folder', [inputs.folder]);
    expect((await evaluate("document.getElementById('field-files').files.length")) === 0, 'choosing a folder did not clear the files');
    const r = await runAndWait();
    expect(r.state === 'done', `compress folder: ${await text('status')}`);
    const [out] = await downloads();
    expect(out.name === 'folder.uorc', `folder offered ${out.name}`);
    saved.folder = file('out/folder.uorc', out.bytes);
  },
  async 'decompress-folder'() {
    await need('compress-folder');
    await tab('decompress');
    await setFiles('field-archive', [saved.folder]);
    const r = await runAndWait();
    expect(r.state === 'done', `decompress folder: ${await text('status')}`);
    const got = Object.fromEntries((await downloads()).map((d) => [d.label.split(' ')[1], sha(d.bytes)]));
    const want = { 'folder/a.txt': sha(fs.readFileSync(path.join(inputs.folder, 'a.txt'))), 'folder/sub/b.bin': sha(fs.readFileSync(path.join(inputs.folder, 'sub/b.bin'))) };
    expect(JSON.stringify(got) === JSON.stringify(want), `folder restored ${JSON.stringify(Object.keys(got))}`);
  },
  async 'inspect-archive'() {
    await need('compress-matches-library');
    await tab('inspect');
    await setFiles('field-archive', [saved.frames]);
    const r = await runAndWait();
    expect(r.state === 'done', `inspect: ${await text('status')}`);
    const rows = await evaluate("[...document.querySelectorAll('#result tbody tr')].map((tr) => [...tr.cells].map((c) => c.textContent))");
    const head = await evaluate("[...document.querySelectorAll('#result thead th')].map((th) => th.textContent)");
    const columns = model.Column.filter((c) => c.table === 'inspect').sort((a, b) => a.order - b.order).map((c) => c.label);
    expect(JSON.stringify(head) === JSON.stringify(columns), 'inspect columns differ from the model');
    expect(rows.length > 1 && rows.at(-1)[1] === 'reference' && rows.every((row) => row[5] === 'intact'), `inspect rows ${JSON.stringify(rows)}`);
  },
  // Each frame's codec point, steps and claims on the page equal what the
  // library reads from the header and what the register says about the point.
  async 'inspect-codec-point'() {
    await need('compress-matches-library');
    const library = await evaluate(`(async () => {
      const { load } = await import('./uorc.js');
      const u = await load('./uorc_bg.wasm');
      return u.inspect(new Uint8Array(${JSON.stringify([...fs.readFileSync(saved.frames)])}));
    })()`);
    expect(library.length > 1 && library.every((f) => /^[0-9a-f]{64}$/.test(f.codec_point)), `library inspect ${JSON.stringify(library.map((f) => f.codec_point))}`);
    expect(library.at(-1).steps === 0 && library[0].steps > 0, `reference frames cost no steps: ${JSON.stringify(library.map((f) => f.steps))}`);
    claimedModel = { ...published, claims: [{ id: 'acceptance', form: 'closed', codec: library[0].codec_point, corpus: '00', bytes: library[0].archive_bytes, steps: library[0].steps, status: 'proved' }] };
    await open(`${origin}/claimed/`);
    await tab('inspect');
    await setFiles('field-archive', [saved.frames]);
    const r = await runAndWait();
    expect(r.state === 'done', `inspect: ${await text('status')}`);
    const columns = model.Column.filter((c) => c.table === 'inspect').sort((a, b) => a.order - b.order);
    const at = (key) => columns.findIndex((c) => c.key === key);
    const rows = await evaluate("[...document.querySelectorAll('#result tbody tr')].map((tr) => [...tr.cells].map((c) => c.textContent))");
    let differing = 0;
    library.forEach((f, i) => {
      const row = rows[i] ?? [];
      const claims = library[0].codec_point === f.codec_point ? '1 proved' : 'none';
      if (row[at('codec_point')] !== f.codec_point || row[at('steps')] !== f.steps.toLocaleString('en-US')
        || row[at('lanes')] !== String(f.lanes) || row[at('state')] !== (f.state ?? 'none')
        || row[at('ncm_profile')] !== (f.ncm_profile == null ? 'none' : `${f.ncm_profile}${f.representation === 'ncm-x86' ? ' x86' : ''}`) || row[at('claims')] !== claims) differing += 1;
    });
    raise('differingCodecPoints', differing + Math.abs(rows.length - library.length));
    expect(gates.differingCodecPoints === 0, `inspect rows ${JSON.stringify(rows)} differ from the library ${JSON.stringify(library)}`);
    await open();
  },
  async 'verify-archive'() {
    await need('compress-file');
    await tab('verify');
    await setFiles('field-archive', [saved.text]);
    const r = await runAndWait();
    expect(r.state === 'done' && (await text('status')).startsWith('Verified'), `verify: ${await text('status')}`);
  },
  async 'verify-original'() {
    await tab('verify');
    await setFiles('field-archive', [saved.text]);
    await setFiles('field-original', [inputs.text]);
    const r = await runAndWait();
    expect(r.state === 'done' && (await text('status')).includes('reproduces text.txt exactly'), `verify original: ${await text('status')}`);
  },
  async 'verify-original-differs'() {
    await tab('verify');
    await setFiles('field-archive', [saved.text]);
    await setFiles('field-original', [inputs.other]);
    const r = await runAndWait();
    expect(r.state === 'failed', `verify against another file: ${await text('status')}`);
  },
  async 'model-theorems'() { await modelTable('theorems', published.theorems); },
  async 'model-claims'() { await modelTable('claims', published.claims); },
  async 'model-engine'() {
    await modelTable('weights', published.engine.weights);
    const e = published.engine;
    const line = await text('model-engine');
    const want = e.tick == null ? await evaluate("document.getElementById('model').dataset.empty")
      : `Tick ${e.tick.toLocaleString('en-US')}, rule30 register ${e.rule30}, ${e.strategies.toLocaleString('en-US')} strategies in the portfolio.`;
    raise('differingModelValues', (gates.differingModelValues ?? 0) + (line === want ? 0 : 1));
    expect(line === want, `engine line ${line} differs from model.json (${want})`);
  },
  async 'cancel-running'() {
    await tab('compress');
    await setFiles('field-files', [inputs.frames]);
    await click('#run');
    await waitFor("document.body.dataset.state === 'running'");
    await sleep(500);
    const t = Date.now();
    await click('#cancel');
    await waitFor("document.body.dataset.state === 'ready'", 30000);
    raise('cancelLatency', Date.now() - t);
    expect((await text('status')) === model.Labels[0].cancelled, `after cancel: ${await text('status')}`);
    expect(await evaluate("document.getElementById('result').hidden"), 'a cancelled operation left a result');
  },
  async 'examples-round-trip'() {
    for (const example of model.Example) {
      await click(`[data-example=${example.id}]`);
      await waitFor("document.body.dataset.state !== 'running'");
      expect((await state()) === 'done', `example ${example.id}: ${await text('status')}`);
    }
    const rows = await evaluate("[...document.querySelectorAll('#example-results tbody tr')].map((tr) => [...tr.cells].map((c) => c.textContent))");
    expect(rows.length === model.Example.length && rows.every((r) => r[3] === 'identical'), `example rows ${JSON.stringify(rows)}`);
  },
  async 'error-decode'() {
    await tab('decompress');
    await setFiles('field-archive', [inputs.text]);
    const r = await runAndWait();
    expect(r.state === 'failed', `a non-archive decompressed: ${await text('status')}`);
    await expectHint('decode');
    await tab('compress');
    expect((await state()) === 'ready' && (await evaluate("document.getElementById('error').hidden")), 'editing after a failure did not return to ready');
  },
  async 'error-mismatch'() {
    await need('compress-file');
    await tab('verify');
    await setFiles('field-archive', [saved.text]);
    await setFiles('field-original', [inputs.other]);
    expect((await runAndWait()).state === 'failed', 'a differing original verified');
    await expectHint('mismatch');
  },
  async 'error-stopped'() {
    await tab('compress');
    await setFiles('field-files', [inputs.other]);
    await evaluate("self.addEventListener('message', () => { throw new Error('stopped by the acceptance'); })", workerSession);
    expect((await runAndWait()).state === 'failed', 'a stopped worker did not fail the operation');
    await expectHint('stopped');
    // The page replaced its worker: the next operation runs.
    await sleep(200);
    expect((await runAndWait()).state === 'done', `after a stop: ${await text('status')}`);
  },
  async 'error-load'() {
    await open(`${origin}/no-wasm/`);
    expect((await state()) === 'unavailable', `without the module the page is ${await state()}`);
    await expectHint('load');
    expect(await evaluate("[...document.querySelectorAll('button, input')].every((e) => e.disabled)"), 'a control is enabled without the client');
  },
};
// A model view table against model.json: the model's columns, and one row
// per published row with every value as published (or the empty note).
async function modelTable(kind, published) {
  await waitFor(`document.querySelector('#model-${kind} tbody').rows.length > 0`, 10000);
  const columns = model.Column.filter((c) => c.table === kind).sort((a, b) => a.order - b.order);
  const head = await evaluate(`[...document.querySelectorAll('#model-${kind} thead th')].map((th) => th.textContent)`);
  expect(JSON.stringify(head) === JSON.stringify(columns.map((c) => c.label)), `${kind} columns differ from the model`);
  const rows = await evaluate(`[...document.querySelectorAll('#model-${kind} tbody tr')].map((tr) => [...tr.cells].map((c) => c.textContent))`);
  const show = (v) => (typeof v === 'number' ? v.toLocaleString('en-US') : String(v ?? ''));
  const want = published.length ? published.map((row) => columns.map((c) => show(row[c.key])))
    : [[await evaluate("document.getElementById('model').dataset.empty")]];
  let differing = 0;
  want.forEach((row, i) => row.forEach((v, j) => { if ((rows[i] ?? [])[j] !== v) differing += 1; }));
  differing += Math.abs(rows.length - want.length);
  raise('differingModelValues', (gates.differingModelValues ?? 0) + differing);
  expect(differing === 0, `${kind} rows ${JSON.stringify(rows)} differ from model.json ${JSON.stringify(want)}`);
}

const done = new Set();
async function need(name) {
  if (done.has(name)) return;
  done.add(name);
  const t = Date.now();
  await cases[name]();
  console.log(`  ok ${name} (${Date.now() - t} ms)`);
}

const failures = [];
const featureOf = (ref) => model.Feature.find((f) => `Uorc.Page::${f.name}` === ref);
for (const journey of model.Journey) {
  console.log(`journey ${journey.name} (${journey.actor.split('::')[1]})`);
  try {
    raise('readyTime', await open());
    for (const step of journey.steps) for (const name of featureOf(step).acceptance) await need(name);
  } catch (error) {
    failures.push(`${journey.name}: ${error.message}`);
    console.log(`  FAILED ${error.stack ?? error.message}`);
  }
}
await harvest();

// Every case exists and ran, every transition was taken, every control
// matched the model, every gated measure held.
const declared = model.Feature.flatMap((f) => f.acceptance);
for (const name of declared) if (!cases[name]) failures.push(`acceptance case ${name} is not implemented`);
for (const name of Object.keys(cases)) if (!declared.includes(name)) failures.push(`acceptance case ${name} is not in the model`);
for (const name of declared) if (!done.has(name)) failures.push(`acceptance case ${name} did not run`);
for (const t of model.UmlTransition) if (!transitions.has(`${t.source}->${t.target}`)) failures.push(`transition ${t.source} -${t.trigger}-> ${t.target} was not taken`);
for (const t of transitions) if (!model.UmlTransition.some((m) => `${m.source}->${m.target}` === t)) failures.push(`unmodeled transition ${t}`);
failures.push(...new Set(violations));
// Every call a feature names in the client module is defined in the uorc.js
// the page ships.
const client = fs.readFileSync(path.join(site, 'uorc.js'), 'utf8');
for (const f of model.Feature) for (const call of f.calls.filter((c) => c.startsWith('uorc.'))) {
  const name = call.slice('uorc.'.length);
  const defined = new RegExp(`^\\s*(export\\s+)?((async\\s+)?function\\s+|const\\s+|async\\s+)?${name}\\s*(\\(|:|=)`, 'm');
  if (!defined.test(client)) failures.push(`feature ${f.name}: ${call} is not in uorc.js`);
}
const unnamed = await evaluate("[...document.querySelectorAll('button, input, a, [role=tab]')].filter((e) => !(e.labels?.[0]?.textContent.trim() || e.getAttribute('aria-label') || e.textContent.trim())).length").catch(() => 1);
await open();
raise('unnamedControls', await evaluate("[...document.querySelectorAll('button, input, a, [role=tab]')].filter((e) => !(e.labels?.[0]?.textContent.trim() || e.getAttribute('aria-label') || e.textContent.trim())).length"));
raise('unnamedControls', unnamed);
await harvest();
gates.longestPageTask ??= 0;
const report = { measures: [] };
for (const m of model.QualityMeasure) {
  const value = m.disposition === 'gate' ? gates[m.name] : measured[m.name];
  if (value === undefined) failures.push(`measure ${m.name} was not taken`);
  else if (m.disposition === 'gate' && value > m.threshold) failures.push(`measure ${m.name}: ${value} ${m.unit} exceeds ${m.threshold}`);
  report.measures.push({ measure: m.name, quantity: m.quantity, value, unit: m.unit, threshold: m.disposition === 'gate' ? m.threshold : null });
  console.log(`measure ${m.name}: ${value} ${m.unit}${m.disposition === 'gate' ? ` (at most ${m.threshold})` : ' (measured)'}`);
}
report.longTasksObserved = longTasksSeen;
report.transitions = [...transitions].sort();
report.cases = [...done];
report.failures = failures;
if (opt('--report')) fs.writeFileSync(opt('--report'), `${JSON.stringify(report, null, 2)}\n`);

ws.close();
browser.kill();
await new Promise((r) => (browser.exitCode !== null ? r() : browser.on('exit', r)));
server.close();
fs.rmSync(dir, { recursive: true, force: true });
fs.rmSync(profile, { recursive: true, force: true });
if (failures.length) {
  console.error(`page acceptance FAILED:\n  ${failures.join('\n  ')}`);
  process.exit(1);
}
console.log(`page acceptance: ${done.size} cases, ${transitions.size} transitions, ${model.QualityMeasure.length} measures`);
