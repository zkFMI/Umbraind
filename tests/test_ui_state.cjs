const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const { runInNewContext } = require('node:vm');

function harness() {
  const elements = new Map();
  const pending = [];
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, {
        hidden: false, disabled: false, textContent: '', innerHTML: '',
        setAttribute() {}, addEventListener() {}, querySelectorAll() { return []; },
        replaceChildren() { this.innerHTML = ''; },
      });
      return elements.get(id);
    },
  };
  const context = {
    document,
    fetch(path, options) {
      return new Promise((resolve, reject) => pending.push({ path, options, resolve, reject }));
    },
  };
  runInNewContext(readFileSync(join(__dirname, '../app/static/app.js'), 'utf8'), context);
  const run = (script) => runInNewContext(script, context);
  const reply = (request, payload) => request.resolve({ ok: true, json: async () => payload });
  return { run, pending, reply, document };
}

test('a late case detail cannot replace the selected case', async () => {
  const h = harness();
  const first = h.run('selectCase("horizon-balloon")');
  const second = h.run('selectCase("clear-water")');
  const detail = (id) => ({ id, files: [], query: { subject: id, facility_amount: 1, purpose: id } });
  h.reply(h.pending[2], detail('clear-water'));
  await second;
  h.reply(h.pending[1], detail('horizon-balloon'));
  await first;
  assert.equal(h.run('state.detail.id'), 'clear-water');
  assert.match(h.document.getElementById('query-title').textContent, /clear-water/);
});

test('switching away and back still rejects the old review', async () => {
  const h = harness();
  h.run('state.selected = "horizon-balloon"; state.detail = {}; renderResult = () => { throw new Error("stale result rendered"); }');
  const review = h.run('runReview()');
  h.run('state.selection += 2');
  h.reply(h.pending[1], { case_id: 'horizon-balloon' });
  await review;
  assert.equal(h.document.getElementById('verdict').hidden, true);
  assert.equal(h.document.getElementById('run').disabled, false);
  assert.equal(h.document.getElementById('review-status').textContent, 'Ready to review the selected case.');
});

test('network failure exposes a retry and a later review can finish', async () => {
  const h = harness();
  h.run('state.selected = "horizon-balloon"; state.detail = {}; renderResult = () => {}');
  const failed = h.run('runReview()');
  h.pending[1].reject(new Error('Connection lost'));
  await failed;
  assert.match(h.document.getElementById('review-status').textContent, /Connection lost/);
  assert.equal(h.document.getElementById('run').disabled, false);
  const retry = h.run('runReview()');
  h.reply(h.pending[2], { case_id: 'horizon-balloon' });
  await retry;
  assert.equal(h.document.getElementById('review-status').textContent, 'Review complete for the selected case.');
});

test('reselecting the loaded case preserves the ongoing review', async () => {
  const h = harness();
  h.run('state.selected = "horizon-balloon"; state.detail = {}; renderResult = () => { document.getElementById("verdict").hidden = false; }');
  const review = h.run('runReview()');
  await h.run('selectCase("horizon-balloon")');
  assert.equal(h.pending.length, 2);
  h.reply(h.pending[1], { case_id: 'horizon-balloon' });
  await review;
  assert.equal(h.document.getElementById('verdict').hidden, false);
  assert.equal(h.document.getElementById('review-status').textContent, 'Review complete for the selected case.');
});

test('document markup is rendered as text in a vault', () => {
  const h = harness();
  h.run('renderVaults([{ role:"bank", name:"bank", title:"file", document:"<img src=x onerror=alert(1)> & \\\"quote\\\"" }], {subject:"case", facility_amount:1, purpose:"review"})');
  const html = h.document.getElementById('vaults').innerHTML;
  assert.ok(html.includes('&lt;img src=x onerror=alert(1)&gt;'));
  assert.ok(!html.includes('<img'));
});
