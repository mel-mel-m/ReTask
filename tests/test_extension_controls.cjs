// Run with: node --test tests/test_extension_controls.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');

test('extension starts off, follows desktop runs, and supports web-only pause', async () => {
  let appActive = false;
  let runId = 'first';
  let replyHandler;
  let messageHandler;
  let badge;
  let windowReads = 0;
  let saved;
  const events = [];
  const listener = { addListener() {} };
  const chrome = {
    storage: { local: {
      async get() { return {}; },
      async set(value) { saved = structuredClone(Object.values(value)[0]); }
    } },
    runtime: {
      onMessage: { addListener(handler) { messageHandler = handler; } },
      connectNative() { return {
        onMessage: { addListener(handler) { replyHandler = handler; } },
        onDisconnect: listener,
        postMessage(event) {
          if (event.type !== 'collection_status') events.push(event);
          queueMicrotask(() => replyHandler({ ok: true, event_id: event.event_id,
            active: appActive, run_id: runId }));
        }
      }; }
    },
    windows: { onFocusChanged: listener, async getAll() {
      windowReads++;
      return [{ id: 1, focused: true, tabs: [{ id: 1, active: true, url: 'https://example.com/private' }] }];
    } },
    tabs: { onActivated: listener, onUpdated: listener, onRemoved: listener },
    alarms: { create() {}, onAlarm: listener },
    action: { async setBadgeText({ text }) { badge = text; }, async setBadgeBackgroundColor() {} }
  };
  const context = vm.createContext({ chrome, crypto: { randomUUID }, URL, console,
    setTimeout, clearTimeout, setInterval() {}, structuredClone });
  const source = fs.readFileSync(path.join(__dirname, '../chrome_activity_tracker/extension/service_worker.js'), 'utf8');
  vm.runInContext(source, context);
  await vm.runInContext('work', context);
  assert.equal(badge, 'OFF');
  assert.equal(windowReads, 0);
  assert.equal(events.length, 0);
  const command = type => new Promise(resolve => messageHandler({ type }, {}, resolve));
  appActive = true;
  assert.equal((await command('status')).enabled, true);
  assert.equal(saved.state.domain, 'example.com');
  assert.equal((await command('stop')).enabled, false);
  assert.equal(saved.state.sessionId, null);
  await vm.runInContext('scheduleRefresh()', context);
  assert.equal(badge, 'OFF');
  assert.equal((await command('start')).enabled, true);
  appActive = false;
  assert.equal((await command('status')).enabled, false);
  assert.equal(saved.state.sessionId, null);
  assert.equal((await command('start')).enabled, false);
  appActive = true;
  runId = 'second';
  assert.equal((await command('status')).enabled, true);
  await command('stop');
  runId = 'third';
  assert.equal((await command('status')).enabled, true);
  assert.ok(events.every(event => !event.domain?.includes('/')));
});
