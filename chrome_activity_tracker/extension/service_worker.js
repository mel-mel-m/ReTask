const NATIVE_HOST = "com.thesoro.activity_tracker";
const STORAGE_KEY = "website_tracker_durable_v2";
const CHECKPOINT_MS = 5000;
let state = { domain: null, startedAt: null, lastSeen: null, sessionId: null,
  windowId: null, tabId: null, focused: false };
let pending = [];
// 응답 대기가 관측을 막지 않도록 상태 갱신은 work, 전송은 delivery로 따로 관리한다.
let port = null;
let replies = new Map();
let work = Promise.resolve();
let delivery = null;
let appActive = false;
let runId = null;
let pausedRun = null;
let enabled = false;

function emptyState() {
  return { domain: null, startedAt: null, lastSeen: null, sessionId: null,
    windowId: null, tabId: null, focused: false };
}

function getDomain(url) {
  try {
    const parsed = new URL(url);
    return ["http:", "https:"].includes(parsed.protocol) ? parsed.hostname.toLowerCase() : null;
  } catch {
    return null;
  }
}

async function persist() {
  // 미전송 이벤트와 세션을 함께 저장해 서비스 워커가 재시작돼도 이어서 처리한다.
  await chrome.storage.local.set({ [STORAGE_KEY]: { state, pending, pausedRun } });
}

function connect() {
  if (port) return port;
  const connection = chrome.runtime.connectNative(NATIVE_HOST);
  port = connection;
  connection.onMessage.addListener(reply => {
    const handler = replies.get(reply.event_id);
    if (handler) handler(reply);
  });
  connection.onDisconnect.addListener(() => {
    const message = chrome.runtime.lastError?.message || "Native host disconnected";
    if (port === connection) port = null;
    for (const handler of replies.values()) handler({ ok: false, error: message });
    replies.clear();
  });
  return connection;
}

function send(event, fullReply = false) {
  return new Promise(resolve => {
    const finish = reply => {
      clearTimeout(timeout);
      replies.delete(event.event_id);
      resolve(fullReply ? reply : reply.ok === true);
    };
    const timeout = setTimeout(() => finish({ ok: false }), 5000);
    replies.set(event.event_id, finish);
    try {
      connect().postMessage(event);
    } catch (error) {
      console.warn("Native host:", error.message);
      finish({ ok: false });
    }
  });
}

function deliver() {
  // 동시에 여러 전송 루프가 같은 대기열을 처리하지 않게 한다.
  if (delivery) return;
  delivery = (async () => {
    while (pending.length) {
      const event = pending[0];
      if (!await send(event)) return;
      work = work.then(async () => {
        if (pending[0]?.event_id === event.event_id) pending.shift();
        await persist();
      });
      await work;
    }
  })().catch(error => console.error("Activity delivery:", error))
    .finally(() => { delivery = null; });
}

function checkpoint(now, action = "checkpoint") {
  if (!state.sessionId) return;
  state.lastSeen = Math.max(state.lastSeen, now);
  pending.push({
    type: "website_activity", event_id: crypto.randomUUID(),
    session_id: state.sessionId, action, domain: state.domain,
    started_at_ms: state.startedAt, last_seen_ms: state.lastSeen,
    duration_sec: (state.lastSeen - state.startedAt) / 1000
  });
}

async function refresh(snapshot = null, observedAt = null) {
  const previousRun = runId;
  const status = await send({ type: "collection_status", event_id: crypto.randomUUID() }, true);
  appActive = status.ok === true && status.active === true;
  runId = status.run_id || null;
  const nextEnabled = appActive && pausedRun !== runId;
  if (!nextEnabled || previousRun !== runId) {
    // 마지막으로 확인한 시각에 세션을 닫아 수집이 중지된 시간을 제외한다.
    checkpoint(state.lastSeen, "end");
    state = emptyState();
  }
  enabled = nextEnabled;
  await chrome.action.setBadgeText({ text: enabled ? "ON" : "OFF" });
  await chrome.action.setBadgeBackgroundColor({ color: enabled ? "#237a3b" : "#666666" });
  if (!enabled) {
    await persist();
    deliver();
    return;
  }
  const windows = snapshot || await chrome.windows.getAll({ populate: true });
  const focused = windows.find(window => window.focused);
  const tab = focused?.tabs?.find(tab => tab.active);
  const domain = tab ? getDomain(tab.url || tab.pendingUrl || "") : null;
  const now = observedAt ?? Date.now();
  const changed = state.windowId !== (focused?.id ?? null) || state.domain !== domain ||
    state.tabId !== (tab?.id ?? null) || state.focused !== Boolean(focused);
  if (changed) {
    checkpoint(now, "end");
    state = {
      domain, focused: Boolean(focused), windowId: focused?.id ?? null,
      tabId: tab?.id ?? null, startedAt: domain && focused ? now : null,
      lastSeen: domain && focused ? now : null,
      sessionId: domain && focused ? crypto.randomUUID() : null
    };
    checkpoint(now, "start");
  } else {
    checkpoint(now);
  }
  // 이전 세션 종료와 새 세션 시작을 먼저 저장한 뒤 호스트 전송을 시도한다.
  await persist();
  deliver();
}

function scheduleRefresh() {
  // 탭·포커스 이벤트가 겹쳐도 상태 갱신 순서가 뒤집히지 않도록 직렬로 처리한다.
  work = work.then(async () => {
    await refresh();
  }).catch(error => console.error("Activity checkpoint:", error));
  return work;
}

async function initialize() {
  const saved = (await chrome.storage.local.get(STORAGE_KEY))[STORAGE_KEY];
  pending = saved?.pending || [];
  pausedRun = saved?.pausedRun || null;
  if (saved?.state?.sessionId) {
    state = saved.state;
    // 비정상 종료로 열린 세션은 마지막 저장된 관측 시각에 닫는다.
    checkpoint(state.lastSeen, "end");
  }
  state = { domain: null, startedAt: null, lastSeen: null, sessionId: null,
    windowId: null, tabId: null, focused: false };
  connect();
  await persist();
  await refresh();
}

work = initialize().catch(console.error);
chrome.tabs.onActivated.addListener(scheduleRefresh);
chrome.tabs.onUpdated.addListener((_id, change) => {
  if (change.url || change.status === "complete") scheduleRefresh();
});
chrome.windows.onFocusChanged.addListener(scheduleRefresh);
chrome.tabs.onRemoved.addListener(scheduleRefresh);
chrome.alarms.create("reconcile", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(scheduleRefresh);
setInterval(scheduleRefresh, CHECKPOINT_MS);

chrome.runtime.onMessage.addListener((message, _sender, respond) => {
  if (!["status", "start", "stop"].includes(message?.type)) return;
  work = work.then(async () => {
    if (message.type === "stop") {
      checkpoint(Date.now(), "end");
      state = emptyState();
      pausedRun = runId;
    } else if (message.type === "start") {
      pausedRun = null;
    }
    await refresh();
    respond({ enabled, appActive });
  }).catch(error => { respond({ enabled: false, appActive: false, error: error.message }); });
  return true;
});
