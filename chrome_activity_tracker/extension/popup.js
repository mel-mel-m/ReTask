async function update(type = "status") {
  const start = document.getElementById("start");
  const stop = document.getElementById("stop");
  start.disabled = stop.disabled = true;
  try {
    const result = await chrome.runtime.sendMessage({ type });
    document.getElementById("status").textContent = result.enabled
      ? "웹 활동 수집 중" : result.appActive
        ? "웹 활동 수집 중지됨" : "앱에서 수집 시작을 눌러주세요. 연결되지 않으면 네이티브 호스트를 확인하세요.";
    start.disabled = !result.appActive || result.enabled;
    stop.disabled = !result.enabled;
  } catch {
    document.getElementById("status").textContent = "확장 프로그램 연결 실패. 확장 프로그램을 다시 로드하세요.";
  }
}
document.getElementById("start").addEventListener("click", () => update("start"));
document.getElementById("stop").addEventListener("click", () => update("stop"));
update();
