import json
import os
import sys
from pathlib import Path
import winreg

HOST_NAME = "com.thesoro.activity_tracker"
HERE = Path(__file__).resolve().parent
HOST_SCRIPT = HERE / "host.py"
MANIFEST_PATH = HERE / f"{HOST_NAME}.json"

# Chrome은 PyInstaller로 만든 실행 파일을 시작한다.
# Native Messaging은 표준 입출력으로 통신하므로 콘솔 입출력을 지원해야 한다.
PYTHON = str(HERE / "dist" / "host.exe")

manifest = {
    "name": HOST_NAME,
    "description": "Local bridge for Activity Website Tracker",
    "path": PYTHON,
    "type": "stdio",
    "allowed_origins": [
        # 압축해제 확장을 로드한 뒤 chrome://extensions에 표시되는 ID로 바꾼다.
        "chrome-extension://REPLACE_WITH_EXTENSION_ID/"
    ],
}

MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

key_path = rf"Software\Google\Chrome\NativeMessagingHosts\{HOST_NAME}"
with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
    winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(MANIFEST_PATH))

print("Native host manifest created:", MANIFEST_PATH)
print()
print("Next:")
print("1. Open chrome://extensions and copy this extension's ID.")
print("2. Edit the manifest file and replace REPLACE_WITH_EXTENSION_ID.")
print("3. Reload the extension.")
print("4. Keep this native_host folder in its current location.")
print()
print("Python executable:", PYTHON)
