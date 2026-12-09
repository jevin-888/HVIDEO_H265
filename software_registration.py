"""Machine-bound online registration. Only the cloud holds the signing key."""
import base64
import hashlib
import json
import platform
import threading
import time
import urllib.request
import uuid
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

CLOUD_URL = "http://60.205.127.117:8080"
PUBLIC_KEY = "OW/EBFolccAAyW09ajnzqqZPc450/2a6n/N26UoyiZk="


def machine_code():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                        winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
        identity = winreg.QueryValueEx(key, "MachineGuid")[0]
    if not identity:
        raise RuntimeError("无法读取电脑机器码")
    digest = hashlib.sha256(("hvideo-h265:" + identity.lower()).encode()).hexdigest()[:32].upper()
    return "-".join(digest[i:i + 4] for i in range(0, 32, 4))


def verify_response(response, machine, nonce, now=None):
    value = dict(response)
    signature = base64.b64decode(value.pop("signature"), validate=True)
    Ed25519PublicKey.from_public_bytes(base64.b64decode(PUBLIC_KEY)).verify(
        signature, json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
    now = time.time() if now is None else now
    if (value["product"] != "hvideo-h265" or value["machineCode"] != machine or value["nonce"] != nonce
            or value["status"] not in ("active", "pending", "expired")
            or abs(value["serverTime"] - now) > 120
            or not value["serverTime"] <= value["leaseUntil"] <= value["serverTime"] + 300
            or (value["expiresAt"] and value["leaseUntil"] > value["expiresAt"] and value["status"] == "active")):
        raise ValueError("授权响应无效，请检查电脑时间")
    return value


class Registration:
    def __init__(self, version):
        self.version = version
        self.machine = machine_code()
        self._lock = threading.Lock()
        self._deadline = 0.0
        self._wall_deadline = 0.0
        self._last_wall = 0.0
        self._next_refresh = 0.0
        self._message = "尚未连接注册服务器"

    def active(self):
        now = time.time()
        if now < self._last_wall - 2:
            self._deadline = 0
        self._last_wall = now
        return time.monotonic() < self._deadline and now < self._wall_deadline

    def status(self):
        if self.active():
            return self._message
        return self._message if self._deadline == 0 else "授权验证已过期，请连接网络刷新"

    def refresh(self, force=False):
        with self._lock:
            if not force and time.monotonic() < self._next_refresh:
                return
            self._next_refresh = time.monotonic() + 30
            nonce = str(uuid.uuid4())
            request = urllib.request.Request(CLOUD_URL + "/api/h265/resolve", data=json.dumps({
                "machineCode": self.machine, "deviceName": platform.node(),
                "appVersion": self.version, "nonce": nonce}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    envelope = json.loads(response.read(65537))
                if envelope.get("code") != 0:
                    raise ValueError("云端拒绝注册请求")
                value = verify_response(envelope["data"], self.machine, nonce)
                if value["status"] == "active":
                    remaining = max(0, min(value["leaseUntil"] - time.time(), value["leaseUntil"] - value["serverTime"]))
                    self._deadline = time.monotonic() + remaining
                    self._wall_deadline = value["leaseUntil"]
                    expiry = time.strftime("%Y-%m-%d %H:%M", time.localtime(value["expiresAt"])) if value["expiresAt"] else "永久"
                    self._message = "已注册 · " + expiry
                else:
                    self._deadline = 0
                    self._message = "授权已到期，请联系管理员续期" if value["status"] == "expired" else "未授权或已停用，请联系管理员"
            except Exception:
                if not self.active():
                    self._deadline = 0
                    self._message = "注册验证失败，请检查网络与电脑时间后刷新"

    def require(self):
        self.refresh()
        if not self.active():
            raise RuntimeError(self.status() + "；机器码：" + self.machine)


def add_registration_controls(root, parent, registration):
    """All Tk access stays on the UI thread; network requests run in a daemon."""
    import tkinter as tk
    from tkinter import ttk
    import webbrowser
    status = tk.StringVar(value=registration.status())
    busy = threading.Event()
    dialog = None

    def refresh():
        if not busy.is_set():
            busy.set()
            def work():
                try:
                    registration.refresh(force=True)
                finally:
                    busy.clear()
            threading.Thread(target=work, daemon=True).start()

    def show():
        nonlocal dialog
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            return
        dialog = tk.Toplevel(root)
        dialog.title("软件注册")
        dialog.resizable(False, False)
        ttk.Label(dialog, text="将机器码提供给云端管理员，授权后点击刷新。").pack(padx=20, pady=(20, 8))
        code = ttk.Entry(dialog, width=48)
        code.insert(0, registration.machine)
        code.configure(state="readonly")
        code.pack(padx=20, pady=8)
        def copy():
            root.clipboard_clear()
            root.clipboard_append(registration.machine)
        ttk.Button(dialog, text="复制机器码", command=copy).pack(pady=4)
        ttk.Label(dialog, textvariable=status).pack(padx=20, pady=8)
        ttk.Button(dialog, text="刷新注册状态", command=refresh).pack(pady=4)
        ttk.Button(dialog, text="软件下载", command=lambda: webbrowser.open(CLOUD_URL + "/h265")).pack(pady=(4, 16))

    ttk.Button(parent, text="软件注册", command=show).pack(side="left", padx=4)
    ttk.Label(parent, textvariable=status).pack(side="left", padx=4)
    def poll():
        status.set("正在验证注册…" if busy.is_set() else registration.status())
        root.after(1000, poll)
    def heartbeat():
        refresh()
        root.after(60000, heartbeat)
    poll()
    heartbeat()
