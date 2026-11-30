"""Getting text into the focused window, plus notifications and sounds."""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
import unicodedata

from .config import RUNTIME_DIR, Config

_SMART = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": " - ", "…": "...", " ": " ",
})


def _ydotool_env() -> dict:
    env = dict(os.environ)
    if "YDOTOOL_SOCKET" not in env:
        sock = RUNTIME_DIR / ".ydotool_socket"
        if sock.exists():
            env["YDOTOOL_SOCKET"] = str(sock)
    return env


def to_ascii(text: str) -> tuple[str, bool]:
    """Return (text, is_pure_ascii) after normalising typographic punctuation."""
    text = text.translate(_SMART)
    if text.isascii():
        return text, True
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text, folded == text


class Typer:
    """Serialises text injection on a worker thread so decoding never waits on typing."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.env = _ydotool_env()
        self.q: queue.Queue[str | None] = queue.Queue()
        self.hold_until = 0.0
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def write(self, text: str) -> None:
        if text:
            self.q.put(text)

    def pause(self, seconds: float) -> None:
        self.hold_until = time.monotonic() + seconds

    def close(self) -> None:
        self.q.put(None)
        self.t.join()

    def _run(self) -> None:
        while (text := self.q.get()) is not None:
            if (wait := self.hold_until - time.monotonic()) > 0:
                time.sleep(wait)
            try:
                text, ascii_ok = to_ascii(text)
                if self.cfg.output == "paste" or not ascii_ok:
                    self._paste(text)
                else:
                    self._type(text)
            except Exception as e:  # never let a typing failure kill the session
                print(f"[dictate] output failed: {e}", flush=True)

    def _type(self, text: str) -> None:
        subprocess.run(
            ["ydotool", "type", "-d", str(self.cfg.key_delay_ms), "-H", str(self.cfg.key_hold_ms), "-f", "-"],
            input=text.encode(), env=self.env, check=True, capture_output=True,
        )

    def _paste(self, text: str) -> None:
        if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
            subprocess.run(["wl-copy"], input=text.encode(), check=True)
        else:
            subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode(), check=True)
        # ctrl down, v down, v up, ctrl up (evdev keycodes 29=LEFTCTRL, 47=V)
        subprocess.run(["ydotool", "key", "29:1", "47:1", "47:0", "29:0"], env=self.env, check=True,
                       capture_output=True)


class PrintTyper:
    """Stand-in used by `dictate simulate`: shows exactly what would be typed."""

    def __init__(self):
        self.out: list[str] = []

    def write(self, text: str) -> None:
        if text:
            self.out.append(text)
            print(f"  [type] {text!r}", flush=True)

    def close(self) -> None:
        pass


class Notifier:
    def __init__(self, cfg: Config):
        self.enabled = cfg.notify and shutil.which("notify-send") is not None
        self.id: str | None = None
        self.last = None

    def show(self, title: str, body: str = "", icon: str = "audio-input-microphone", timeout_ms: int = 0) -> None:
        if not self.enabled or (title, body) == self.last:
            return
        self.last = (title, body)
        cmd = ["notify-send", "-a", "Dictate", "-i", icon, "-p", "-e", "-u", "low"]
        if timeout_ms:
            cmd += ["-t", str(timeout_ms)]
        if self.id:
            cmd += ["-r", self.id]
        cmd += [title, body]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout.strip()
            if out.isdigit():
                self.id = out
        except Exception:
            pass


def play(path: str, enabled: bool) -> None:
    if enabled and path and os.path.exists(path) and shutil.which("paplay"):
        subprocess.Popen(["paplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
