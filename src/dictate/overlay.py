"""Daemon side of the floating panel + one-shot insertion of the final text."""

from __future__ import annotations

import fcntl
import glob
import json
import os
import select
import subprocess
import threading
import time
from pathlib import Path

from .config import Config
from .output import _ydotool_env

UI = Path(__file__).with_name("overlay_ui.py")


class Overlay:
    """Keeps one GTK panel process alive; all methods are fire-and-forget and thread-safe."""

    def __init__(self, cfg: Config, log=print):
        self.cfg, self.log = cfg, log
        self.p: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.seq = 0
        self._ensure()

    def _ensure(self) -> bool:
        if self.p and self.p.poll() is None:
            return True
        env = dict(os.environ, GDK_BACKEND="x11",  # XWayland: lets the panel stay unfocusable
                   DICTATE_POSITION=self.cfg.overlay_position, DICTATE_MARGIN=str(self.cfg.overlay_margin))
        try:
            self.p = subprocess.Popen([self.cfg.overlay_python, "-I", str(UI)], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, env=env, bufsize=0)
            return True
        except OSError as e:
            self.log(f"[dictate] overlay unavailable: {e}")
            self.p = None
            return False

    def send(self, **m) -> None:
        with self.lock:
            if not self._ensure():
                return
            try:
                self.p.stdin.write((json.dumps(m) + "\n").encode())
            except (BrokenPipeError, OSError):
                self.p = None

    # view interface used by sessions
    def begin(self) -> None: self.send(t="begin")
    def show(self, hint: str) -> None: self.send(t="show", hint=hint)
    def hint(self, hint: str) -> None: self.send(t="hint", hint=hint)
    def text(self, final: str, live: str) -> None: self.send(t="text", final=final, live=live)
    def level(self, v: float) -> None: self.send(t="level", v=round(v, 4))
    def state(self, s: str) -> None: self.send(t="state", s=s)

    def set_clipboard(self, text: str, timeout: float = 2.0) -> bool:
        """Ask the panel process to own the clipboard; wait for its ack."""
        self.seq += 1
        want = self.seq
        self.send(t="clip", text=text, id=want)
        if not self.p:
            return False
        end = time.monotonic() + timeout
        fd = self.p.stdout.fileno()
        buf = b""
        while time.monotonic() < end:
            r, _, _ = select.select([fd], [], [], max(0.0, end - time.monotonic()))
            if not r:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            buf += chunk
            for line in buf.split(b"\n"):
                try:
                    if json.loads(line).get("ok") == want:
                        return True
                except ValueError:
                    pass
        return False

    def restore_clipboard(self) -> None:
        self.send(t="restore")


# ------------------------------------------------------------- key handling
_MODS = (29, 97, 42, 54, 56, 100, 125, 126)  # ctrl, shift, alt, super (left/right)
_EVIOCGKEY = (2 << 30) | (96 << 16) | (ord("E") << 8) | 0x18


def _keyboards() -> list[str]:
    devs = glob.glob("/dev/input/by-path/*-event-kbd") + glob.glob("/dev/input/by-id/*-event-kbd")
    return sorted({os.path.realpath(d) for d in devs})


def wait_modifiers_released(timeout: float = 1.5) -> None:
    """Block until no physical modifier is held, so our paste keys aren't combined
    with the Super/Alt the user is still holding from the shortcut."""
    end = time.monotonic() + timeout
    fds = []
    for d in _keyboards():
        try:
            fds.append(os.open(d, os.O_RDONLY | os.O_NONBLOCK))
        except OSError:
            pass
    if not fds:
        time.sleep(0.35)
        return
    try:
        while time.monotonic() < end:
            held = False
            for fd in fds:
                buf = bytearray(96)
                try:
                    fcntl.ioctl(fd, _EVIOCGKEY, buf)
                except OSError:
                    continue
                if any(buf[k // 8] >> (k % 8) & 1 for k in _MODS):
                    held = True
                    break
            if not held:
                return
            time.sleep(0.02)
    finally:
        for fd in fds:
            os.close(fd)


_COMBOS = {
    "shift+insert": ["42:1", "110:1", "110:0", "42:0"],
    "ctrl+v": ["29:1", "47:1", "47:0", "29:0"],
    "ctrl+shift+v": ["29:1", "42:1", "47:1", "47:0", "42:0", "29:0"],
}


def insert(text: str, cfg: Config, overlay: Overlay | None, log=print) -> None:
    env = _ydotool_env()
    wait_modifiers_released()
    keys = _COMBOS.get(cfg.insert_keys)
    if keys and overlay and overlay.set_clipboard(text):
        time.sleep(0.05)  # let the selection-ownership change propagate to Wayland
        subprocess.run(["ydotool", "key", *keys], env=env, capture_output=True)
        if cfg.restore_clipboard:
            threading.Timer(1.0, overlay.restore_clipboard).start()
        return
    if keys:
        log("[dictate] clipboard unavailable, typing instead")
    subprocess.run(["ydotool", "type", "-d", str(cfg.key_delay_ms), "-H", str(cfg.key_hold_ms), "-f", "-"],
                   input=text.encode(), env=env, capture_output=True)
