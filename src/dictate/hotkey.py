"""Global hotkey via evdev (works on Wayland; needs read access to /dev/input, i.e. the
`input` group). Only reads events, never grabs the keyboard: the key still reaches
apps, and nothing but the hotkey/Esc is acted on. Key events are never logged.
"""

from __future__ import annotations

import fcntl
import glob
import os
import select
import struct
import threading
import time
from typing import Callable

EV_KEY = 1
KEY_ESC = 1
EVENT = struct.Struct("llHHi")  # struct input_event on 64-bit

KEYS = {
    "rightctrl": 97, "leftctrl": 29, "rightalt": 100, "leftalt": 56, "rightshift": 54,
    "capslock": 58, "rightmeta": 126, "menu": 127, "compose": 127, "scrolllock": 70, "pause": 119,
    "insert": 110, "f13": 183, "f14": 184, "f15": 185, "f16": 186,
}
LABELS = {"rightctrl": "Right Ctrl", "leftctrl": "Left Ctrl", "rightalt": "Right Alt", "leftalt": "Left Alt",
          "rightshift": "Right Shift", "capslock": "Caps Lock", "rightmeta": "Right Super", "menu": "Menu"}


def _ioc_read(nr: int, size: int) -> int:
    return (2 << 30) | (size << 16) | (ord("E") << 8) | nr


def _has_key(fd: int, code: int) -> bool:
    bits = bytearray(96)
    fcntl.ioctl(fd, _ioc_read(0x20 + EV_KEY, len(bits)), bits)  # EVIOCGBIT(EV_KEY)
    return bool(bits[code // 8] >> (code % 8) & 1)


def _name(fd: int) -> str:
    buf = bytearray(256)
    fcntl.ioctl(fd, _ioc_read(0x06, len(buf)), buf)  # EVIOCGNAME
    return buf.split(b"\0", 1)[0].decode(errors="replace")


class Hotkey(threading.Thread):
    """Calls on_key(code, pressed) for the hotkey and Esc; on_other() for any other key press."""

    def __init__(self, key: str, on_key: Callable[[int, bool], None], on_other: Callable[[], None], log=print):
        super().__init__(daemon=True)
        if key not in KEYS:
            raise ValueError(f"unknown hotkey {key!r}; choose from {sorted(KEYS)}")
        self.code = KEYS[key]
        self.on_key, self.on_other, self.log = on_key, on_other, log
        self.fds: dict[str, int] = {}

    def _scan(self) -> None:
        present = set(glob.glob("/dev/input/event*"))
        for path in list(self.fds):
            if path not in present:
                os.close(self.fds.pop(path))
        for path in sorted(present - set(self.fds)):
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError:
                continue
            try:
                # keyboards only (has A and the hotkey); skip ydotool's virtual device so our
                # own paste keystrokes never look like user input
                if _has_key(fd, 30) and _has_key(fd, self.code) and "ydotool" not in _name(fd).lower():
                    self.fds[path] = fd
                    self.log(f"[dictate] hotkey: watching {_name(fd)}")
                    continue
            except OSError:
                pass
            os.close(fd)

    def run(self) -> None:
        last_scan = 0.0
        while True:
            if time.monotonic() - last_scan > 3:  # pick up keyboards plugged in later
                self._scan()
                last_scan = time.monotonic()
            if not self.fds:
                time.sleep(1)
                continue
            by_fd = {fd: p for p, fd in self.fds.items()}
            r, _, _ = select.select(list(by_fd), [], [], 1.0)
            for fd in r:
                try:
                    data = os.read(fd, EVENT.size * 64)
                except OSError:
                    os.close(self.fds.pop(by_fd[fd]))
                    continue
                for i in range(0, len(data) - EVENT.size + 1, EVENT.size):
                    _, _, typ, code, val = EVENT.unpack_from(data, i)
                    if typ != EV_KEY or val == 2:  # ignore autorepeat
                        continue
                    try:
                        if code in (self.code, KEY_ESC):
                            self.on_key(code, val == 1)
                        elif val == 1:
                            self.on_other()
                    except Exception as e:
                        self.log(f"[dictate] hotkey handler error: {e!r}")
