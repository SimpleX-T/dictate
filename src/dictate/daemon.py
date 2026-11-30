"""Long-running service: keeps the model in RAM, owns the hotkey, listens on a Unix socket."""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import threading
import time

from . import config
from .engine import Engine
from .hotkey import KEY_ESC, LABELS, Hotkey
from .output import Notifier, Typer, play
from .overlay import Overlay, insert
from .session import MicSource, OverlaySession, Session, StreamSession

KB_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/dictate/"


def log(msg: str) -> None:
    print(msg, flush=True)


def gnome_shortcut_label() -> str:
    try:
        b = subprocess.run(["gsettings", "get", f"org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:{KB_PATH}",
                            "binding"], capture_output=True, text=True, timeout=2).stdout.strip().strip("'")
    except Exception:
        return ""
    mods = re.findall(r"<(\w+)>", b)
    key = re.sub(r"<\w+>", "", b)
    names = {"Primary": "Ctrl", "Control": "Ctrl"}
    return "+".join([names.get(m, m) for m in mods] + [key.upper() if len(key) == 1 else key.title()]) if key else ""


class Daemon:
    def __init__(self):
        self.cfg = config.load()
        t = time.monotonic()
        self.engine = Engine(self.cfg)
        lm = self.cfg.live_model
        self.live_engine = Engine(self.cfg, lm) if lm and lm != self.cfg.model else None
        log(f"[dictate] {self.cfg.model} (+live {lm or 'same'}) loaded in {time.monotonic()-t:.1f}s, "
            f"mode={self.cfg.mode}")
        self.overlay = Overlay(self.cfg, log) if self.cfg.mode == "overlay" or self.cfg.live_preview else None
        self.key_label = LABELS.get(self.cfg.hotkey, self.cfg.hotkey.title())
        self.shortcut = gnome_shortcut_label()
        self.lock = threading.RLock()
        self.session: Session | None = None
        self.revealed = False
        # hotkey state
        self.trigger = ""  # "hold" | "handsfree" | "shortcut"
        self.key_down = False
        self.press_t = 0.0
        self.swallow_up = False
        if self.cfg.hotkey:
            try:
                Hotkey(self.cfg.hotkey, self.on_key, self.on_other_key, log).start()
                log(f"[dictate] hotkey: hold {self.key_label} {self.cfg.hold_threshold}s to talk"
                    + (", tap for hands-free" if self.cfg.tap_handsfree else ""))
            except Exception as e:
                log(f"[dictate] hotkey disabled: {e}")

    # ------------------------------------------------------------ session control
    def start(self, reveal: bool = True, trigger: str = "shortcut") -> str:
        with self.lock:
            if self.session:
                return "already recording"
            src = MicSource(self.cfg, on_level=self.overlay.level if self.overlay else None)
            if self.overlay:
                self.overlay.begin()
            if self.cfg.mode == "overlay":
                s: Session = OverlaySession(self.cfg, self.engine, src, self.overlay, log, self.live_engine)
            else:
                s = StreamSession(self.cfg, self.engine, src, Typer(self.cfg), self.overlay, log, self.live_engine)
            s.silent = False
            s.stopping = False
            self.session, self.trigger, self.revealed = s, trigger, False
            threading.Thread(target=self._run, args=(s,), daemon=True).start()
            if reveal:
                self.reveal()
            return "recording"

    def hint(self) -> str:
        if self.trigger == "hold":
            return "Listening… release to insert"
        if self.trigger == "handsfree":
            return f"Hands-free · tap {self.key_label} to insert, Esc to cancel"
        return f"Listening… {self.shortcut or 'run dictate toggle'} to insert"

    def reveal(self) -> None:
        with self.lock:
            if not self.session or self.revealed:
                if self.session and self.overlay:
                    self.overlay.hint(self.hint())
                return
            self.revealed = True
            play(self.cfg.start_sound, self.cfg.sounds)
            if self.overlay:
                self.overlay.show(self.hint())
            log(f"[dictate] ● recording ({self.trigger})")

    def _run(self, s: Session) -> None:
        ov = self.overlay
        try:
            text = s.run()
            if s.silent:
                return
            shown = repr(text) if self.cfg.log_transcripts else f"{len(text.split())} words"
            log(f"[dictate] ■ {'cancelled' if s.cancelled else 'done'}: {shown}")
            if s.cancelled:
                ov and ov.state("cancel")
            elif not text.strip():
                ov and ov.state("empty")
            elif isinstance(s, OverlaySession):
                ov.text(text, "")
                insert(text + (" " if self.cfg.trailing_space else ""), self.cfg, ov, log)
                ov.state("done")
            else:
                ov and ov.state("done")
        except Exception as e:
            log(f"[dictate] session error: {type(e).__name__}: {e}")
            if ov:
                ov.text(str(e), "")
                ov.state("error")
            else:
                Notifier(self.cfg).show("Dictation error", str(e), "dialog-error", 4000)
        finally:
            with self.lock:
                if self.session is s:
                    self.session = None

    def stop(self, cancel: bool = False, silent: bool = False) -> str:
        with self.lock:
            s = self.session
            if not s:
                return "idle"
            s.silent = silent
            s.stopping = True
            if not silent:
                play(self.cfg.stop_sound, self.cfg.sounds)
                if self.overlay and not cancel:
                    self.overlay.state("processing")
            elif self.overlay:
                self.overlay.state("hide")
            s.stop(cancel)
            self.session = None if silent else s  # a silent abort frees the slot immediately
        return "cancelling" if cancel else "stopping"

    def toggle(self) -> str:
        with self.lock:
            busy = self.session is not None
        return self.stop() if busy else self.start()

    # ------------------------------------------------------------ hotkey
    def on_key(self, code: int, down: bool) -> None:
        with self.lock:
            now = time.monotonic()
            if code == KEY_ESC:
                if down and self.session and self.revealed:
                    self.stop(cancel=True)
                return
            if self.session and self.session.stopping:  # still transcribing the last one
                self.key_down = down
                self.swallow_up = False
                return
            if down:
                self.key_down = True
                if self.session and self.session.cancelled is False and self.trigger in ("handsfree", "shortcut") \
                        and self.revealed:
                    self.swallow_up = True  # this press finishes a hands-free session
                    self.stop()
                    return
                if not self.session:
                    # Open the mic immediately so no speech is lost, but stay invisible until
                    # we know it's a dictation hold rather than a Ctrl+<key> shortcut.
                    self.start(reveal=False, trigger="hold")
                    self.press_t = now
                    s = self.session
                    threading.Timer(self.cfg.hold_threshold, self._held, args=(s,)).start()
                return
            # key up
            self.key_down = False
            if self.swallow_up:
                self.swallow_up = False
                return
            if not self.session or self.trigger != "hold":
                return
            if self.revealed:
                self.stop()  # end of a real hold: transcribe and insert
            elif self.cfg.tap_handsfree and now - self.press_t < self.cfg.hold_threshold:
                self.trigger = "handsfree"  # a tap: keep listening hands-free
                self.reveal()
            else:
                self.stop(cancel=True, silent=True)  # quick press: not dictation, drop it quietly

    def _held(self, s: Session) -> None:
        with self.lock:
            if self.session is s and self.key_down and self.trigger == "hold":
                self.reveal()

    def on_other_key(self) -> None:
        with self.lock:
            # Another key while the hotkey is held: it's a Ctrl shortcut, not dictation.
            if self.session and self.trigger == "hold" and self.key_down:
                self.stop(cancel=True, silent=not self.revealed)
                self.swallow_up = True

    # ------------------------------------------------------------ server
    def handle(self, cmd: str) -> str:
        match cmd:
            case "toggle": return self.toggle()
            case "start": return self.start()
            case "stop": return self.stop()
            case "cancel": return self.stop(cancel=True)
            case "status": return "recording" if self.session else "idle"
            case _: return f"unknown command {cmd!r}"

    def serve(self) -> None:
        path = config.SOCKET_PATH
        if path.exists():
            path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(path))
        os.chmod(path, 0o600)
        srv.listen(8)
        signal.signal(signal.SIGTERM, lambda *_: (path.unlink(missing_ok=True), os._exit(0)))
        log(f"[dictate] listening on {path}")
        while True:
            conn, _ = srv.accept()
            with conn:
                try:
                    cmd = conn.recv(64).decode().strip()
                    conn.sendall(self.handle(cmd).encode())
                except Exception as e:
                    log(f"[dictate] bad request: {e!r}")


def main() -> None:
    Daemon().serve()
