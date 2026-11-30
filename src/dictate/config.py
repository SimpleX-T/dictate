"""Settings, loaded from ~/.config/dictate/config.toml over built-in defaults."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "dictate"
CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "dictate/config.toml"
RUNTIME_DIR = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
SOCKET_PATH = RUNTIME_DIR / "dictate.sock"

SAMPLE_RATE = 16000


@dataclass
class Config:
    # "parakeet" (most accurate, default) or "moonshine" (~2x faster, a bit less robust)
    model: str = "parakeet"  # final text. parakeet | moonshine | whisper:<name|path>
    live_model: str = ""  # optional faster model for the live preview only ("" = same as model)
    beam_size: int = 1  # whisper only; 5 is slightly more accurate, ~2x slower
    vocab_prompt: str = ""  # whisper only: words/names to bias toward, e.g. "Celo, Sui, cUSD, Enugu"
    models_dir: str = str(DATA_DIR / "models")
    threads: int = 4

    # Hold the hotkey to talk, release to insert. Esc cancels. Quick presses and shortcuts
    # (any other key pressed while holding it, e.g. Ctrl+V) never start dictation.
    hotkey: str = "rightctrl"  # rightctrl | rightalt | capslock | menu | f13 ... | "" to disable
    hold_threshold: float = 0.5  # how long to hold before dictation starts (mic is open from the press)
    tap_handsfree: bool = False  # true = a quick tap starts hands-free mode, tap again to insert
    overlay_position: str = "bottom"  # bottom | top
    overlay_margin: int = 36

    # "overlay": live transcript in a floating panel, pasted all at once when you stop.
    # "stream":  type words straight into the focused app while you talk.
    mode: str = "overlay"
    block_seconds: float = 8.0  # overlay: merge phrases into blocks this long before decoding
    clean_fillers: bool = True  # overlay: drop um/uh and stutters ("a a a")
    stop_tail: float = 0.3  # keep recording this long after stop so the last word isn't cut
    insert_keys: str = "shift+insert"  # overlay paste keys: shift+insert | ctrl+v | ctrl+shift+v | type
    restore_clipboard: bool = True
    overlay_python: str = "/usr/bin/python3"  # needs python3-gi (GTK 3)

    # Stream mode: type words as soon as two consecutive partial decodes agree on them.
    # false = type each phrase only when you pause.
    stream_words: bool = True
    partial_interval: float = 0.5  # seconds of new audio before re-decoding the live phrase

    # Voice activity detection
    vad_threshold: float = 0.5
    min_silence: float = 0.5  # pause length that ends a phrase
    min_speech: float = 0.25
    max_phrase: float = 15.0  # force-split very long phrases to keep latency bounded

    # Output
    output: str = "type"  # "type" (ydotool keystrokes) or "paste" (clipboard + ctrl+v)
    key_delay_ms: int = 3
    key_hold_ms: int = 3
    trailing_space: bool = True  # add a space after each session so the next one flows on

    # Privacy: write transcripts to the service log (journalctl). Off = only timings and word counts.
    log_transcripts: bool = False

    # Feedback
    notify: bool = True
    live_preview: bool = True  # show the in-progress phrase in the notification
    sounds: bool = True
    start_sound: str = "/usr/share/sounds/freedesktop/stereo/device-added.oga"
    stop_sound: str = "/usr/share/sounds/freedesktop/stereo/device-removed.oga"

    # Audio source name for parecord (empty = system default mic)
    device: str = ""

    extra: dict = field(default_factory=dict, repr=False)


def load() -> Config:
    cfg = Config()
    if CONFIG_PATH.exists():
        with CONFIG_PATH.open("rb") as f:
            data = tomllib.load(f)
        known = {f.name for f in fields(Config)}
        for k, v in data.items():
            if k in known:
                setattr(cfg, k, v)
            else:
                cfg.extra[k] = v
    cfg.models_dir = os.path.expanduser(cfg.models_dir)
    return cfg
