"""dictate — local streaming dictation.

  dictate toggle | start | stop | cancel | status   talk to the running daemon
  dictate daemon                                     run the service (systemd does this)
  dictate simulate FILE.wav [--fast] [--stream]      run a wav through the pipeline, print the result
  dictate preview                                    show the floating panel with sample text

  Teach it your voice:
  dictate enroll [prompts.txt]                       read sentences aloud to build your voice dataset
  dictate bench [MODEL ...]                          word error rate + speed of models on your voice
  dictate train [--base small|turbo] [--epochs 4]    fine-tune Whisper on your voice (CPU, LoRA)
  dictate export-data [out.zip]                      zip your recordings for the Colab notebook
  dictate import-model MODEL.zip [name]              install the model the notebook produced
"""

from __future__ import annotations

import socket
import subprocess
import sys

from . import config


def send(cmd: str) -> int:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(str(config.SOCKET_PATH))
    except OSError:
        msg = "Dictate daemon isn't running. Start it: systemctl --user start dictate"
        print(msg, file=sys.stderr)
        subprocess.run(["notify-send", "-a", "Dictate", "-i", "dialog-error", "-e", "Dictate", msg])
        return 1
    with s:
        s.sendall(cmd.encode())
        print(s.recv(256).decode())
    return 0


def simulate(path: str, realtime: bool, mode: str | None) -> int:
    import time

    from .engine import Engine
    from .output import PrintTyper
    from .session import OverlaySession, StreamSession, WavSource

    cfg = config.load()
    cfg.mode = mode or cfg.mode
    cfg.log_transcripts = True  # a dry run is for looking at the text
    t = time.monotonic()
    eng = Engine(cfg)
    print(f"model {cfg.model} loaded in {time.monotonic()-t:.1f}s; {cfg.mode} mode; streaming {path}")
    t = time.monotonic()
    src = WavSource(path, realtime)
    if cfg.mode == "overlay":
        out = OverlaySession(cfg, eng, src).run()
    else:
        out = StreamSession(cfg, eng, src, PrintTyper()).run()
    print(f"\nresult ({time.monotonic()-t:.1f}s): {out!r}")
    return 0


def preview() -> int:
    """Show the panel with sample text, to check it looks right."""
    import time

    from .overlay import Overlay

    ov = Overlay(config.load())
    ov.show("Super+Alt+D")
    words = "So this is what the floating transcript panel looks like while you talk".split()
    for i in range(1, len(words) + 1):
        ov.level(0.02 + 0.03 * (i % 3))
        ov.text(" ".join(words[:max(0, i - 3)]), " ".join(words[max(0, i - 3):i]))
        time.sleep(0.25)
    ov.state("processing")
    time.sleep(1.2)
    ov.state("done")
    time.sleep(1.6)
    return 0


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__)
        sys.exit(0)
    cmd = args[0]
    if cmd == "daemon":
        from .daemon import main as d
        d()
    elif cmd == "simulate" and len(args) >= 2:
        mode = "stream" if "--stream" in args else "overlay" if "--overlay" in args else None
        sys.exit(simulate(args[1], "--fast" not in args, mode))
    elif cmd == "enroll":
        from .voice import enroll
        sys.exit(enroll(args[1] if len(args) > 1 else None))
    elif cmd == "bench":
        from .voice import bench
        split = "all" if "--all" in args else "test"
        models = [a for a in args[1:] if not a.startswith("--")] or \
            ["parakeet", "whisper:small", "whisper:distil-large-v3", "whisper:turbo"]
        sys.exit(bench(models, split))
    elif cmd == "export-data":
        from .voice import export_data
        sys.exit(export_data(args[1] if len(args) > 1 else None))
    elif cmd == "import-model" and len(args) >= 2:
        from .voice import import_model
        sys.exit(import_model(args[1], args[2] if len(args) > 2 else "my-voice"))
    elif cmd == "train":
        from .train import main as train
        sys.exit(train(args[1:]))
    elif cmd == "preview":
        sys.exit(preview())
    elif cmd in ("toggle", "start", "stop", "cancel", "status"):
        sys.exit(send(cmd))
    else:
        print(__doc__)
        sys.exit(2)
