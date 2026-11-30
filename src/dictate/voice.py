"""Your voice data: record prompted sentences (`dictate enroll`) and score models on them
(`dictate bench`). Everything stays in ~/.local/share/dictate/voice.

Layout:
  voice/clips/0001.wav        16 kHz mono, trimmed to the speech
  voice/metadata.jsonl        {"id","file","text","split","dur"} one per line (last entry per id wins)
Every 6th prompt goes to the "test" split and is never trained on, so bench numbers stay honest.
"""

from __future__ import annotations

import json
import os
import re
import select
import sys
import termios
import time
import tty
import wave
from pathlib import Path

import numpy as np

from . import config
from .config import SAMPLE_RATE

VOICE_DIR = config.DATA_DIR / "voice"
CLIPS = VOICE_DIR / "clips"
META = VOICE_DIR / "metadata.jsonl"
PROMPTS = Path(__file__).with_name("data") / "prompts.txt"


# ------------------------------------------------------------------ dataset
def load_meta() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if META.exists():
        for line in META.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("deleted"):
                    out.pop(r["id"], None)
                else:
                    out[r["id"]] = r
    return out


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


# ------------------------------------------------------------------ text scoring
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + num_words(n % 100))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            return num_words(n // div) + " " + name + ("" if rest == 0 else (" and " if rest < 100 else " ") + num_words(rest))
    return str(n)


_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
        "twelve": "twelfth"}


def _ordinal(n: int) -> str:
    w = num_words(n).split()
    last = w[-1]
    w[-1] = _ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " " + " ".join(w) + " "


def normalize(t: str) -> list[str]:
    """Lowercase words with numbers spelled out and punctuation gone, so '2:30 p.m.' == 'two thirty pm'."""
    t = re.sub(r"₦\s?([\d,.]+)", r"\1 naira", t.lower())
    t = t.replace("₦", " naira ").replace("%", " percent ").replace("&", " and ")
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(r"(\d+):(\d\d)", lambda m: f"{m.group(1)} {'' if m.group(2) == '00' else m.group(2)}", t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(int(m.group(1))), t)
    t = re.sub(r"\d+", lambda m: " " + num_words(int(m.group())) + " ", t)
    t = re.sub(r"\b([a-z])\.(?=[a-z]\.)", r"\1", t).replace("a.m.", "am").replace("p.m.", "pm")
    t = t.replace("-", " ")
    t = re.sub(r"[^\w' ]", " ", t)
    t = t.replace(" and ", " ").replace("'", "")  # "three hundred and five" vs "three hundred five"
    return t.split()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


# ------------------------------------------------------------------ recording
class _Keys:
    """Single-keypress input without Enter."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *a):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def get(self, timeout: float | None = None) -> str | None:
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1) if r else None


def _meter(rms: float) -> str:
    db = 20 * np.log10(rms + 1e-6)
    n = int(max(0, min(1, (db + 55) / 40)) * 24)
    return "▮" * n + "·" * (24 - n)


def record_one(cfg, keys: _Keys) -> np.ndarray | None:
    """Record until ~1.2 s of silence after speech (or a keypress). Returns trimmed audio."""
    from .engine import new_vad
    from .session import MicSource

    vad = new_vad(cfg, min_silence=1.2)
    levels: list[float] = []
    src = MicSource(cfg, on_level=levels.append)
    chunks: list[np.ndarray] = []
    speech_idx: list[int] = []
    t0 = time.monotonic()
    heard = False
    try:
        while True:
            if keys.get(0):
                break
            try:
                c = src.q.get(timeout=0.05)
            except Exception:
                c = 0
            if c is None:
                break
            if isinstance(c, np.ndarray):
                chunks.append(c)
                vad.accept_waveform(c)
                if vad.is_speech_detected():
                    heard = True
                    speech_idx.append(len(chunks))
                if heard and not vad.is_speech_detected() and not vad.empty():
                    break  # a phrase finished and silence followed
            el = time.monotonic() - t0
            sys.stdout.write(f"\r   \033[31m●\033[0m recording {el:4.1f}s  {_meter(levels[-1] if levels else 0)}  "
                             f"\033[2m(stops when you finish · any key stops now)\033[0m ")
            sys.stdout.flush()
            if el > 30:
                break
    finally:
        src.stop()
        sys.stdout.write("\r\033[K")
    if not chunks or not speech_idx:
        return None
    a = np.concatenate(chunks)
    win = chunks[0].shape[0]
    # VAD flags speech ~min_speech late; keep generous pre/post roll.
    start = max(0, (speech_idx[0] - 1) * win - int(0.6 * SAMPLE_RATE))
    end = min(len(a), speech_idx[-1] * win + int(0.4 * SAMPLE_RATE))
    return a[start:end]


def enroll(prompts_file: str | None = None) -> int:
    cfg = config.load()
    prompts = [l.strip() for l in Path(prompts_file or PROMPTS).read_text().splitlines() if l.strip()]
    prefix = "" if not prompts_file else Path(prompts_file).stem + "-"
    meta = load_meta()
    CLIPS.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(len(prompts)) if f"{prefix}{i + 1:04d}" not in meta]
    done_s = sum(r["dur"] for r in meta.values())
    print(f"\n  \033[1mVoice enrollment\033[0m  ·  {len(prompts) - len(todo)}/{len(prompts)} recorded "
          f"({done_s / 60:.1f} min)  ·  saved in {VOICE_DIR}")
    print("  Read each sentence naturally, the way you normally talk. Small mistakes are fine; press r to redo.\n")
    if not todo:
        print("  All prompts recorded. Next: dictate bench, then dictate train.")
        return 0
    last: tuple[str, str, str] | None = None
    with _Keys() as keys:
        i = 0
        while i < len(todo):
            idx = todo[i]
            cid = f"{prefix}{idx + 1:04d}"
            text = prompts[idx]
            split = "test" if idx % 6 == 0 else "train"
            n_done = len(prompts) - len(todo) + i
            print(f"  \033[2m{n_done + 1}/{len(prompts)}\033[0m  \033[1m{text}\033[0m")
            print("   \033[2m[space] record   [s] skip   [r] redo previous   [q] quit\033[0m", end="", flush=True)
            k = keys.get()
            sys.stdout.write("\r\033[K")
            if k in ("q", "Q", "\x1b"):
                break
            if k in ("s", "S"):
                i += 1
                print()
                continue
            target, advance = (cid, text, split), True
            if k in ("r", "R") and last:
                target, advance = last, False
                print(f"   redo: \033[1m{last[1]}\033[0m")
            audio = record_one(cfg, keys)
            if audio is None or len(audio) < 0.5 * SAMPLE_RATE:
                print("   \033[33mdidn't hear anything — try again\033[0m\n")
                continue
            peak = float(np.max(np.abs(audio)))
            tid, ttext, tsplit = target
            write_wav(CLIPS / f"{tid}.wav", audio)
            rec = {"id": tid, "file": f"clips/{tid}.wav", "text": ttext, "split": tsplit,
                   "dur": round(len(audio) / SAMPLE_RATE, 2)}
            with META.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            warn = "  \033[33m(clipping: move back a little or lower mic gain)\033[0m" if peak > 0.98 else ""
            print(f"   \033[32m✓\033[0m {rec['dur']:.1f}s{warn}\n")
            last = target
            if advance:
                i += 1
    meta = load_meta()
    tot = sum(r["dur"] for r in meta.values())
    print(f"\n  {len(meta)} clips, {tot / 60:.1f} min recorded. "
          f"{'Next: dictate bench' if len(meta) >= 30 else 'Record at least ~30 for a useful benchmark.'}")
    return 0


# ------------------------------------------------------------------ benchmark
def bench(models: list[str], split: str = "test") -> int:
    from .engine import Engine

    cfg = config.load()
    meta = [r for r in load_meta().values() if split == "all" or r["split"] == split]
    if not meta:
        print(f"no '{split}' clips yet — run: dictate enroll")
        return 1
    clips = [(r, read_wav(VOICE_DIR / r["file"])) for r in sorted(meta, key=lambda r: r["id"])]
    audio_s = sum(len(a) for _, a in clips) / SAMPLE_RATE
    print(f"{len(clips)} {split} clips, {audio_s:.0f}s of your voice\n")
    results = []
    for m in models:
        try:
            t = time.monotonic()
            eng = Engine(cfg, m)
            load = time.monotonic() - t
        except Exception as e:
            print(f"{m:28} skipped: {e}")
            continue
        errs = words = 0
        t = time.monotonic()
        worst = []
        for r, a in clips:
            hyp = eng.transcribe(a)
            ref_w, hyp_w = normalize(r["text"]), normalize(hyp)
            e = edit_distance(ref_w, hyp_w)
            errs += e
            words += len(ref_w)
            worst.append((e / max(1, len(ref_w)), r["text"], hyp))
        dt = time.monotonic() - t
        wer = 100 * errs / max(1, words)
        results.append((m, wer, dt / audio_s))
        print(f"{m:28} WER {wer:5.1f}%   speed {dt / audio_s:.2f}x realtime   (load {load:.0f}s)")
        for score, ref, hyp in sorted(worst, reverse=True)[:3]:
            if score > 0:
                print(f"    \033[2mref:\033[0m {ref}\n    \033[2mgot:\033[0m {hyp}")
        del eng
    if results:
        best = min(results, key=lambda r: r[1])
        print(f"\nmost accurate: {best[0]} ({best[1]:.1f}% WER). Lower is better; "
              f"speed below ~0.3x keeps dictation snappy on this CPU.")
    return 0


# ------------------------------------------------------------------ cloud training hand-off
def export_data(out: str | None = None) -> int:
    """Zip clips + metadata for the Colab notebook."""
    import zipfile

    meta = load_meta()
    if not meta:
        print("nothing recorded yet — run: dictate enroll")
        return 1
    dest = Path(out or Path.home() / "dictate-voice.zip").expanduser()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for r in meta.values():
            z.write(VOICE_DIR / r["file"], r["file"])
        z.writestr("metadata.jsonl", "".join(json.dumps(r) + "\n" for r in meta.values()))
    splits = {s: sum(1 for r in meta.values() if r["split"] == s) for s in ("train", "test")}
    print(f"{dest}  ({dest.stat().st_size / 1e6:.1f} MB · {splits['train']} train, {splits['test']} test clips)")
    print("Upload it in the Colab notebook: notebooks/finetune_parakeet_colab.ipynb")
    return 0


def import_model(zip_path: str, name: str = "my-voice") -> int:
    """Install a model zip from the notebook as <models_dir>/parakeet-<name>."""
    import shutil
    import zipfile

    cfg = config.load()
    need = {"encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"}
    with zipfile.ZipFile(Path(zip_path).expanduser()) as z:
        names = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        missing = need - set(names)
        if missing:
            print(f"not a dictate model zip, missing: {', '.join(sorted(missing))}")
            return 1
        dest = Path(cfg.models_dir) / f"parakeet-{name}"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for base, full in names.items():
            if base in need or base in ("bpe.vocab", "results.json"):
                with z.open(full) as src, open(dest / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"installed → {dest}")
    if (dest / "results.json").exists():
        print("notebook result:", (dest / "results.json").read_text().strip())
    print(f"compare on your voice:  dictate bench parakeet parakeet:parakeet-{name}")
    print(f'then use it:            model = "parakeet:parakeet-{name}"  in ~/.config/dictate/config.toml')
    return 0
