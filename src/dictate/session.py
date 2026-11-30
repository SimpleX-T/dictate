"""Dictation sessions: mic -> VAD phrases -> text.

Two modes share one recording loop (`Session.run`):

overlay (default)
  Nothing is typed while you talk. A floating panel shows the live transcript.
  Consecutive phrases are merged into ~8 s blocks and decoded together, because
  the model is much more accurate with context than on 1-2 word fragments. On
  stop, the last block is decoded, fillers are removed, and the whole text is
  pasted into the focused app in one go.

stream
  Words are typed as you speak ("local agreement": a word is typed once two
  consecutive re-decodes of the live phrase agree on it). Never backspaces.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
import wave
from collections import deque

import numpy as np

from . import text as T
from .config import SAMPLE_RATE, Config
from .engine import VAD_WINDOW, Engine

CHUNK_BYTES = VAD_WINDOW * 2  # s16le mono
GAP = np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)  # silence between merged phrases


# ---------------------------------------------------------------- audio sources
class MicSource:
    def __init__(self, cfg: Config, on_level=None):
        self.on_level = on_level  # called from the reader thread with each chunk's RMS
        cmd = ["parecord", "--raw", "--format=s16le", f"--rate={SAMPLE_RATE}", "--channels=1",
               "--latency-msec=20", "--client-name=dictate", "--stream-name=dictation"]
        if cfg.device:
            cmd.append(f"--device={cfg.device}")
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.q: queue.Queue[np.ndarray | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        buf = b""
        while True:
            data = self.p.stdout.read(CHUNK_BYTES * 4)
            if not data:
                break
            buf += data
            while len(buf) >= CHUNK_BYTES:
                c, buf = buf[:CHUNK_BYTES], buf[CHUNK_BYTES:]
                a = np.frombuffer(c, dtype=np.int16).astype(np.float32) / 32768.0
                self.q.put(a)
                if self.on_level:
                    self.on_level(float(np.sqrt(np.mean(a * a))))
        self.q.put(None)

    def stop(self) -> None:
        if self.p.poll() is None:
            self.p.terminate()


class WavSource:
    """Feeds a 16 kHz mono wav as if it were the mic (for `dictate simulate`)."""

    def __init__(self, path: str, realtime: bool = True):
        with wave.open(path) as w:
            assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1, "need 16 kHz mono wav"
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        a = np.concatenate([a, np.zeros(SAMPLE_RATE, dtype=np.float32)])
        self.q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stop = threading.Event()
        threading.Thread(target=self._feed, args=(a, realtime), daemon=True).start()

    def _feed(self, a: np.ndarray, realtime: bool) -> None:
        t0 = time.monotonic()
        for i in range(0, len(a) - VAD_WINDOW + 1, VAD_WINDOW):
            if self._stop.is_set():
                break
            self.q.put(a[i:i + VAD_WINDOW])
            if realtime:
                time.sleep(max(0.0, t0 + (i + VAD_WINDOW) / SAMPLE_RATE - time.monotonic()))
        self.q.put(None)

    def stop(self) -> None:
        self._stop.set()


# ------------------------------------------------------------------- base loop
class Session:
    def __init__(self, cfg: Config, engine: Engine, source, view=None, log=print, live_engine=None):
        self.cfg, self.engine, self.source = cfg, engine, source
        self.live_engine = live_engine or engine  # a faster model may drive the preview
        self.view, self.log = view, log
        self.cancelled = False
        self.cur: list[np.ndarray] = []  # audio of the phrase being spoken right now
        self.decoded_len = 0  # samples of `cur` covered by the last live decode
        self.live: list[str] = []  # last live hypothesis for `cur`

    # hooks -----------------------------------------------------------
    def on_live(self, hyp: list[str]) -> None: ...
    def on_phrase(self, samples: np.ndarray) -> None: ...
    def on_speech_end(self) -> None: ...
    def finish(self) -> str: return ""

    # helpers ---------------------------------------------------------
    def decode(self, samples: np.ndarray, label: str, engine=None) -> str:
        t = time.monotonic()
        out = (engine or self.engine).transcribe(samples)
        shown = out if self.cfg.log_transcripts else f"[{len(out.split())} words]"
        self.log(f"  {label:7} {len(samples)/SAMPLE_RATE:4.1f}s ({time.monotonic()-t:.2f}s): {shown}")
        return out

    def _live_decode(self) -> None:
        audio = np.concatenate(self.cur)
        self.decoded_len = len(audio)
        self.live = self.decode(audio, "live", self.live_engine).split()
        self.on_live(self.live)

    # loop ------------------------------------------------------------
    def run(self) -> str:
        vad = self.engine.new_vad()
        pre: deque[np.ndarray] = deque(maxlen=int(0.5 * SAMPLE_RATE / VAD_WINDOW))
        in_speech = False
        step = int(self.cfg.partial_interval * SAMPLE_RATE)
        ended = False

        while not ended:
            try:
                chunks = [self.source.q.get(timeout=0.1)]
            except queue.Empty:
                continue
            while True:  # drain everything that queued up while we were decoding
                try:
                    chunks.append(self.source.q.get_nowait())
                except queue.Empty:
                    break
            for i, c in enumerate(chunks):
                if c is None:
                    ended, chunks = True, chunks[:i]
                    break

            for c in chunks:
                vad.accept_waveform(c)
                pre.append(c)
                speaking = vad.is_speech_detected()
                if speaking and not in_speech:
                    self.cur = list(pre)  # ~0.5 s pre-roll so the first word isn't clipped
                elif in_speech:
                    self.cur.append(c)
                in_speech = speaking
                finalized = False
                while not vad.empty():
                    self.on_phrase(np.array(vad.front.samples, dtype=np.float32))
                    vad.pop()
                    finalized = True
                if finalized:
                    self.cur, self.decoded_len, self.live = (list(pre) if in_speech else []), 0, []
                elif not in_speech and self.cur:
                    # Speech ended; the VAD segment may arrive a frame later. Keep `live`
                    # so the phrase still has preview text when it does.
                    self.cur, self.decoded_len = [], 0
                    self.on_speech_end()

            if (not ended and in_speech and self.cur
                    and len(self.cur) * VAD_WINDOW - self.decoded_len >= step):
                self._live_decode()

        if self.cancelled:
            return ""
        vad.flush()
        while not vad.empty():
            self.on_phrase(np.array(vad.front.samples, dtype=np.float32))
            vad.pop()
        return self.finish()

    def stop(self, cancel: bool = False) -> None:
        self.cancelled = cancel
        if cancel or self.cfg.stop_tail <= 0:
            self.source.stop()
        else:  # keep listening a moment so the last word isn't clipped by the keypress
            threading.Timer(self.cfg.stop_tail, self.source.stop).start()


# ------------------------------------------------------------------- overlay
class OverlaySession(Session):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.done: list[str] = []  # decoded blocks
        self.block: list[np.ndarray] = []  # phrases waiting to be decoded together
        self.block_preview: list[str] = []  # their live text, shown until the block decodes
        self.prev_block_words: list[str] = []
        self.seam = False

    def _block_len(self) -> float:
        return sum(len(b) for b in self.block) / SAMPLE_RATE

    def _render(self) -> None:
        if not self.view:
            return
        final = T.clean(T.join(self.done + self.block_preview))
        live = T.clean(" ".join(self.live)) if self.cur else ""
        if final and live:
            live = " ".join(T.continue_casing(final, live.split()))
        self.view.text(final, live)

    def on_live(self, hyp: list[str]) -> None:
        self._render()

    def on_phrase(self, samples: np.ndarray) -> None:
        forced = len(samples) >= (self.cfg.max_phrase - 0.5) * SAMPLE_RATE
        # Don't let a block grow so long that decoding it stalls the live preview.
        if self.block and self._block_len() + len(samples) / SAMPLE_RATE > 1.6 * self.cfg.block_seconds:
            self._decode_block()
            self.seam = False
        self.block += [samples, GAP]
        self.block_preview.append(" ".join(self.live))
        self.live = []
        # Decode once there is enough context. A force-split phrase is decoded right away
        # (it's already long) and the next block is marked as continuing it.
        if self._block_len() >= self.cfg.block_seconds or forced:
            self._decode_block()
            self.seam = forced
        self._render()

    def _decode_block(self) -> None:
        if not self.block:
            return
        words = self.decode(np.concatenate(self.block), "block").split()
        if self.seam:
            words = words[T.overlap(self.prev_block_words, words):]
            # The cut was ours, not a sentence end: drop the period the model put there.
            if words and self.done and words[0][:1].islower() and self.done[-1].endswith("."):
                self.done[-1] = self.done[-1][:-1]
        if words:
            self.done.append(" ".join(words))
            self.prev_block_words = words
        self.block, self.block_preview = [], []

    def finish(self) -> str:
        if self.view:
            self.view.state("processing")
        self._decode_block()
        out = T.join(self.done)
        return T.clean(out) if self.cfg.clean_fillers else out


# ------------------------------------------------------------------- stream
class StreamSession(Session):
    def __init__(self, cfg, engine, source, typer, view=None, log=print, live_engine=None):
        super().__init__(cfg, engine, source, view, log, live_engine)
        self.typer = typer
        self.typed = ""
        self.history: list[str] = []
        self.prev_phrase: list[str] = []
        self.seam = False
        self._new_phrase()

    def _new_phrase(self) -> None:
        self.committed: list[str] = []
        self.prev_hyp: list[str] = []
        self.phrase_started = False

    def _emit(self, words: list[str]) -> None:
        if self.cancelled:
            return
        if not self.phrase_started and words:
            self.phrase_started = True
            if self.seam:
                words = words[T.overlap(self.prev_phrase, words):]
            words = T.continue_casing(self.typed, words)
        if words:
            chunk = (" " if self.typed else "") + " ".join(words)
            self.typer.write(chunk)
            self.typed += chunk

    def _render(self) -> None:
        if self.view:
            self.view.text(T.join(self.history)[-300:], " ".join(self.live) if self.cur else "")

    def on_live(self, hyp: list[str]) -> None:
        if self.cfg.stream_words:
            agreed = T.agreed_prefix(self.prev_hyp, hyp)
            n = len(self.committed)
            if len(agreed) > n and [T.norm(w) for w in agreed[:n]] == [T.norm(w) for w in self.committed]:
                new = agreed[n:]
                self.committed += new
                self._emit(new)
        self.prev_hyp = hyp
        self._render()

    def on_phrase(self, samples: np.ndarray) -> None:
        text = self.decode(samples, "phrase")
        words = text.split()
        self._emit(T.remaining_words(self.committed, words))
        if text:
            self.history.append(text)
            self.prev_phrase = words
        self._new_phrase()
        self.live = []
        self.seam = len(samples) >= (self.cfg.max_phrase - 0.5) * SAMPLE_RATE
        self._render()

    def finish(self) -> str:
        if self.typed and self.cfg.trailing_space:
            self.typer.write(" ")
        self.typer.close()
        return self.typed

    def stop(self, cancel: bool = False) -> None:
        if hasattr(self.typer, "pause"):
            self.typer.pause(0.35)  # let the user release the shortcut's modifier keys first
        super().stop(cancel)
