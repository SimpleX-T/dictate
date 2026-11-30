"""Speech-to-text models + voice activity detector. All CPU, int8.

Model names (config `model` / `live_model`):
  parakeet                 NVIDIA Parakeet TDT 0.6B v2 (sherpa-onnx). Fast, US-English centric.
  parakeet:<name|path>     a Parakeet export in <models_dir>/<name>, e.g. your Colab fine-tune
  moonshine                Moonshine base (sherpa-onnx). Fastest, least accurate.
  whisper:<name>           faster-whisper model in <models_dir>/whisper/<name> (small, turbo, ...)
  whisper:/abs/path        any CTranslate2 Whisper dir, e.g. your fine-tuned voice model
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sherpa_onnx as so

from .config import SAMPLE_RATE, Config

SHERPA_DIRS = {
    "parakeet": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
    "moonshine": "sherpa-onnx-moonshine-base-en-int8",
}

VAD_WINDOW = 512  # samples per silero frame at 16 kHz


def resolve_whisper(cfg: Config, name: str) -> Path:
    p = Path(name).expanduser()
    if not p.is_absolute():
        p = Path(cfg.models_dir) / "whisper" / name
    if not (p / "model.bin").exists():
        raise FileNotFoundError(f"no CTranslate2 whisper model at {p}")
    return p


class Engine:
    def __init__(self, cfg: Config, model: str | None = None):
        self.cfg = cfg
        self.name = model or cfg.model
        root = Path(cfg.models_dir)
        self.vad_model = str(root / "silero_vad.onnx")
        self.whisper = None
        self.rec = None
        if self.name.startswith("whisper:"):
            from faster_whisper import WhisperModel

            path = resolve_whisper(cfg, self.name.split(":", 1)[1])
            self.whisper = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=cfg.threads)
        elif self.name in SHERPA_DIRS or self.name.startswith("parakeet:"):
            if self.name.startswith("parakeet:"):
                d = Path(self.name.split(":", 1)[1]).expanduser()
                d = d if d.is_absolute() else root / d
            else:
                d = root / SHERPA_DIRS[self.name]
            if not d.exists():
                raise FileNotFoundError(f"model not found at {d}; run ./install.sh")
            if self.name.startswith("parakeet"):
                self.rec = so.OfflineRecognizer.from_transducer(
                    encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
                    joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
                    model_type="nemo_transducer", num_threads=cfg.threads)
            else:
                self.rec = so.OfflineRecognizer.from_moonshine(
                    preprocessor=str(d / "preprocess.onnx"), encoder=str(d / "encode.int8.onnx"),
                    uncached_decoder=str(d / "uncached_decode.int8.onnx"),
                    cached_decoder=str(d / "cached_decode.int8.onnx"),
                    tokens=str(d / "tokens.txt"), num_threads=cfg.threads)
        else:
            raise ValueError(f"unknown model {self.name!r}: use parakeet[:name], moonshine or whisper:<name|path>")
        # Warm up so the first real phrase isn't slow.
        self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    def transcribe(self, samples: np.ndarray) -> str:
        if len(samples) < SAMPLE_RATE // 10:
            return ""
        # Pad a little silence at the end; models clip the final word without it.
        samples = np.concatenate([samples, np.zeros(SAMPLE_RATE // 5, dtype=np.float32)]).astype(np.float32)
        if self.whisper is not None:
            segs, _ = self.whisper.transcribe(
                samples, language="en", beam_size=self.cfg.beam_size, without_timestamps=True,
                condition_on_previous_text=False, vad_filter=False,
                initial_prompt=self.cfg.vocab_prompt or None)
            return "".join(s.text for s in segs).strip()
        s = self.rec.create_stream()
        s.accept_waveform(SAMPLE_RATE, samples)
        self.rec.decode_stream(s)
        return s.result.text.strip()

    def new_vad(self) -> so.VoiceActivityDetector:
        return new_vad(self.cfg, self.vad_model)


def new_vad(cfg: Config, model_path: str | None = None, min_silence: float | None = None) -> so.VoiceActivityDetector:
    c = so.VadModelConfig()
    c.silero_vad.model = model_path or str(Path(cfg.models_dir) / "silero_vad.onnx")
    c.silero_vad.threshold = cfg.vad_threshold
    c.silero_vad.min_silence_duration = cfg.min_silence if min_silence is None else min_silence
    c.silero_vad.min_speech_duration = cfg.min_speech
    c.silero_vad.max_speech_duration = cfg.max_phrase
    c.silero_vad.window_size = VAD_WINDOW
    c.sample_rate = SAMPLE_RATE
    c.num_threads = 1
    return so.VoiceActivityDetector(c, buffer_size_in_seconds=120)
