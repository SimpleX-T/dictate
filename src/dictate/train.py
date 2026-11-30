"""Fine-tune Whisper on your own voice (LoRA, CPU) and export it for dictate.

  dictate train [--base small|turbo|distil-large-v3|medium] [--epochs 4] [--lr 3e-4]

1. Loads your "train" clips from `dictate enroll` (the "test" clips are held out).
2. Trains small LoRA adapters on the encoder (accent/acoustics) and decoder
   (your vocabulary) attention layers. The base weights stay frozen, so the model
   keeps its general English while learning how you speak.
3. Merges the adapters and converts to CTranslate2 int8 at
   ~/.local/share/dictate/models/whisper/my-voice-<base>, usable as
   model = "whisper:my-voice-<base>".
Needs the training extras: uv sync --extra train
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import config
from .voice import VOICE_DIR, load_meta, read_wav

BASES = {
    "tiny": "openai/whisper-tiny",
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "turbo": "openai/whisper-large-v3-turbo",
    "distil-large-v3": "distil-whisper/distil-large-v3",
}


def augment(a: np.ndarray, rng: random.Random) -> np.ndarray:
    """Cheap variety so a few minutes of audio don't get memorised: gain, noise, tiny time shift."""
    a = a * rng.uniform(0.6, 1.4)
    if rng.random() < 0.5:
        a = a + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.001, 0.008), a.shape)
    shift = rng.randrange(0, 1600)
    a = np.concatenate([np.zeros(shift, dtype=np.float32), a])
    return np.clip(a, -1, 1).astype(np.float32)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="dictate train")
    ap.add_argument("--base", default="small", choices=sorted(BASES))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: all cores)")
    ap.add_argument("--include-test", action="store_true", help="also train on held-out clips (no honest bench after)")
    args = ap.parse_args(argv)

    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError:
        print("training extras missing: cd into the dictate folder and run  uv sync --extra train")
        return 1

    import os
    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    rng = random.Random(0)
    torch.manual_seed(0)

    meta = [r for r in load_meta().values() if r["split"] == "train" or args.include_test]
    if len(meta) < 20:
        print(f"only {len(meta)} training clips; record more with  dictate enroll  (aim for 100+)")
        return 1
    clips = [(r["text"], read_wav(VOICE_DIR / r["file"])) for r in meta]
    mins = sum(len(a) for _, a in clips) / 16000 / 60
    hf = BASES[args.base]
    print(f"base {hf} · {len(clips)} clips ({mins:.1f} min) · {args.epochs} epochs · "
          f"{torch.get_num_threads()} threads")

    t = time.monotonic()
    proc = WhisperProcessor.from_pretrained(hf)
    model = WhisperForConditionalGeneration.from_pretrained(hf, torch_dtype=torch.float32)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    print(f"loaded in {time.monotonic() - t:.0f}s")

    tok = proc.tokenizer
    tok.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
    start_id = model.config.decoder_start_token_id

    def labels_for(text: str) -> list[int]:
        ids = tok(" " + text.strip()).input_ids  # whisper text starts with a space
        return ids[1:] if ids and ids[0] == start_id else ids  # the model prepends start itself

    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj"], bias="none")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA: {trainable / 1e6:.1f}M trainable params")

    steps_per_epoch = math.ceil(len(clips) / args.batch)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / total))))

    model.train()
    step, t0 = 0, time.monotonic()
    for ep in range(args.epochs):
        order = list(range(len(clips)))
        rng.shuffle(order)
        ep_loss = 0.0
        for b in range(0, len(order), args.batch):
            batch = [clips[i] for i in order[b:b + args.batch]]
            feats = proc.feature_extractor([augment(a, rng) for _, a in batch], sampling_rate=16000,
                                           return_tensors="pt").input_features
            labs = [labels_for(txt) for txt, _ in batch]
            L = max(len(x) for x in labs)
            labels = torch.full((len(labs), L), -100, dtype=torch.long)
            for i, x in enumerate(labs):
                labels[i, :len(x)] = torch.tensor(x)
            loss = model(input_features=feats, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            ep_loss += loss.item()
            el = time.monotonic() - t0
            eta = el / step * (total - step)
            sys.stdout.write(f"\r  epoch {ep + 1}/{args.epochs}  step {step}/{total}  loss {loss.item():.3f}  "
                             f"elapsed {el / 60:4.1f}m  eta {eta / 60:4.1f}m ")
            sys.stdout.flush()
        print(f"\n  epoch {ep + 1} mean loss {ep_loss / steps_per_epoch:.3f}")

    print("merging adapters and exporting…")
    model = model.merge_and_unload()
    model.eval()
    name = f"my-voice-{args.base}"
    hf_dir = VOICE_DIR / "trained" / name
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    model.save_pretrained(hf_dir)
    proc.save_pretrained(hf_dir)
    # transformers 5 folds this into processor_config.json; CTranslate2/faster-whisper want it separate
    (hf_dir / "preprocessor_config.json").write_text(proc.feature_extractor.to_json_string())

    import ctranslate2.converters as conv

    out = Path(config.load().models_dir) / "whisper" / name
    conv.TransformersConverter(str(hf_dir), copy_files=["tokenizer.json", "preprocessor_config.json"]) \
        .convert(str(out), quantization="int8", force=True)
    print(f"\ndone in {(time.monotonic() - t0) / 60:.0f} min → {out}")
    print(f"compare:   dictate bench whisper:{args.base} whisper:{name}")
    print(f"then use:  model = \"whisper:{name}\"  in ~/.config/dictate/config.toml")
    return 0
