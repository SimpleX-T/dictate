# dictate

Local, streaming dictation for Linux. Press a shortcut and talk: you see the transcript live in a floating panel, and press again to paste it into whatever window has focus. Nothing leaves the machine.

- **Model:** NVIDIA Parakeet TDT 0.6B v2 (int8, CPU) via sherpa-onnx. RTF ~0.14 on an i5-8250U. Moonshine base is available as a lighter alternative.
- **Hotkey:** read straight from /dev/input (needs the `input` group), so it works on Wayland. Right Ctrl used in a shortcut (Right Ctrl+C) is ignored: the mic opens instantly but the dictation is silently dropped if another key is pressed.
- **Overlay mode (default):** while you talk, a floating panel shows the live transcript. It is click-through and never takes focus. When you press the shortcut again, the text is cleaned up (fillers like um/uh and stutters removed) and pasted into the focused app in one go with Shift+Insert. Your previous clipboard text is restored afterwards. Phrases are merged into ~8s blocks and decoded together, which is much more accurate than decoding short fragments.
- **Stream mode** (`mode = "stream"`): Silero VAD splits speech into phrases. The phrase in progress is re-decoded every 0.5s, and words two consecutive decodes agree on are typed straight away. At the pause, the exact segment is decoded once more and only the missing tail is typed. Text already typed is never backspaced.
- **Typing:** `ydotool` (works on Wayland and X11). Non-ASCII text falls back to clipboard + Ctrl+V.

## Results: fine-tuning Parakeet on Nigerian English

Stock speech models are trained mostly on US/UK English. I fine-tuned Parakeet TDT 0.6B v2 on my own voice plus public Nigerian English speech, then measured word error rate (WER, lower is better) on three held-out sets the model never trained on:

| Held-out set | Stock Parakeet | Fine-tuned | Relative change |
|---|---|---|---|
| My voice | 11.8% | **8.4%** | −29% |
| Unseen Nigerian speakers | 6.4% | **4.6%** | −28% |
| UK English (forgetting check) | 4.4% | **3.0%** | −32% |

- **Data mix:** my recordings (oversampled x4), OpenSLR 70 Nigerian English (~4-5 h), and ~1 h of OpenSLR 83 UK English as replay data so the model keeps general English.
- **Recipe:** NeMo fine-tune, LR 3e-5, cosine schedule, 10% warmup. The lower 12 of 24 encoder layers were frozen to fit a Colab T4.
- **Deployment:** exported to sherpa-onnx int8 and run fully offline on a laptop CPU (RTF ~0.14).
- **Still weak on:** brand and proper nouns (Vercel, Supabase, Danfo) and vowel-length pairs (ship/sheep).

The pipeline is in [`notebooks/finetune_parakeet_colab.ipynb`](notebooks/finetune_parakeet_colab.ipynb) (built from `notebooks/build_notebook.py`). Voice recordings and the tuned weights are kept private.

## Install
    ./install.sh                                  # Super+Alt+D
    SHORTCUT='<Control><Alt>space' ./install.sh   # pick your own

## Use
    hold Right Ctrl    talk (starts after 0.5s); release to insert
    Esc                cancel
    Super+Alt+D        start / stop (GNOME shortcut, fallback)
    dictate cancel     stop without typing the unfinished phrase
    dictate simulate clip.wav [--fast] [--stream]   dry run: prints the result
    dictate preview                     show the panel with sample text
    journalctl --user -fu dictate        logs (shows partial/final decode timings)

Config: `~/.config/dictate/config.toml` (see `config.example.toml`), then `systemctl --user restart dictate`.

## Teach it your voice (GPU, Google Colab: recommended)
    dictate export-data                       # -> ~/dictate-voice.zip
    # open notebooks/finetune_parakeet_colab.ipynb in Colab, GPU runtime, Run all, upload the zip
    dictate import-model ~/Downloads/dictate-model.zip
    dictate bench parakeet parakeet:parakeet-my-voice

The notebook fine-tunes Parakeet (the model that scored best on your voice) on a mix: your recordings (repeated x4), Nigerian English from OpenSLR 70 (~4-5 h, CC BY-SA), optionally AfriSpeech-200's Nigerian subset (gated, non-commercial), plus ~1 h of UK English (OpenSLR 83) as "replay" so it doesn't forget standard English. It uses NeMo's own fine-tune script at LR 3e-5 with cosine schedule and 10% warmup. It reports WER before/after on three held-out sets: your clips, unseen Nigerian speakers, and unseen UK speakers (the forgetting check). Then it exports the sherpa-onnx int8 format dictate runs. Only training happens online. Edit the notebook through `notebooks/build_notebook.py`.

## Teach it your voice (CPU only, Whisper)
Stock models are trained mostly on US/UK English. To adapt one to your accent:

    dictate enroll            # read ~150 prompted sentences (~15-20 min); resumable, press q any time
    dictate bench             # word error rate + speed of each model on your held-out clips
    dictate train --base small --epochs 4   # LoRA fine-tune on CPU (first: uv sync --extra train)
    dictate bench parakeet whisper:small whisper:my-voice-small

Then set `model = "whisper:my-voice-small"` (and optionally `live_model = "parakeet"` for a faster preview) in `~/.config/dictate/config.toml` and restart the service.

Recordings live in `~/.local/share/dictate/voice` and never leave the machine. Every 6th prompt is held out as a test set and never trained on, so benchmark numbers stay honest.

On a CPU-only laptop, Whisper large/turbo/distil run ~4x slower than realtime because Whisper always encodes a 30s window, so `small` is the practical base to fine-tune.
