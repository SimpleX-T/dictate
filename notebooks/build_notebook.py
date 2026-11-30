"""Generates finetune_parakeet_colab.ipynb. Edit the cells here, then: python notebooks/build_notebook.py

Recipe (see README "Teach it your voice"):
  data   = your voice (repeated) + Nigerian English (OpenSLR 70, optional AfriSpeech-200)
           + a little general English (OpenSLR 83) so the model doesn't forget standard English
  train  = NeMo's own fine-tune script, low LR (3e-5), cosine, 10% warmup
  verify = WER before/after on three held-out sets: you, unseen Nigerian speakers, unseen UK speakers
  export = sherpa-onnx int8, re-scored with the same runtime dictate uses
"""

import json
from pathlib import Path

SHERPA_COMMIT = "23e65586527871859acfab73048a8bb83bbae856"

cells: list[tuple[str, str]] = []


def md(s):
    cells.append(("markdown", s.strip()))


def code(s):
    cells.append(("code", s.strip()))


md("""
# Fine-tune Parakeet on your voice + Nigerian English → dictate

Trains NVIDIA **Parakeet TDT 0.6B v2** (the model dictate runs) on a mix of:

| source | why | default |
|---|---|---|
| **your recordings** (`dictate export-data`) | your exact voice, mic and vocabulary | repeated ×4 so it isn't drowned out |
| **OpenSLR 70**: Nigerian English, Lagos/London volunteers (CC BY-SA 4.0) | the accent, many speakers | all of it (~4–5 h) |
| **AfriSpeech-200** Nigerian subset (CC BY-NC-SA, *gated*) | much more accent data | off; needs an approved HF token |
| **OpenSLR 83**: southern UK English (CC BY-SA 4.0) | "replay" so the model doesn't forget standard English | ~1 h |

Then it measures word error rate **before and after** on three held-out sets (your clips, unseen Nigerian
speakers, unseen UK speakers) and exports the int8 format dictate loads.

**Before you start:** `Runtime → Change runtime type → GPU` (T4 ok; L4/A100 ~2–3× faster). Then `Runtime → Run all`
and upload `dictate-voice.zip` when asked. Total ≈ 1–1.5 h on a T4.

Back on your laptop: `dictate import-model ~/Downloads/dictate-model.zip` then
`dictate bench parakeet parakeet:parakeet-my-voice`.
""")

code(r"""
#@title 1 · GPU check + install (~5 min)
import torch
assert torch.cuda.is_available(), "No GPU: Runtime → Change runtime type → GPU, then run again."
print(torch.cuda.get_device_name(0))
!pip install -q "nemo_toolkit[asr]" "onnx==1.23.2" "onnxruntime==1.31.1" kaldi-native-fbank sherpa-onnx soundfile

import os, sys, json, re, random, shutil, zipfile, subprocess, urllib.request, glob, gc, math
import nemo
def fetch(url, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    urllib.request.urlretrieve(url, dest)
for ref in (f"v{nemo.__version__}", "main"):  # NeMo's own fine-tune script, matching the installed version
    try:
        base = f"https://raw.githubusercontent.com/NVIDIA/NeMo/{ref}/examples/asr"
        fetch(f"{base}/speech_to_text_finetune.py", "/content/speech_to_text_finetune.py")
        fetch(f"{base}/conf/asr_finetune/speech_to_text_finetune.yaml", "/content/conf/speech_to_text_finetune.yaml")
        print("NeMo", nemo.__version__, "fine-tune script from", ref)
        break
    except Exception as e:
        print("couldn't fetch", ref, e)
fetch("https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/""" + SHERPA_COMMIT + r"""/scripts/nemo/generate_bpe_vocab.py",
      "/content/generate_bpe_vocab.py")
""")

code(r"""
#@title 2 · Upload dictate-voice.zip (made on your laptop with: dictate export-data)
from google.colab import files
uploaded = files.upload()
zip_name = next(n for n in uploaded if n.endswith(".zip"))
shutil.rmtree("/content/data", ignore_errors=True)
zipfile.ZipFile(zip_name).extractall("/content/data")
print("extracted", zip_name)
""")

code(r"""
#@title 3 · Choose the training mix
PERSONAL_REPEAT = 4        #@param {type:"integer"}
USE_NIGERIAN_OPENSLR = True  #@param {type:"boolean"}
NIGERIAN_MAX_HOURS = 6.0   #@param {type:"number"}
GENERAL_REPLAY_HOURS = 1.0 #@param {type:"number"}
AFRISPEECH_HOURS = 0.0     #@param {type:"number"}
HF_TOKEN = ""              #@param {type:"string"}
# AfriSpeech-200 is gated: request access at huggingface.co/datasets/intronhealth/afrispeech-200,
# wait for approval, create a read token, paste it above, set AFRISPEECH_HOURS (e.g. 10).
# License is non-commercial (CC BY-NC-SA 4.0): fine for a personal model.
""")

code(r"""
#@title 4 · Download + prepare data (~10 min)
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor
random.seed(0)
MIRRORS = ["https://www.openslr.org/resources", "https://openslr.elda.org/resources", "https://openslr.trmal.net/resources"]

def download(rel, dest):
    if os.path.exists(dest): return dest
    for m in MIRRORS:
        try:
            print("downloading", f"{m}/{rel}"); subprocess.run(["wget", "-q", "-O", dest, f"{m}/{rel}"], check=True); return dest
        except Exception as e:
            print("  mirror failed:", e)
    raise RuntimeError(f"could not download {rel}")

def to16k(src, dst):  # 48 kHz stereo/mono wav -> 16 kHz mono
    if not os.path.exists(dst):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", dst], check=True)
    return dst

def clean_text(t):
    t = t.replace('\\"', '"').strip().strip('"').strip()
    t = re.sub(r"\s+", " ", t)
    if t and t[-1] not in ".?!": t += "."   # Parakeet writes sentence-final punctuation; keep teaching it
    return t[:1].upper() + t[1:]

def speaker_split(items, test_frac=0.12, val_frac=0.06):
    # Split by SPEAKER so test speakers are never heard in training.
    spk = sorted({it["spk"] for it in items}); random.Random(1).shuffle(spk)
    n_t, n_v = max(1, int(len(spk) * test_frac)), max(1, int(len(spk) * val_frac))
    test_s, val_s = set(spk[:n_t]), set(spk[n_t:n_t + n_v])
    return ([i for i in items if i["spk"] not in test_s | val_s], [i for i in items if i["spk"] in val_s],
            [i for i in items if i["spk"] in test_s])

def cap_hours(items, hours):
    items = items[:]; random.Random(2).shuffle(items); out, tot = [], 0.0
    for it in items:
        if tot >= hours * 3600: break
        out.append(it); tot += it["duration"]
    return out

def openslr(set_id, zips, index_rels, parse, name):
    os.makedirs(f"/content/dl", exist_ok=True); os.makedirs(f"/content/ext/{name}", exist_ok=True)
    texts = {}
    for index_rel in index_rels:
        idx = download(f"{set_id}/{index_rel}", f"/content/dl/{set_id}_{index_rel}")
        for line in open(idx, encoding="utf-8"):
            p = parse(line)
            if p: texts[p[0]] = p[1]
    raw = f"/content/raw/{name}"; os.makedirs(raw, exist_ok=True)
    for z in zips:
        zipfile.ZipFile(download(f"{set_id}/{z}", f"/content/dl/{z}")).extractall(raw)
    wavs = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{raw}/**/*.wav", recursive=True)}
    ids = [i for i in wavs if i in texts]
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda i: to16k(wavs[i], f"/content/ext/{name}/{i}.wav"), ids))
    items = []
    for i, p in zip(ids, outs):
        d = sf.info(p).duration
        if 0.5 < d < 25 and texts[i]:
            items.append({"audio_filepath": p, "duration": d, "text": clean_text(texts[i]), "spk": i.split("_")[1]})
    print(f"{name}: {len(items)} clips, {sum(i['duration'] for i in items) / 3600:.1f} h, "
          f"{len({i['spk'] for i in items})} speakers")
    return items

sets = {}
# --- you --------------------------------------------------------------------------------------
rows = {}
for line in open("/content/data/metadata.jsonl"):
    if line.strip():
        r = json.loads(line); rows[r["id"]] = r
mine = [{"audio_filepath": f"/content/data/{r['file']}", "duration": sf.info(f"/content/data/{r['file']}").duration,
         "text": r["text"], "split": r["split"]} for r in rows.values()]
me_test = [m for m in mine if m["split"] == "test"]
me_train = [m for m in mine if m["split"] != "test"]; random.Random(0).shuffle(me_train)
n_val = max(8, len(me_train) // 8)
me_val, me_train = me_train[:n_val], me_train[n_val:]
sets["you"] = (me_train, me_val, me_test)
print(f"you: train {len(me_train)}, val {len(me_val)}, test {len(me_test)}")

# --- Nigerian English (OpenSLR 70) -------------------------------------------------------------
if USE_NIGERIAN_OPENSLR:
    def p70(line):
        parts = line.rstrip("\n").split("\t")
        return (parts[0], parts[1]) if len(parts) >= 2 else None
    ng = openslr(70, ["en_ng_female.zip", "en_ng_male.zip"], ["line_index_female.tsv", "line_index_male.tsv"],
                 p70, "nigerian")
    ng_tr, ng_va, ng_te = speaker_split(ng)
    sets["nigerian"] = (cap_hours(ng_tr, NIGERIAN_MAX_HOURS), ng_va[:120], ng_te[:300])

# --- general English replay (OpenSLR 83, southern UK) ------------------------------------------
if GENERAL_REPLAY_HOURS > 0:
    def p83(line):
        parts = [x.strip() for x in line.split(",", 2)]
        return (parts[1], parts[2]) if len(parts) == 3 else None
    uk = openslr(83, ["southern_english_female.zip", "southern_english_male.zip"], ["line_index_all.csv"], p83, "general")
    uk_tr, uk_va, uk_te = speaker_split(uk)
    sets["general"] = (cap_hours(uk_tr, GENERAL_REPLAY_HOURS), uk_va[:60], uk_te[:200])

# --- AfriSpeech-200, Nigerian, general domain (optional, gated) --------------------------------
if AFRISPEECH_HOURS > 0:
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from datasets import load_dataset, Audio
        ds = load_dataset("intronhealth/afrispeech-200", "all", split="train", streaming=True, token=HF_TOKEN or None)
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        os.makedirs("/content/ext/afrispeech", exist_ok=True)
        af, tot = [], 0.0
        for ex in ds:
            if str(ex.get("country", "")).upper() not in ("NG", "NIGERIA") or ex.get("domain") != "general":
                continue
            a = ex["audio"]["array"]; d = len(a) / 16000
            if not (0.5 < d < 25): continue
            p = f"/content/ext/afrispeech/{ex['audio_id']}.wav"; sf.write(p, a, 16000)
            af.append({"audio_filepath": p, "duration": d, "text": clean_text(ex["transcript"]), "spk": str(ex.get("user_ids", ex["audio_id"]))})
            tot += d
            if tot >= AFRISPEECH_HOURS * 3600: break
        print(f"afrispeech: {len(af)} clips, {tot / 3600:.1f} h")
        a_tr, a_va, _ = speaker_split(af, test_frac=0.0001)
        sets["afrispeech"] = (a_tr, a_va[:60], [])
    except Exception as e:
        print("⚠ AfriSpeech skipped:", type(e).__name__, e, "\n  (needs approved access + HF_TOKEN; continuing without it)")

def write(path, items):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps({k: it[k] for k in ("audio_filepath", "duration", "text")}) + "\n")

train_items = me_train * PERSONAL_REPEAT + sum((s[0] for k, s in sets.items() if k != "you"), [])
random.Random(3).shuffle(train_items)
val_items = sum((s[1] for s in sets.values()), [])
write("/content/train.json", train_items); write("/content/val.json", val_items)
tests = {k: s[2] for k, s in sets.items() if s[2]}
for k, t in tests.items(): write(f"/content/test_{k}.json", t)
hours = lambda xs: sum(x["duration"] for x in xs) / 3600
print(f"\nTRAIN {len(train_items)} clips ({hours(train_items):.1f} h, your voice ≈ "
      f"{100 * hours(me_train) * PERSONAL_REPEAT / max(1e-9, hours(train_items)):.0f}% of it) · VAL {len(val_items)}")
print("TEST sets:", {k: len(v) for k, v in tests.items()})
""")

code(r"""
#@title 5 · Scoring + accuracy of the stock model (before)
SCORING = r'''
import re
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
def num_words(n):
    if n < 20: return _ONES[n]
    if n < 100: return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000: return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + num_words(n % 100))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            rest = n % div
            return num_words(n // div) + " " + name + ("" if rest == 0 else (" and " if rest < 100 else " ") + num_words(rest))
    return str(n)
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
def _ordinal(n):
    w = num_words(n).split(); last = w[-1]
    w[-1] = _ORD.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " " + " ".join(w) + " "
def normalize(t):  # identical to `dictate bench`, so numbers are comparable
    t = re.sub(r"₦\s?([\d,.]+)", r"\1 naira", t.lower())
    t = t.replace("₦", " naira ").replace("%", " percent ").replace("&", " and ")
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(r"(\d+):(\d\d)", lambda m: f"{m.group(1)} {'' if m.group(2) == '00' else m.group(2)}", t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(int(m.group(1))), t)
    t = re.sub(r"\d+", lambda m: " " + num_words(int(m.group())) + " ", t)
    t = re.sub(r"\b([a-z])\.(?=[a-z]\.)", r"\1", t).replace("a.m.", "am").replace("p.m.", "pm")
    t = t.replace("-", " ")
    t = re.sub(r"[^\w' ]", " ", t)
    t = t.replace(" and ", " ").replace("'", "")
    return t.split()
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]
def wer(items, hyps):
    e = n = 0
    for it, h in zip(items, hyps):
        ref = normalize(it["text"]); e += edit_distance(ref, normalize(h)); n += len(ref)
    return 100 * e / max(1, n)
'''
open("/content/scoring.py", "w").write(SCORING)   # step 8 re-imports this if Colab restarts the kernel
exec(SCORING)

import nemo.collections.asr as nemo_asr
def transcribe(model, items):
    out = model.transcribe([it["audio_filepath"] for it in items], batch_size=16, verbose=False)
    if isinstance(out, tuple): out = out[0]
    return [o.text if hasattr(o, "text") else str(o) for o in out]

base = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
before = {k: wer(t, transcribe(base, t)) for k, t in tests.items()}
before_you_hyps = transcribe(base, tests["you"])
for k, v in before.items(): print(f"stock Parakeet · {k:9} WER {v:5.1f}%")
json.dump({"before": before}, open("/content/scores.json", "w"))
del base; gc.collect(); torch.cuda.empty_cache()
""")

code(r"""
#@title 6 · Fine-tune
EPOCHS = 8            #@param {type:"integer"}
LR = 3e-5             #@param {type:"number"}
EFFECTIVE_BATCH = 8   #@param {type:"integer"}
FREEZE_LAYERS = 12    #@param {type:"integer"}
# A full fine-tune of all 617M params needs ~10 GB for weights + grads + AdamW state alone, which
# doesn't fit a 16 GB T4 next to activations. Freezing the lower encoder layers (generic acoustics)
# keeps the upper encoder + decoder trainable (where accent/vocabulary adaptation happens) and
# roughly halves that. Training runs in this kernel, single GPU, without DDP's extra gradient buffers.
try:
    import lightning.pytorch as pl          # NeMo 2.x
except ImportError:
    import pytorch_lightning as pl          # older NeMo
assert "train_items" in globals(), "Colab restarted and lost earlier steps: use Runtime → Run all."
from omegaconf import OmegaConf
# T4 (compute 7.5) only *emulates* bf16, though is_bf16_supported() says True; real bf16 needs Ampere (8.0+)
precision = "bf16-mixed" if torch.cuda.get_device_capability(0)[0] >= 8 else "16-mixed"
OUT_NEMO = "/content/exp/voice/checkpoints/voice.nemo"

def train(batch):
    acc = max(1, EFFECTIVE_BATCH // batch)   # gradient accumulation: same update size, less memory per step
    steps = math.ceil(len(train_items) / batch / acc) * EPOCHS
    warmup = max(10, steps // 10)            # 10% warmup
    print(f"{len(train_items)} clips · {steps} steps · warmup {warmup} · batch {batch}×{acc} · {precision}")
    trainer = pl.Trainer(devices=1, accelerator="gpu", strategy="auto", max_epochs=EPOCHS, precision=precision,
                         accumulate_grad_batches=acc, gradient_clip_val=1.0, log_every_n_steps=10,
                         enable_checkpointing=False, logger=False, num_sanity_val_steps=0)
    m = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
    m.set_trainer(trainer)
    m.encoder.pre_encode.requires_grad_(False)
    for layer in m.encoder.layers[:FREEZE_LAYERS]:
        layer.requires_grad_(False)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"trainable {n_train / 1e6:.0f}M of {sum(p.numel() for p in m.parameters()) / 1e6:.0f}M params "
          f"(lower {FREEZE_LAYERS} of {len(m.encoder.layers)} encoder layers frozen)")
    m.setup_training_data(OmegaConf.create(dict(
        manifest_filepath="/content/train.json", sample_rate=16000, batch_size=batch, shuffle=True,
        num_workers=2, pin_memory=True, max_duration=20, min_duration=0.1, is_tarred=False,
        tarred_audio_filepaths=None, shuffle_n=2048, bucketing_strategy="fully_randomized", bucketing_batch_size=None)))
    m.setup_validation_data(OmegaConf.create(dict(
        manifest_filepath="/content/val.json", sample_rate=16000, batch_size=batch, shuffle=False,
        use_start_end_token=False, num_workers=2, pin_memory=True)))
    m.setup_optimization(OmegaConf.create(dict(
        name="adamw", lr=LR, betas=[0.9, 0.98], weight_decay=1e-3,
        sched=dict(name="CosineAnnealing", warmup_steps=warmup, warmup_ratio=None, min_lr=1e-6))))
    oom = False
    try:
        trainer.fit(m)
    except torch.OutOfMemoryError:
        oom = True   # clean up *outside* the except block: the traceback pins GPU tensors until it ends
    if oom:
        del trainer, m; gc.collect(); torch.cuda.empty_cache()
        return None
    os.makedirs(os.path.dirname(OUT_NEMO), exist_ok=True)
    m.save_to(OUT_NEMO)
    del trainer, m; gc.collect(); torch.cuda.empty_cache()   # free the GPU for step 7
    return OUT_NEMO

shutil.rmtree("/content/exp", ignore_errors=True)
gc.collect(); torch.cuda.empty_cache()
for batch in (4, 2):
    if train(batch):
        break
    print(f"\n⚠ GPU ran out of memory at batch {batch}; retrying smaller (same effective batch).")
else:
    raise RuntimeError("Still out of memory at batch 2. Raise FREEZE_LAYERS to 16 and run this cell again.")
""")

code(r"""
#@title 7 · Accuracy after (same held-out sets)
nemos = sorted(glob.glob("/content/exp/voice/**/checkpoints/*.nemo", recursive=True), key=os.path.getmtime)
assert nemos, "training produced no .nemo file — check the output of step 6"
best = next((p for p in nemos if os.path.basename(p) == "voice.nemo"), nemos[-1])
print("using", best)
tuned = nemo_asr.models.ASRModel.restore_from(best)
after = {k: wer(t, transcribe(tuned, t)) for k, t in tests.items()}
print(f"\n{'test set':12}{'stock':>8}{'yours':>8}")
for k in tests:
    print(f"{k:12}{before[k]:7.1f}%{after[k]:7.1f}%")
you_hyps = transcribe(tuned, tests["you"])
print("\nyour clips that changed:")
for it, b, t in zip(tests["you"], before_you_hyps, you_hyps):
    if normalize(b) != normalize(t):
        print(f"  ref:   {it['text']}\n  stock: {b}\n  yours: {t}\n")
json.dump({"before": before, "after": after, "train_hours": round(hours(train_items), 2), "epochs": EPOCHS,
           "lr": LR, "personal_repeat": PERSONAL_REPEAT, "freeze_layers": FREEZE_LAYERS},
          open("/content/scores.json", "w"))
del tuned; gc.collect(); torch.cuda.empty_cache()   # step 8 reloads from disk in its own process
if after["you"] >= before["you"]:
    print("⚠ No gain on your voice. Record more (20–30 min), raise PERSONAL_REPEAT, or try LR 2e-5.")
if "general" in tests and after["general"] > before["general"] + 1.5:
    print("⚠ General English got worse (forgetting). Raise GENERAL_REPLAY_HOURS or lower LR/EPOCHS.")
""")

code(r"""
#@title 8 · Export for dictate (sherpa-onnx int8) + verify with dictate's runtime
# Works even if Colab restarted the kernel after training: everything it needs is read from disk.
# Export and each quantization run in their own process; a 2.4 GB encoder needs several GB of RAM
# while converting, and doing it inside this notebook (which already holds torch/NeMo) killed the kernel.
import os, sys, json, gc, shutil, subprocess, zipfile
import numpy as np, soundfile as sf
sys.path.insert(0, "/content")
for v in ("tuned", "m", "base"):
    globals().pop(v, None)
gc.collect()
NEMO = "/content/exp/voice/checkpoints/voice.nemo"
assert os.path.exists(NEMO), f"no trained model at {NEMO}: the runtime was reset, so run everything again"
out = "/content/export"
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)

EXPORT = '''
import sys, torch
sys.path.insert(0, "/content")
import nemo.collections.asr as nemo_asr
from generate_bpe_vocab import generate_bpe_vocab_from_model
m = nemo_asr.models.ASRModel.restore_from(sys.argv[1], map_location="cpu").eval()
with open("tokens.txt", "w", encoding="utf-8") as f:
    for i, s in enumerate(m.joint.vocabulary):
        f.write(f"{s} {i}\\n")
    f.write(f"<blk> {i + 1}\\n")
generate_bpe_vocab_from_model(asr_model=m, output_path="bpe.vocab")
nt = m.cfg.preprocessor.normalize
meta = {"vocab_size": m.decoder.vocab_size, "normalize_type": "" if nt == "NA" else nt,
        "pred_rnn_layers": m.decoder.pred_rnn_layers, "pred_hidden": m.decoder.pred_hidden,
        "subsampling_factor": 8, "model_type": "EncDecRNNTBPEModel", "version": "2", "model_author": "NeMo",
        "url": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2", "comment": "fine-tuned with dictate", "feat_dim": 128}
import json; json.dump(meta, open("meta.json", "w"))
with torch.no_grad():
    m.decoder.export("decoder.onnx"); m.joint.export("joiner.onnx")
    m.encoder.export("encoder.onnx")
print("exported")
'''
QUANT = '''
import sys, os, glob
from onnxruntime.quantization import QuantType, quantize_dynamic
name = sys.argv[1]
quantize_dynamic(model_input=f"{name}.onnx", model_output=f"{name}.int8.onnx",
                 weight_type=QuantType.QUInt8 if name == "encoder" else QuantType.QInt8)
print("quantized", name, f"{os.path.getsize(name + '.int8.onnx') / 1e6:.0f} MB")
'''
def run(label, script, *args):
    rc = subprocess.run([sys.executable, "-c", script, *args], cwd=out).returncode
    if rc:
        why = " (ran out of RAM)" if rc in (-9, 137) else ""
        raise RuntimeError(f"{label} failed, exit {rc}{why}. voice.nemo is safe on disk; rerun this cell.")

run("export", EXPORT, NEMO)
for name in ("decoder", "joiner", "encoder"):
    run(f"quantize {name}", QUANT, name)
    for f in os.listdir(out):   # drop the fp32 copy (and its external weight files) once quantized
        if f.endswith(".onnx") and not f.endswith(".int8.onnx") and f.startswith(name):
            os.remove(os.path.join(out, f))
for f in os.listdir(out):       # leftover external-data weight files from the fp32 encoder
    if not f.endswith((".int8.onnx", ".txt", ".vocab", ".json")):
        p = os.path.join(out, f); os.remove(p) if os.path.isfile(p) else shutil.rmtree(p)

import onnx
meta = json.load(open(f"{out}/meta.json"))
enc = onnx.load(f"{out}/encoder.int8.onnx")
del enc.metadata_props[:]
for k, v in meta.items():
    p = enc.metadata_props.add(); p.key, p.value = k, str(v)
onnx.save(enc, f"{out}/encoder.int8.onnx"); del enc; gc.collect()

scores = json.load(open("/content/scores.json")) if os.path.exists("/content/scores.json") else {}
int8_you = None
if os.path.exists("/content/scoring.py"):
    from scoring import wer
    import sherpa_onnx as so
    rec = so.OfflineRecognizer.from_transducer(encoder=f"{out}/encoder.int8.onnx", decoder=f"{out}/decoder.int8.onnx",
            joiner=f"{out}/joiner.int8.onnx", tokens=f"{out}/tokens.txt", model_type="nemo_transducer", num_threads=2)
    test_you = [json.loads(l) for l in open("/content/test_you.json")]
    hyps = []
    for it in test_you:
        a, sr = sf.read(it["audio_filepath"], dtype="float32")
        a = np.concatenate([a, np.zeros(sr // 5, dtype=np.float32)])
        st = rec.create_stream(); st.accept_waveform(sr, a); rec.decode_stream(st); hyps.append(st.result.text.strip())
    int8_you = wer(test_you, hyps)
    ref = scores.get("after", {}).get("you")
    print(f"int8 export · you WER {int8_you:.1f}%" + (f" (should be within ~1 point of {ref:.1f}%)" if ref is not None else ""))
else:
    print("skipping the int8 accuracy check (this session predates it); `dictate bench` on your laptop does it instead")

results = {k: ({a: round(b, 2) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in scores.items()}
results["int8_you"] = None if int8_you is None else round(int8_you, 2)
json.dump(results, open(f"{out}/results.json", "w"))
zip_path = "/content/dictate-model.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
    for f in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt", "bpe.vocab", "results.json"):
        z.write(f"{out}/{f}", f)
print(f"{zip_path}: {os.path.getsize(zip_path) / 1e6:.0f} MB")
""")

code(r"""
#@title 9 · Get the model onto your laptop
import shutil
from google.colab import files
zip_path = "/content/dictate-model.zip"
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
if SAVE_TO_DRIVE:   # more reliable than a browser download for a ~650 MB file
    from google.colab import drive
    drive.mount("/content/drive")
    shutil.copy(zip_path, "/content/drive/MyDrive/dictate-model.zip")
    print("saved to Google Drive → My Drive/dictate-model.zip. Download it, then on your laptop:")
else:
    files.download(zip_path)
    print("downloading… then on your laptop:")
print("  dictate import-model ~/Downloads/dictate-model.zip\n  dictate bench parakeet parakeet:parakeet-my-voice")
""")


def to_nb():
    nb_cells = []
    for kind, src in cells:
        lines = [l + "\n" for l in src.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb_cells.append(c)
    return {"cells": nb_cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    out = Path(__file__).with_name("finetune_parakeet_colab.ipynb")
    out.write_text(json.dumps(to_nb(), indent=1))
    print("wrote", out)
