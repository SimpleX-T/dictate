# Fine-tuning a speech model, explained for an ML beginner

What happened when you trained `parakeet-my-voice`, and how to do it again.

Results of the first run (Nov 2026):

| Test set | Stock Parakeet | Your model |
|---|---|---|
| Your voice (Colab, full precision) | 11.8% | **8.4%** |
| Your voice (laptop, int8, what dictate runs) | 10.5% | **8.9%** |
| Nigerian speakers it never heard | 6.4% | **4.6%** |
| UK English (forgetting check) | 4.4% | **3.0%** |

Numbers are word error rate: lower is better.

---

## Part 1: The explanation

### 1. What a speech model is

Think of a function, `text = model(audio)`. In ordinary code, someone writes the rules. Nobody can write rules for "this wobble in the sound wave is the letter *b*", so ML takes a different approach:

- Build a function with a huge number of adjustable numbers in it, called **weights** or **parameters**.
- Show it examples, and adjust the numbers until its outputs come out right.

Parakeet has **617 million** of these numbers. Before you touched it, NVIDIA had already adjusted them on a huge amount of mostly American English speech (about 120,000 hours, according to their model card). That's why it was already decent on your voice. It had just rarely heard a Nigerian accent, or words like "Danfo" and "Calabar".

**Fine-tuning** means starting from those already-good numbers and nudging them with your own examples. Training from scratch would mean starting from random numbers, which needs vastly more data and compute. Fine-tuning took one free GPU and about 6 hours of audio.

### 2. What happens inside, step by step

```
your voice → [spectrogram] → [encoder: 24 layers] → [decoder + joiner] → "Calabar is known for…"
```

1. **Spectrogram.** Raw audio is 16,000 numbers per second. The model first converts it into a picture of sound: time runs left to right, pitch bottom to top, and brightness shows loudness. To the model, speech is a pattern in that picture.
2. **Encoder (24 stacked layers).** Each layer takes the previous layer's understanding and refines it:
   - **Low layers** detect basic sounds: "this is a hiss", "this is a vowel".
   - **Middle layers** combine those into speech sounds like *sh* versus *s*.
   - **High layers** work out which word is likely, given the surrounding words.

   This ordering matters for section 6.
3. **Decoder and joiner.** These turn the encoder's understanding into text, one **token** at a time. A token is a word piece: Parakeet knows 1,024 of them (they're listed in `tokens.txt`). "Supabase" isn't one token; it gets spelled out from pieces like `▁Su` `pa` `base`. The "TDT" in the model's name means it also predicts how far to skip ahead in the audio after each token, which is why it's fast.

### 3. How the model learns: the training loop

This loop ran about 7,500 times in your training:

1. **Predict.** Feed it a few clips. It produces its best guess at the text.
2. **Loss.** Compare the guess to the true transcript and compute one number for how wrong it was. Lower is better.
3. **Gradient.** Calculus (handled automatically by PyTorch) works out, for each of the 617M numbers, which direction to nudge it to reduce the loss, and by how much.
4. **Step.** Nudge every number a tiny bit in that direction. The optimizer, **AdamW**, does the nudging. It's smarter than plain nudging because it remembers recent directions, a bit like momentum.

An analogy: you're blindfolded on a hilly field, trying to reach the lowest valley. The loss is your altitude. The gradient is feeling which way the ground slopes under your feet. A step moves you a little downhill.

**The learning rate** is the size of each step. You used **3e-5**, meaning 0.00003, which is tiny. That was deliberate:

- The model already sits in a good valley.
- Big steps would throw it out of that valley. It would learn your voice but forget English, a failure called **catastrophic forgetting**.
- Tiny steps move it toward a slightly better spot nearby.

**Warmup and cosine schedule:** the first 10% of steps ramp the learning rate up from zero, so the model isn't jolted at the start. After that it slowly shrinks toward zero, so the final steps are gentle refinements.

### 4. Your data, and why it was mixed

| Ingredient | Why it's in the mix |
|---|---|
| **Your 112 clips, repeated ×4** | The main target: your voice, your mic, your words. Without repeats, 8 minutes would be drowned out by 5 hours of other people. |
| **Nigerian English (OpenSLR 70)** | Many voices with your accent, so it learns the accent rather than memorising you specifically |
| **UK English (OpenSLR 83), about 1 h** | **Replay:** reminders of standard English, which guard against catastrophic forgetting |

That came to 3,758 clips and 6.1 hours.

**Train, validation and test splits.** This is the most important habit in ML:

- **Train:** clips the model learns from.
- **Validation:** clips used to check progress during training. It never learns from these.
- **Test:** clips locked away until the end, for an honest final score.

Why bother? A model can **memorise** its training clips instead of learning general patterns. That's called **overfitting**, and it's like a student who memorises past exam answers and then fails a new exam. Testing only on clips it never saw is the only way to know it really learned.

The notebook went further and kept whole **speakers** out of training for the Nigerian and UK tests. So "unseen Nigerian speakers 6.4% → 4.6%" means it got better at the accent itself, not just at those particular people.

### 5. Epochs, batches and steps

- **Epoch:** one full pass through all 3,758 clips. You ran **8**, so the model heard each clip 8 times. Your own clips were repeated ×4, so it heard those 32 times.
- **Batch:** how many clips go through together before one update. Averaging the "which way to nudge" signal over several clips makes it steadier than reacting to one clip at a time.
- **Gradient accumulation:** your run used batch 4 × accumulation 2. It processed 4 clips, held on to the nudge directions, processed 4 more, then took one step. The update is the same as batch 8, with half the memory.

### 6. The GPU crashes, and what they teach

**Why a GPU?** Each training step is billions of multiplications. A GPU does thousands in parallel; your laptop's CPU would have needed days.

**Why it ran out of memory.** Training needs far more memory than running the model. For each of the 617M numbers, training keeps:

| What | Bytes per number | Total |
|---|---|---|
| The weight itself | 4 | 2.5 GB |
| Its gradient | 4 | 2.5 GB |
| AdamW's memory (2 values) | 8 | 4.9 GB |
| **Total** | **16** | **≈ 10 GB** before any audio |

On top of that come **activations**: every layer's intermediate result for every clip in the batch. They're kept because the gradient calculation needs them. The Colab T4 GPU has 16 GB, which is why batch 8 and then batch 2 both crashed.

**Fix 1: mixed precision (fp16).** Most of the math runs on 16-bit numbers instead of 32-bit, which halves activation memory and is faster. The T4 supports fp16 but only imitates bf16 (a different 16-bit format), so the notebook picks fp16 there.

**Fix 2: freezing, the one that made it work.** The bottom 12 of the 24 encoder layers were set to "don't learn":

- **No gradient and no Adam memory** for about half the model, which roughly halves that 10 GB.
- **Frozen layers don't keep their activations,** because nothing is learned through them.
- **Accuracy barely suffers.** Remember section 2: low layers detect universal sounds like hisses and vowels, which are the same for every accent. Accent and vocabulary live in the upper layers and the decoder, and those stayed trainable.

Freezing lower layers and fine-tuning upper ones is a standard technique, a form of **transfer learning**.

### 7. Measuring it: word error rate (WER)

```
WER = (words substituted + words deleted + words inserted) / words in the correct transcript
```

- "Remind me to call…" → "Remind to call…" is 1 deletion.
- "Calaba" for "Calabar" is 1 substitution.
- The stock model's habit of repeating phrases ("Let's hand let's schedule…") counts as insertions. Your model fixed that.

Before scoring, both the true text and the guess are **normalized**: lowercased, punctuation stripped, "300" turned into "three hundred". That way "9 AM" and "nine a.m." aren't counted as errors. The notebook uses the exact same rules as `dictate bench`, so the numbers can be compared.

A caution: 26 test clips is about 250 words, so one word is about 0.4 points. Small differences are noise; a gain of 3 points is real.

### 8. Export: from training format to laptop format

Training ran in **PyTorch**, which is flexible but heavy. Your laptop runs **sherpa-onnx**, so step 8 of the notebook converted the model in two stages:

1. **ONNX export:** the model is written out as a fixed graph of operations, a portable format any runtime can execute. Think of it as compiling.
2. **int8 quantization:** each 32-bit weight is rounded to an 8-bit integer (256 possible values instead of billions). The model becomes about 4× smaller (2.4 GB → 650 MB) and much faster on a CPU, for a small accuracy cost.

That rounding is part of why the laptop measured **8.9%** where Colab measured **8.4%**. Stock Parakeet also shifted (11.8% → 10.5%), partly from the same conversion and partly from slightly different scoring setups. So compare like with like: on the laptop it's **10.5% → 8.9%**.

The final crash was the quantizer temporarily needing several copies of the 2.4 GB encoder in RAM. Running it in a separate process fixed that.

### 9. Why "Supabase" and "Danfo" still fail

Models learn from **frequency**. "Supabase" appeared perhaps once in 6 hours of audio, against hundreds of thousands of hours of "super" and "base" in the original training. One example can't outweigh that.

Also, your test clips are by design never trained on, so the exact sentences it failed on were never shown to it. The fix is more data: 15–20 new sentences that use your real work words, in varied contexts, then retrain.

---

## Part 2: The tutorial (doing it again)

Each retrain with more of your voice should improve the model. The whole loop takes about 2 hours, mostly waiting.

### Step 1: Record more of yourself (on your laptop)

Write your own sentences into a text file, one per line, using the words it gets wrong: Supabase, Vercel, Danfo, ship/sheep, client and project names. Use each word in a few different sentences. Then record them and package everything for Colab:

```
cd ~/Documents/C.O.D.E/dictate
uv run dictate enroll my-sentences.txt
uv run dictate export-data
```

- Aim for **20–30 minutes of recordings in total**. You have about 10 now. Plain `dictate enroll`, with no file, uses the built-in sentences.
- Speak the way you dictate, with your normal mic and room.
- `export-data` writes `~/dictate-voice.zip`, the file you upload to Colab. New recordings are added to your old ones, not replacing them.

### Step 2: Train in Colab (in your browser)

1. Go to https://colab.research.google.com and choose **File → Upload notebook** → `~/Documents/C.O.D.E/dictate/notebooks/finetune_parakeet_colab.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU → Save**.
3. Choose **Runtime → Run all**. When the upload button appears, pick `~/dictate-voice.zip`.
4. Keep the tab open. Training (step 6) shows a progress bar with a time estimate.
   - If the estimate is more than about 2.5 hours, stop the cell, set `EPOCHS = 5`, and run step 6 again. Free sessions get cut off.
5. Step 7 prints the stock vs. yours table. Save it somewhere.
6. Steps 8 and 9 export the model and save `dictate-model.zip` to Google Drive → My Drive.

**If something fails:**

| Symptom | Cause | What to do |
|---|---|---|
| `OutOfMemoryError` in step 6 | GPU memory full | Raise `FREEZE_LAYERS` to 16 and run step 6 again |
| Kernel restarted, names not defined | Colab reset the session | **Run all** again |
| Step 8 says "ran out of RAM" | Laptop-format conversion too big | Run step 8 again: `voice.nemo` is still on disk |
| Upload asks again after a reset | The reset lost everything | Re-upload `dictate-voice.zip` |

### Step 3: Install and compare (on your laptop)

Download `dictate-model.zip` from Google Drive to `~/Downloads`, then:

```
cd ~/Documents/C.O.D.E/dictate
uv run dictate import-model ~/Downloads/dictate-model.zip
uv run dictate bench parakeet parakeet:parakeet-my-voice
```

- `import-model` installs it to `~/.local/share/dictate/models/parakeet-my-voice`, replacing the previous version. To keep the old one, give the new one a name: `import-model ~/Downloads/dictate-model.zip v2` installs it as `parakeet-v2`.
- `bench` scores both models on your held-out clips.

### Step 4: Switch dictate over (only if the new one wins)

In `~/.config/dictate/config.toml`:

```toml
model = "parakeet:parakeet-my-voice"   # or "parakeet" for stock
```

Then restart the dictate service and delete the downloaded zip:

```
systemctl --user restart dictate
rm ~/Downloads/dictate-model.zip
```

### Knobs you can turn (notebook step 6 and the settings cell)

| Setting | Default | Turn it up when | Turn it down when |
|---|---|---|---|
| `PERSONAL_REPEAT` | 4 | No gain on your voice | General English got worse |
| `EPOCHS` | 8 | Still improving at the end | Colab session too long, or overfitting |
| `LR` | 3e-5 | Barely changes | General English got worse (forgetting) |
| `FREEZE_LAYERS` | 12 | Out of GPU memory | You have a bigger GPU (Colab Pro, A100) |
| `GENERAL_REPLAY_HOURS` | 1 | General English got worse | Never mind it otherwise |

Change one knob at a time, so you know what caused the difference.

---

## Cheat sheet

| Term | In one line |
|---|---|
| Weights / parameters | The adjustable numbers; the model's knowledge |
| Fine-tuning | Adjusting a trained model with new data |
| Loss | How wrong the model was on a batch |
| Gradient | Which way to nudge each weight to lower the loss |
| Learning rate | Size of each nudge |
| Epoch | One pass through all the training data |
| Batch / accumulation | Clips per update / doing a big batch in small pieces |
| Overfitting | Memorising the training data instead of learning |
| Catastrophic forgetting | Learning the new thing and losing the old |
| Replay data | Old-style data mixed in to prevent forgetting |
| Freezing | Locking layers so they don't change, saving memory |
| Mixed precision | Doing most math in 16-bit to save memory and time |
| Quantization | Storing weights with fewer bits: smaller and faster |
| WER | Share of words wrong; lower is better |
