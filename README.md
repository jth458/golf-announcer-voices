# Golf Broadcast Announcer Voices

Locked text-to-speech announcer voices for the golf game / golf broadcast video, plus
everything needed to reproduce them. Two commentators:

- **Jim Golf** — dry, classic British golf commentator
- **Bob Chip** — American ex-pro, more heart and emotion

Both voices are produced by **voice-cloning** an open-source reference clip with a local
TTS model. The voice identity comes from the reference audio, not from a fine-tuned
checkpoint — there are no custom model weights to download.

---

## Model

| | |
|---|---|
| **Model** | [`nari-labs/Dia-1.6B-0626`](https://huggingface.co/nari-labs/Dia-1.6B-0626) (Dia 1.6B) |
| **Type** | Open-source (Apache-2.0) dialogue TTS with zero-shot voice cloning |
| **Runtime** | Local GPU, `compute_dtype="float16"` |
| **Library** | [`nari-labs/dia`](https://github.com/nari-labs/dia) |

> **There are no custom weights.** "The weights" below means the Dia **generation
> parameters** used at inference — Dia 1.6B is used as-is, conditioned on a short
> reference clip per voice.

---

## Weights (generation parameters)

Identical for both announcers:

| Parameter | Value |
|---|---|
| `cfg_scale` | `3.5` |
| `temperature` | `1.35` |
| `top_p` | `0.86` |
| `cfg_filter_top_k` | `40` |
| `max_tokens` | `1500` |

---

## Seeds

| Announcer | Winning seed | Winning sample |
|---|---|---|
| **Jim Golf** | `740` | [`voices/jim_golf_winning_sample_seed740.mp3`](voices/jim_golf_winning_sample_seed740.mp3) |
| **Bob Chip** | `1168` | [`voices/bob_chip_winning_sample_seed1168.mp3`](voices/bob_chip_winning_sample_seed1168.mp3) |

> ⚠️ **Seeds are not guaranteed reproducible on this GPU.** Dia's sampling loop amplifies
> CUDA floating-point non-determinism, so the same seed can produce a clean read one run
> and a babbled/over-long read the next. The seeds above are the rolls that produced the
> kept samples. **The kept `winning_sample` MP3s are the real artifacts.** When generating
> new lines, roll several seeds per line and keep the clean takes (a clean read lands near
> the line's natural spoken length; runs that balloon to ~12s are the model trailing into
> repetition).

---

## Voice references (the actual voice identity)

Both reference clips are **CC0-1.0** male English voices sampled from the
[`MushanW/GLOBE`](https://huggingface.co/datasets/MushanW/GLOBE) dataset.

| Announcer | Speaker | Accent | Age | Reference clip |
|---|---|---|---|---|
| **Jim Golf** | `S_009785` | England English | 50s | [`voices/jim_golf_reference.flac`](voices/jim_golf_reference.flac) |
| **Bob Chip** | `S_000097` | United States English | 30s | [`voices/bob_chip_reference.flac`](voices/bob_chip_reference.flac) |

Each clone needs the reference clip **and its exact transcript**, because Dia prepends the
transcript to the prompt:

- **Jim Golf** transcript: `gore was promoted to partnership and the firm was renamed smiths and gore.`
- **Bob Chip** transcript: `similarities between pottery among different sites is a trait commonly looked for by archaeologists.`

---

## How to clone a new line

```bash
# 1. Build the prompt audio (mono, 44.1 kHz) from the reference clip:
ffmpeg -i voices/jim_golf_reference.flac -ar 44100 -ac 1 jim_prompt.wav
```

```python
import torch
from dia.model import Dia

model = Dia.from_pretrained("nari-labs/Dia-1.6B-0626", compute_dtype="float16")

REFERENCE_TRANSCRIPT = "gore was promoted to partnership and the firm was renamed smiths and gore."
NEW_LINE = "That ball is all over the flag."

# Dia conditions on: [S1] <reference transcript>\n[S1] <your new line>
text = f"[S1] {REFERENCE_TRANSCRIPT}\n[S1] {NEW_LINE}"

torch.manual_seed(740)  # roll seeds; keep clean takes
audio = model.generate(
    text,
    audio_prompt="jim_prompt.wav",
    cfg_scale=3.5,
    temperature=1.35,
    top_p=0.86,
    cfg_filter_top_k=40,
    max_tokens=1500,
    use_torch_compile=False,
)
model.save_audio("jim_line.mp3", audio)
```

For a **two-speaker Jim ↔ Bob dialogue**: concatenate both prompt wavs, label the
transcript lines `[S1]` (Jim) and `[S2]` (Bob), then continue with alternating `[S1]`/`[S2]`
lines for the dialogue.

See [`manifest.json`](manifest.json) for the same data in machine-readable form.

---

## License

- Model: Dia 1.6B — Apache-2.0 (nari-labs)
- Voice reference clips: **CC0-1.0** (MushanW/GLOBE)
