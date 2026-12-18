# Animal Pokédex (Phase 0: Laptop Pipeline)

> **Zero-shot animal identification + Pokédex-style narration + robotic voice,
> all running 100% locally on your laptop.**

---

## Architecture

```
Image File
    │
    ▼
┌─────────────────────────────────────────┐
│  Stage 1: BioCLIP 2 (ViT-L/14)          │
│  Zero-shot species classification        │
│  No fine-tuning · ~1.5 GB download      │
└───────────────┬─────────────────────────┘
                │ species label
                ▼
┌─────────────────────────────────────────┐
│  Stage 2: SmolLM2-1.7B-Instruct GGUF    │
│  Local LLM via llama-cpp-python          │
│  Generates 3-sentence Pokédex narration  │
└───────────────┬─────────────────────────┘
                │ narration text
                ▼
┌─────────────────────────────────────────┐
│  Stage 3: Kokoro-82M TTS                │
│  Local ONNX voice synthesis              │
│  Outputs robotic .wav audio              │
└───────────────┬─────────────────────────┘
                │
                ▼
         outputs/<name>_narration.wav
         outputs/<name>_result.json
```

---

## Prerequisites

- **Python 3.11** (recommended; 3.10 also works)
- **~4 GB free disk space** (models + venv)
- Internet connection for first-time model downloads

---

## Setup

### 1. Create Virtual Environment

```bash
# Windows
py -3.11 -m venv venv
venv\Scripts\activate

# macOS/Linux
python3.11 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU acceleration (optional but faster):**
>
> _NVIDIA CUDA:_
>
> ```bash
> CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
> ```
>
> _Apple Silicon (Metal):_
>
> ```bash
> CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
> ```
>
> CPU-only is fine if you skip this; narration will just be a bit slower (~5-10 s).

### 3. Download the LLM (SmolLM2-1.7B-Instruct GGUF)

```bash
huggingface-cli download bartowski/SmolLM2-1.7B-Instruct-GGUF \
  SmolLM2-1.7B-Instruct-Q4_K_M.gguf \
  --local-dir models/llm --local-dir-use-symlinks False
```

Or download manually from:
`https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF`
→ save as `models/llm/SmolLM2-1.7B-Instruct-Q4_K_M.gguf`

### 4. Download Kokoro TTS Models (optional pre-fetch)

The TTS models download automatically on first run. To pre-download:

```bash
# Windows (PowerShell)
Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx" -OutFile "models/tts/kokoro-v1.0.onnx"
Invoke-WebRequest -Uri "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin" -OutFile "models/tts/voices-v1.0.bin"

# macOS/Linux
curl -L -o models/tts/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/tts/voices-v1.0.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

BioCLIP 2 downloads automatically (~1.5 GB, cached in `~/.cache/huggingface/`).

---

## Usage

**Run from inside the `animal-pokedex/` directory.**

```bash
# Single image
python main.py inputs/my_photo.jpg

# Multiple images (batch)
python main.py inputs/dog.jpg inputs/cat.jpg inputs/eagle.jpg
```

Output files appear automatically in `outputs/`:

- `<image_name>_narration.wav` - robotic Pokédex voice audio
- `<image_name>_result.json` - full JSON with species, confidence, narration, timings

### Example JSON Result

```json
{
  "image": "inputs/red_fox.jpg",
  "species": "Red Fox",
  "confidence": 0.91,
  "confidence_gap": 0.12,
  "top_5_candidates": [
    ["Red Fox", 0.91],
    ["Arctic Fox", 0.79],
    ["Coyote", 0.63],
    ["Striped Hyena", 0.51],
    ["Indian Grey Mongoose", 0.44]
  ],
  "narration": "Red Fox. The Cunning Creature. This agile predator thrives across forests and urban edges worldwide. Fun fact: a red fox can hear a mouse moving beneath twenty centimeters of snow.",
  "audio_file": "outputs/red_fox_narration.wav",
  "timings": {
    "classification_sec": 0.43,
    "narration_sec": 6.12,
    "tts_sec": 1.87
  },
  "total_sec": 8.42
}
```

---

## Project Structure

```
animal-pokedex/
├── venv/                          # virtual environment (gitignored)
├── models/                        # downloaded model weights (gitignored)
│   ├── llm/
│   │   └── SmolLM2-1.7B-Instruct-Q4_K_M.gguf
│   └── tts/
│       ├── kokoro-v1.0.onnx
│       └── voices-v1.0.bin
├── species_list/
│   └── common_species.txt         # ~250 candidate species
├── inputs/                        # drop your test images here
├── outputs/                       # generated .wav + .json files
├── src/
│   ├── __init__.py
│   ├── classifier.py              # Stage 1: BioCLIP 2 wrapper
│   ├── narrator.py                # Stage 2: LLM wrapper
│   ├── speaker.py                 # Stage 3: TTS wrapper
│   └── pipeline.py                # orchestrates all 3 stages
├── main.py                        # CLI entry point
├── requirements.txt
└── README.md
```

---

## Tuning Tips

| Parameter      | File                              | Guidance                                                  |
| -------------- | --------------------------------- | --------------------------------------------------------- |
| `n_threads`    | `narrator.py`                     | Set to your physical CPU core count                       |
| `n_gpu_layers` | `narrator.py`                     | `-1` = fully GPU-offloaded; `0` = CPU-only                |
| `voice`        | `speaker.py`                      | Try `am_adam`, `bm_george`, `bf_emma`                     |
| `bit_depth`    | `speaker.py`                      | Lower (e.g. 8) = more robotic; higher (e.g. 12) = cleaner |
| Species list   | `species_list/common_species.txt` | Add more lines to improve recall                          |

---

## Extending the Pipeline

- **Add more species**: edit `species_list/common_species.txt` — no retraining needed.
- **Change narration style**: edit `POKEDEX_SYSTEM_PROMPT` in `narrator.py`.
- **Swap TTS voice**: change the `voice` param in `PokedexSpeaker.__init__`.
- **Phase 1 (live camera)**: swap `main.py` to read from OpenCV `VideoCapture`.
- **Phase 2 (Android APK)**: package the pipeline with Chaquopy or export ONNX models for on-device inference.

---

_Phase 0 — laptop static-image pipeline. Phases 1+ will add live camera feed and mobile packaging._
