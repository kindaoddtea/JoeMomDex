# JoeMomDex

An offline, real-life Pokedex for animals on Android. No cloud APIs, no ChatGPT, and zero water wasted on remote servers. Point your phone camera at an animal to identify it from 447,000+ species, hear its description read out loud offline, and try to catch it into your personal Dex.

## What it does

- **Runs 100% offline on your phone:** Uses BioCLIP 2.5 (via ONNX Runtime with Qualcomm QNN NPU / XNNPACK CPU fallback) and a C++ SIMD cosine-similarity search (`similarity.cpp`) across 447,085 Animalia species embeddings.
- **Handles domestic dog & cat breeds:** Since all domestic cats share *Felis catus* and all domestic dogs share *Canis lupus familiaris*, a separate gate routes cats and dogs to dedicated breed classifiers.
- **Confidence voting:** High-confidence predictions lock in right away. Lower-confidence frames wait until the model gives the same answer twice in a row.
- **5-tier catching mechanic:** Animals are split into 5 tiers from Common to Legendary with different catch odds. Caught animals get saved to your local Dex (`catches.db`) with their photo, nickname, and stats.
- **Offline voice readout:** Reads the common name and a scraped Wikipedia description out loud using on-device text-to-speech.

## Repo layout

- `AnimalPokedexAndroid/` - Android app (Kotlin, Jetpack Compose, CameraX, Room, ONNX Runtime, and C++ JNI similarity search)
- `export/` - Python scripts to export the BioCLIP 2.5 encoder, build the 447K species embeddings, and train the cat/dog breed heads
- `animal-pokedex/` - Early laptop prototype and model prep/testing scripts
- `eval/` - Benchmark scripts for accuracy and breed routing
- `ARCHITECTURE.md` - Notes on the CameraX pipeline, storage layout, and Android auto-backup

## Getting started

### 1. Clone the repo

```bash
git clone https://github.com/kindaoddtea/JoeMomDex.git
cd JoeMomDex
```

### 2. Build the Android app

1. Open `AnimalPokedexAndroid/` in Android Studio (with Android SDK and NDK installed).
2. Connect an Android phone and build:
   ```bash
   cd AnimalPokedexAndroid
   ./gradlew assembleDebug
   ```
3. On first launch, `ModelManager.kt` downloads the quantized ONNX models, 447K species embeddings, and offline `species_v25.db` into the app's private storage. After that, everything runs completely offline.

### 3. Rebuilding the models yourself (optional)

Large model weights (`.onnx`, `.npy`, `.db`) are excluded from Git. If you want to generate them locally, check out the scripts in `export/`:
- `export/export_bioclip25_encoder.py` - Exports the BioCLIP 2.5 image encoder to ONNX
- `export/build_bioclip25_embeddings.py` - Builds the 447,085-species embedding matrix
- `export/train_bioclip25_heads.py` - Trains the domestic gate and cat/dog breed heads

## Architecture

Check [ARCHITECTURE.md](ARCHITECTURE.md) for the component diagram, capture flows, and storage details.
