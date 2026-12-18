# Android APK Build: Handoff Guide

## What has been created

### Phase 1 export scripts (run on laptop, in WSL venv)

Located in `animal-pokedex/`:
| Script | Purpose | Output |
|--------|---------|--------|
| `export_bioclip_encoder.py` | ViT-L/14 → ONNX → INT8 | `exported_models/bioclip2_image_encoder_int8.onnx` (~330 MB) |
| `export_text_embeddings.py` | 867K species labels + FP16 embeddings | `exported_models/text_embeddings_fp16.npy` (~660 MB) |
| `export_breed_classifiers.py` | Dog + cat breed ViTs → ONNX → INT8 | `exported_models/*.onnx + *.json` (~25 MB each) |
| `download_llm_tts.py` | SmolLM2-1.7B Q4_0 + Piper TTS | `exported_models/*.gguf + *.onnx` (~955 MB) |

### Phase 2 Android project

Located in `AnimalPokedexAndroid/`:

- `settings.gradle.kts`, `app/build.gradle.kts`
- `AndroidManifest.xml`
- `ml/`: `BioCLIPClassifier.kt`, `BreedClassifier.kt`, `PokedexNarrator.kt`, `PokedexSpeaker.kt`
- `pipeline/`: `TemporalVoter.kt`, `LivePipeline.kt`, `FrameAnalyzer.kt`
- `data/`: `ModelManager.kt`
- `ui/screens/`: `CameraScreen.kt`, `DownloadScreen.kt`
- `MainActivity.kt`

---

## What YOU need to do first

### Step 1: Install Android Studio

Download: https://developer.android.com/studio  
Install SDK 34, Build Tools 34.0.0, NDK (latest), CMake from SDK Manager.

### Step 2: Download sherpa-onnx AAR

Go to: https://github.com/k2-fsa/sherpa-onnx/releases  
Find the latest Android release → download `sherpa-onnx-android.aar`  
Place it in: `AnimalPokedexAndroid/app/libs/sherpa-onnx-android.aar`

### Step 3: Open the Android project

Open `AnimalPokedexAndroid/` in Android Studio.  
Let Gradle sync, and it should download all Maven dependencies automatically.

### Step 4: Run Phase 1 export scripts (in WSL venv)

```bash
cd ./animal-pokedex
source venv/bin/activate
pip install onnxruntime onnx   # if not already installed

python export_bioclip_encoder.py    # ~20 min, 1.3 GB temp disk
python export_text_embeddings.py    # ~5 min
python export_breed_classifiers.py  # ~10 min
python download_llm_tts.py          # LLM already in models/, just copies
```

### Step 5: Upload to HuggingFace

Create a public repo at https://huggingface.co/new  
Upload all files from `exported_models/`  
Update `HF_BASE` URL in `ModelManager.kt` with your username/repo name.

### Step 6: Build and sideload

Enable USB debugging on your Redmi Note 11T 5G:  
Settings → About phone → tap "MIUI version" 7× → Developer Options → USB Debugging  
Then build + install:

```bash
cd AnimalPokedexAndroid
./gradlew assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
```

---

## Immediate code tasks remaining (for me)

1. **Wire up `kotlinllamacpp`** in `PokedexNarrator.kt` (pseudocode is there, needs actual API calls)
2. **Wire up sherpa-onnx** in `PokedexSpeaker.kt` (pseudocode is there, needs AAR import)
3. **Verify embedding extraction** (`export_text_embeddings.py` auto-detects attribute names; confirm it works before upload)
4. Add `accompanist-permissions` to `build.gradle.kts` (needed for CameraScreen.kt's permission handling)
