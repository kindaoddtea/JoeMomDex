# Joemomdex Architecture & System Overview

## 1. High-Level Architecture

Joemomdex is an on-device animal identification and capture engine engineered for the Qualcomm Snapdragon 8 Gen 5 mobile platform. It operates fully offline with sub-second inference latencies and zero cloud dependencies.

```
┌─────────────────────────────────────────────────────────────┐
│                     Jetpack Compose UI                      │
│   • ScannerScreen (Viewfinder, dual SCAN / CATCH actions)   │
│   • CatchAnimationOverlay (Radial bloom, sparkles, arcs)    │
│   • SaveCatchSheet (360p preview, autocomplete, nickname)   │
│   • CollectionScreen (3-column grid, tier chips, counts)    │
│   • CatchDetailScreen (Full photo, taxonomy, audio player)  │
└──────────────┬──────────────────────────────┬───────────────┘
               │                              │
┌──────────────▼─────────────┐ ┌──────────────▼───────────────┐
│        LivePipeline        │ │       CatchRepository         │
│  • FrameAnalyzer (CameraX) │ │  • Room DB: catches.db       │
│  • Streak voter (2-frame)  │ │  • PhotoStore (catches/)     │
│  • One-shot still capture  │ │  • Deterministic roller      │
│  • Best-frame retention    │ │  • Startup recovery          │
└──────────────┬─────────────┘ └──────────────┬───────────────┘
               │                              │
┌──────────────▼──────────────────────────────▼───────────────┐
│                  On-Device ML & Inference                   │
│  • InferenceBackend (Qualcomm QNN NPU / XNNPACK CPU)       │
│  • BioCLIP 2 (ViT-L/14, 768-d embeddings, ONNX Runtime)     │
│  • C++ SIMD Cosine Search (similarity.cpp, 447K species)    │
│  • Hierarchical Genus Consensus Rollup                      │
│  • Domestic Breed Classifiers (Dog & Cat)                   │
│  • SpeciesDb (FTS / SQLite 447K catalog)                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. Capture & Catch Pipeline

### 2.1 Dual CameraX Use-Case Configuration
The pipeline concurrently binds three CameraX use cases to the back camera:
- **Preview**: `1600x1200` rendered on `SurfaceView`.
- **ImageAnalysis**: `640x480` native target buffer feeding `FrameAnalyzer` via `STRATEGY_KEEP_ONLY_LATEST`.
- **ImageCapture**: `CAPTURE_MODE_MINIMIZE_LATENCY` (`4096x3072` sensor resolution) for instant one-shot still frames upon tapping **CATCH**.

### 2.2 Flows
- **Flow A (One-Shot CATCH):**
  1. Captures a still photo and freezes viewfinder immediately.
  2. Runs radial bloom pulse animation.
  3. Classifies photo once with BioCLIP 2 and breed router.
  4. Resolves taxonomic catch odds (`COMMON` to `LEGENDARY`).
  5. Deterministic SHA-256 roll (`u < p`).
  6. On success: opens `SaveCatchSheet` to edit nickname and common name.
  7. On break free or abstain: deletes pending photo, returns to camera.
- **Flow B (SCAN $\to$ CATCH IT):**
  1. Continual live analysis until 2-frame consensus streak confirms the species.
  2. Best frame of the streak is written as a pending 360p JPEG.
  3. User taps **CATCH IT** from confirmed card $\to$ reuses confirmed identity and rolls immediately without re-inference.
  4. Tapping **HOME** or starting a new scan cleans up the pending file.

---

## 3. Storage & Android Auto-Backup

### 3.1 Directory Layout
- **`cacheDir/pending_catch/`**: Temporary scratch area for in-flight captures and scans (`<uuid>.jpg`). Automatically pruned on app startup, HOME navigation, or catch failure.
- **`filesDir/catches/`**: Permanent storage for successfully caught specimens (`<uuid>.jpg`). Downsampled short-side to 360px JPEG (quality 90, typical size ~30 to 60 KB).
- **`databases/catches.db`**: Room SQLite database tracking caught specimen records, taxonomic hierarchy, nicknames, tiers, roll outcomes, and timestamps.

### 3.2 Android Auto-Backup Behavior
- **Default Inclusion:** Android Auto-Backup includes `context.filesDir` (which encompasses `filesDir/catches/`) and Room databases in Google Drive backups (up to 25 MB per app).
- **Lightweight Footprint:** Because all caught photos are 360p (~45 KB average), a user collection of 200 catches occupies less than 10 MB, well within the 25 MB Auto-Backup limit.
- **Cache Exclusion:** `cacheDir/pending_catch/` is excluded from backups by the OS, preventing uncommitted or transient capture photos from wasting backup quota.
- **Crash Recovery:** If an app process is terminated while the save sheet is open, catches remain in `PENDING_SAVE` state. On the next launch, `CatchRepository.onAppStart()` recovers them into `SAVED` status so no successful catch is ever lost.
