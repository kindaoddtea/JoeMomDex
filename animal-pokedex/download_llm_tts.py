"""
download_llm_tts.py
===================
Downloads the LLM (SmolLM2-1.7B Q4_0) and Piper TTS model files.

Run inside WSL venv:
    source venv/bin/activate
    python download_llm_tts.py
"""
import subprocess
from pathlib import Path

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

def run(cmd):
    print(f"  $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

# ── SmolLM2-1.7B Q4_0 (faster ARM NEON dequant than Q4_K_M) ─────────────────
llm_path = OUT_DIR / "SmolLM2-1.7B-Instruct-Q4_0.gguf"
if not llm_path.exists():
    print("Downloading SmolLM2-1.7B-Instruct-Q4_0.gguf (~930 MB)…")
    run([
        "hf", "download",
        "bartowski/SmolLM2-1.7B-Instruct-GGUF",
        "SmolLM2-1.7B-Instruct-Q4_0.gguf",
        "--local-dir", str(OUT_DIR),
    ])
    print(f"  ✓ {llm_path}")
else:
    print(f"  ✓ LLM already present: {llm_path}")

# ── Piper TTS (en_US-lessac-medium) ──────────────────────────────────────────
piper_model = OUT_DIR / "en_US-lessac-medium.onnx"
piper_config = OUT_DIR / "en_US-lessac-medium.onnx.json"

BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium"

if not piper_model.exists():
    print("Downloading Piper TTS model (~25 MB)…")
    run(["wget", "-q", "-P", str(OUT_DIR), f"{BASE_URL}/en_US-lessac-medium.onnx"])
    print(f"  ✓ {piper_model}")
else:
    print(f"  ✓ Piper model already present: {piper_model}")

if not piper_config.exists():
    print("Downloading Piper TTS config…")
    run(["wget", "-q", "-P", str(OUT_DIR), f"{BASE_URL}/en_US-lessac-medium.onnx.json"])
    print(f"  ✓ {piper_config}")
else:
    print(f"  ✓ Piper config already present: {piper_config}")

print("\n\n✅ All model files ready in exported_models/")
print("Next step: Open Android Studio and run the export verification:")
print("  python verify_exports.py")
