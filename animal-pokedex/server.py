"""
Persistent pipeline server — load models ONCE, process many images.

Usage:
    python server.py

Then in a second terminal (or just type directly):
    inputs/image.png   ← press Enter
    inputs/bird.jpg    ← press Enter
    Ctrl+C             ← to quit

Models stay loaded in memory so each subsequent image runs at inference
speed only (~2-3s) with no repeat import/loading cost.
"""
import sys

print("⏳ Importing libraries (torch, bioclip, transformers, llama-cpp)...",
      flush=True, end=" ")
from src.pipeline import PokedexPipeline   # noqa: E402  (heavy imports here)
print("done.\n")

print("⏳ Loading models into memory...", flush=True)
pipeline = PokedexPipeline()

print("\n" + "═" * 60)
print("  ✅  Pokédex pipeline ready!")
print("  Paste image paths below (one per line). Ctrl+C to quit.")
print("═" * 60 + "\n")

for line in sys.stdin:
    image_path = line.strip()
    if not image_path:
        continue
    print(f"\n{'='*60}")
    print(f"Processing: {image_path}")
    print("=" * 60)
    try:
        pipeline.run(image_path)
    except FileNotFoundError:
        print(f"  ✗ File not found: {image_path}")
    except Exception as e:
        print(f"  ✗ ERROR: {e}")
