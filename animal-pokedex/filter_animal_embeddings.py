"""
filter_animal_embeddings.py
============================
Filters the full 867K BioCLIP text embedding matrix (all life on Earth)
down to Animalia only (~50K species). This has TWO critical benefits:

  1. ACCURACY: Eliminates fungi/plants/bacteria competing with animals.
     BioCLIP's image-text cosine scores are all fairly close (0.60-0.70)
     so a random fungus can outscore "Panthera leo" for a lion image.

  2. SPEED: Reduces similarity search from 867K×768 to ~50K×768 (17x faster).
     The filtered embeddings (~76 MB) also fit entirely in Android RAM,
     eliminating page-fault latency from memory-mapping 1.3 GB.

Run inside WSL venv:
    source venv/bin/activate
    python filter_animal_embeddings.py

Outputs:
    exported_models/animal_embeddings_fp16.npy     — filtered embedding matrix
    exported_models/animal_labels.json             — matching species labels
"""
import json
import numpy as np
from pathlib import Path
from bioclip import TreeOfLifeClassifier

OUT_DIR = Path("exported_models")

# ── Load the original full-taxonomy data ─────────────────────────────────────
print("Loading TreeOfLifeClassifier (for taxonomy metadata)…")
clf = TreeOfLifeClassifier()

print("Reading txt_names to identify kingdoms…")
txt_names = clf.txt_names  # list of taxonomy path lists

# ── Identify Animalia rows ────────────────────────────────────────────────────
# Each entry looks like: [['Animalia', 'Chordata', ..., 'Genus', 'species'], ...]
# We collect all row indices where Kingdom == 'Animalia'
print("Filtering for kingdom Animalia…")
animal_indices = []
for i, entry in enumerate(txt_names):
    try:
        inner = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
        tokens = [t for t in inner if isinstance(t, str) and t.strip()]
        # First token is typically kingdom
        if tokens and tokens[0].lower() == "animalia":
            animal_indices.append(i)
    except Exception:
        continue

print(f"  Total species:  {len(txt_names)}")
print(f"  Animal species: {len(animal_indices)}")
print(f"  Filter ratio:   {len(animal_indices)/len(txt_names)*100:.1f}% of dataset kept")

# ── Load original labels and filter ──────────────────────────────────────────
print("\nLoading original species labels…")
with open(OUT_DIR / "species_labels.json") as f:
    all_labels = json.load(f)

animal_labels = [all_labels[i] for i in animal_indices]
print(f"  Sample animal labels: {animal_labels[:5]}")

# Check for lion
lion_idx_in_filtered = next((i for i, l in enumerate(animal_labels) if "panthera leo" in l.lower()), None)
print(f"  'Panthera leo' in filtered labels: {lion_idx_in_filtered is not None}")

# ── Load and filter embeddings ────────────────────────────────────────────────
print("\nLoading full embedding matrix (this may take a moment)…")
full_emb = np.load(OUT_DIR / "text_embeddings_fp16.npy")
print(f"  Full shape: {full_emb.shape}")

print("Filtering to animal rows…")
animal_indices_arr = np.array(animal_indices, dtype=np.int32)
animal_emb = full_emb[animal_indices_arr]
print(f"  Filtered shape: {animal_emb.shape}")

# Verify norms are still valid
sample_norms = np.linalg.norm(animal_emb[:100].astype(np.float32), axis=1)
print(f"  Row norms (first 100, should be ~1.0): min={sample_norms.min():.4f}, max={sample_norms.max():.4f}")

# ── Save filtered data ────────────────────────────────────────────────────────
print("\nSaving filtered embeddings…")
emb_path = OUT_DIR / "animal_embeddings_fp16.npy"
np.save(str(emb_path), animal_emb)
size_mb = emb_path.stat().st_size / 1e6
print(f"  ✓ {emb_path} ({size_mb:.0f} MB) — down from ~660 MB!")

labels_path = OUT_DIR / "animal_labels.json"
with open(labels_path, "w") as f:
    json.dump(animal_labels, f)
size_mb_l = labels_path.stat().st_size / 1e6
print(f"  ✓ {labels_path} ({size_mb_l:.1f} MB)")

# ── Quick sanity check ────────────────────────────────────────────────────────
print("\nSanity check: top-5 most similar species to 'Panthera leo' embedding…")
if lion_idx_in_filtered is not None:
    lion_emb = animal_emb[lion_idx_in_filtered].astype(np.float32)
    animal_emb_fp32 = animal_emb.astype(np.float32)
    sims = animal_emb_fp32 @ lion_emb
    top5 = np.argsort(sims)[::-1][:5]
    for rank, idx in enumerate(top5):
        print(f"  #{rank+1}: [{idx}] \"{animal_labels[idx]}\" (sim={sims[idx]:.4f})")

print("\n✅ Done! Now upload to HuggingFace:")
print("   hf upload kindaoddtea/animal-pokedex-models exported_models/animal_embeddings_fp16.npy animal_embeddings_fp16.npy")
print("   hf upload kindaoddtea/animal-pokedex-models exported_models/animal_labels.json animal_labels.json")
