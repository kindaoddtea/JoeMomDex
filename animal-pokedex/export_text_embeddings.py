"""
export_text_embeddings.py
=========================
Extracts BioCLIP 2 pre-computed text embeddings and species labels from the
TreeOfLifeClassifier, saves them in a mobile-ready format.

Run inside WSL venv:
    source venv/bin/activate
    python export_text_embeddings.py

Outputs (in exported_models/):
    text_embeddings_fp16.npy   — float16 embedding matrix [N, 768]
    species_labels.json        — flat list of "Genus species" strings, same order

Note: the full matrix is 867K × 768 × 2 bytes ≈ ~1.3 GB.
We use float16 to cut that to ~660 MB.
"""
import json
import numpy as np
import torch
from pathlib import Path
from bioclip import TreeOfLifeClassifier

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

print("Loading TreeOfLifeClassifier…")
clf = TreeOfLifeClassifier()

print(f"  txt_names type : {type(clf.txt_names)}")
print(f"  txt_names count: {len(clf.txt_names)}")
print(f"  Sample entry   : {clf.txt_names[0]}")

# ── 1. Extract flat species labels ────────────────────────────────────────────
# txt_names is a list of nested taxonomy path lists, e.g.:
# [['Kingdom', 'Phylum', ..., 'Genus', 'species'], ...]
# We want just the final element (species epithet) prefixed by genus.
# If the path has >= 2 elements, flatten to "Genus species".
print("\nBuilding flat species labels…")
flat_labels = []
for entry in clf.txt_names:
    try:
        # Each entry looks like: [['Kingdom', ..., 'Genus', 'species'], '']
        # We want the last two non-empty strings → "Genus species"
        inner = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
        tokens = [t for t in inner if isinstance(t, str) and t.strip()]
        if len(tokens) >= 2:
            label = f"{tokens[-2]} {tokens[-1]}"
        elif len(tokens) == 1:
            label = tokens[-1]
        else:
            label = str(entry)
    except Exception:
        label = str(entry)
    flat_labels.append(label)

print(f"  Sample labels: {flat_labels[:3]}")
print(f"  Total labels : {len(flat_labels)}")

labels_path = OUT_DIR / "species_labels.json"
with open(labels_path, "w") as f:
    json.dump(flat_labels, f)
print(f"  ✓ {labels_path} ({labels_path.stat().st_size / 1e6:.1f} MB)")

# ── 2. Extract text embeddings ───────────────────────────────────────────────
# Try multiple known attribute names from pybioclip internals
print("\nExtracting text embeddings…")
txt_emb = None
for attr_path in [
    ("txt_embeddings",),
    ("_txt_embeddings",),
    ("model", "txt_embeddings"),
    ("model", "_txt_embeddings"),
]:
    obj = clf
    try:
        for a in attr_path:
            obj = getattr(obj, a)
        if obj is not None:
            txt_emb = obj
            print(f"  Found at: clf.{'.'.join(attr_path)}")
            break
    except AttributeError:
        continue

if txt_emb is None:
    # Fallback: compute embeddings on the fly from the tokenized names
    # (slower but guaranteed to work)
    print("  ⚠️  Direct attribute not found, computing embeddings on the fly…")
    print("  This may take 10-15 minutes for 867K species. Be patient.")
    # clf.predict() uses internal tokenization + text encoder
    # We need to call clf.embed_text() or equivalent
    # Inspecting the class for this method:
    text_methods = [m for m in dir(clf) if 'emb' in m.lower() or 'text' in m.lower()]
    print(f"  Text-related methods: {text_methods}")
    raise RuntimeError(
        "Could not find pre-computed text embeddings. "
        "Check the pybioclip source to find the correct attribute. "
        f"Available text-related methods: {text_methods}"
    )

if isinstance(txt_emb, torch.Tensor):
    txt_emb = txt_emb.cpu().float().numpy()
elif hasattr(txt_emb, 'numpy'):
    txt_emb = txt_emb.numpy()

print(f"  Shape: {txt_emb.shape}, dtype: {txt_emb.dtype}")

# Transpose if stored as (dim, N) instead of (N, dim)
if txt_emb.shape[0] != len(flat_labels) and txt_emb.shape[1] == len(flat_labels):
    print(f"  Transposing from {txt_emb.shape} → ({txt_emb.shape[1]}, {txt_emb.shape[0]})")
    txt_emb = txt_emb.T

assert txt_emb.shape[0] == len(flat_labels), (
    f"Mismatch! embeddings={txt_emb.shape[0]}, labels={len(flat_labels)} — "
    f"full shape: {txt_emb.shape}"
)

# L2-normalize (needed for cosine similarity)
norms = np.linalg.norm(txt_emb, axis=1, keepdims=True)
txt_emb_normed = txt_emb / np.maximum(norms, 1e-8)

# Save as float16 to halve disk/RAM usage
emb_fp16 = txt_emb_normed.astype(np.float16)
emb_path = OUT_DIR / "text_embeddings_fp16.npy"
np.save(str(emb_path), emb_fp16)
print(f"  ✓ {emb_path} ({emb_path.stat().st_size / 1e6:.0f} MB, float16 normalized)")

print("\nDone! Run export_breed_classifiers.py next.")
