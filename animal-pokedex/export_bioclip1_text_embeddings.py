"""
export_bioclip1_text_embeddings.py
==================================
Exports text embeddings from BioCLIP v1 (ViT-B/16, 512 dimensions),
filters them to the Animalia kingdom only (~50K species), and saves
as FP32.

Why FP32?
The embeddings are small enough (50K * 512 floats = ~100MB) to stay in
FP32 in Android memory, allowing instant similarity search without the
latency overhead of FP16->FP32 conversion on every query.

Run inside WSL venv:
    source venv/bin/activate
    python export_bioclip1_text_embeddings.py

Outputs:
    exported_models/bioclip1_animal_embeddings_fp32.npy
    exported_models/bioclip1_animal_labels.json
"""
import json
import numpy as np
import torch
from pathlib import Path
from bioclip import TreeOfLifeClassifier
import open_clip

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

print("1. Loading TreeOfLifeClassifier (for taxonomy and raw text embeddings)…")
clf = TreeOfLifeClassifier()
txt_names = clf.txt_names

# ── 1. Identify Chordata rows and extract labels ──────────────────────────────────────
print("\n2. Filtering for phylum Chordata (vertebrates - mammals, birds, reptiles, fish)…")
animal_indices = []
animal_labels = []

for i, entry in enumerate(txt_names):
    try:
        inner = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
        tokens = [t for t in inner if isinstance(t, str) and t.strip()]
        
        # Check if phylum involves Chordata 
        # (BioCLIP taxonomy often lists ['Animalia', 'Chordata', ...])
        tokens_lower = [t.lower() for t in tokens]
        if "chordata" in tokens_lower:
            animal_indices.append(i)
            # Create scientific name "Genus species"
            if len(tokens) >= 2:
                label = f"{tokens[-2]} {tokens[-1]}"
            elif len(tokens) == 1:
                label = tokens[-1]
            else:
                label = str(entry)
            animal_labels.append(label)
    except Exception:
        continue

print(f"  Total species:    {len(txt_names)}")
print(f"  Chordata species: {len(animal_indices)}")

# ── 2. Get embeddings ──────────────────────────────────────────────────────────
# Try attribute extraction first (faster)
txt_emb = None
for attr_path in [("txt_embeddings",), ("_txt_embeddings",), ("model", "txt_embeddings"), ("model", "_txt_embeddings")]:
    obj = clf
    try:
        for a in attr_path:
            obj = getattr(obj, a)
        if obj is not None:
            txt_emb = obj
            print(f"\n3. Found pre-computed embeddings at: clf.{'.'.join(attr_path)}")
            break
    except AttributeError:
        continue

if isinstance(txt_emb, torch.Tensor):
    txt_emb = txt_emb.cpu().float().numpy()
elif hasattr(txt_emb, 'numpy'):
    txt_emb = txt_emb.numpy()

# Note: BioCLIP v1 uses 512 dimensions, BioCLIP v2 uses 768.
# TreeOfLifeClassifier by default loads BioCLIP v2.
# We MUST use the BioCLIP v1 text embeddings.
if txt_emb is not None and (txt_emb.shape[-1] == 768 or txt_emb.shape[0] == 768):
    print("  Detected 768D embeddings (v2). We need 512D for v1. Recomputing...")
    txt_emb = None

if txt_emb is None:
    print("\n3. Computing 512D text embeddings using BioCLIP v1...")
    model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
    model.eval().cpu()
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
    
    # We only need the embeddings for the animal rows
    print("  Tokenizing animal names...")
    # The original BioCLIP tokenizes the full taxonomy path, space-separated
    animal_full_names = []
    for i in animal_indices:
        entry = txt_names[i]
        inner = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
        tokens = [t for t in inner if isinstance(t, str) and t.strip()]
        animal_full_names.append(" ".join(tokens))
    
    batched_embeddings = []
    batch_size = 1024
    
    with torch.no_grad():
        for start_idx in range(0, len(animal_full_names), batch_size):
            end_idx = min(start_idx + batch_size, len(animal_full_names))
            batch_texts = animal_full_names[start_idx:end_idx]
            
            if start_idx % 10240 == 0:
                print(f"  Processed {start_idx}/{len(animal_full_names)}...")
                
            text_tokens = tokenizer(batch_texts)
            text_features = model.encode_text(text_tokens)
            batched_embeddings.append(text_features.cpu().numpy())
            
    filtered_emb = np.vstack(batched_embeddings)
else:
    # We had pre-computed ones that fit, just grab the animal rows
    print("  Filtering pre-computed embeddings to animal rows...")
    
    # Transpose if stored as (dim, N) instead of (N, dim)
    if txt_emb.shape[0] != len(txt_names) and txt_emb.shape[1] == len(txt_names):
        print(f"  Transposing from {txt_emb.shape} → ({txt_emb.shape[1]}, {txt_emb.shape[0]})")
        txt_emb = txt_emb.T
        
    animal_indices_arr = np.array(animal_indices, dtype=np.int32)
    filtered_emb = txt_emb[animal_indices_arr]

print(f"  Filtered shape: {filtered_emb.shape}, dtype: {filtered_emb.dtype}")

# ── 3. Normalize and save ──────────────────────────────────────────────────────
print("\n4. Normalizing and saving as FP32…")
norms = np.linalg.norm(filtered_emb, axis=1, keepdims=True)
filtered_emb_normed = filtered_emb / np.maximum(norms, 1e-8)

# explicitly save as float32
emb_fp32 = filtered_emb_normed.astype(np.float32)
emb_path = OUT_DIR / "bioclip1_animal_embeddings_fp32.npy"
np.save(str(emb_path), emb_fp32)
size_mb = emb_path.stat().st_size / 1e6
print(f"  ✓ {emb_path} ({size_mb:.1f} MB, FP32, {emb_fp32.shape[1]}D)")

labels_path = OUT_DIR / "bioclip1_animal_labels.json"
with open(labels_path, "w") as f:
    json.dump(animal_labels, f)
size_mb_l = labels_path.stat().st_size / 1e6
print(f"  ✓ {labels_path} ({size_mb_l:.1f} MB)")

print("\n✅ Done! Now upload to HuggingFace:")
print("   hf upload kindaoddtea/animal-pokedex-models exported_models/bioclip1_image_encoder_fp32.onnx bioclip1_image_encoder_fp32.onnx")
print("   hf upload kindaoddtea/animal-pokedex-models exported_models/bioclip1_animal_embeddings_fp32.npy bioclip1_animal_embeddings_fp32.npy")
print("   hf upload kindaoddtea/animal-pokedex-models exported_models/bioclip1_animal_labels.json bioclip1_animal_labels.json")
