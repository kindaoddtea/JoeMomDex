"""
export_bioclip2_text_embeddings.py  — FIXED v3
================================================
Exports BioCLIP 2 text embeddings using visual prompts instead of raw
taxonomy strings. BioCLIP's image encoder responds to visual language
("a photo of a lion"), not taxonomy paths ("Animalia Chordata Mammalia...").

Uses ensemble prompting (multiple templates averaged) to improve accuracy.

Run:
    source venv/bin/activate
    python export_bioclip2_text_embeddings.py

Output:
    exported_models/bioclip2_animal_embeddings_fp32.npy
    exported_models/bioclip2_animal_labels.json
"""
import json
import numpy as np
import torch
import open_clip
from pathlib import Path
from bioclip import TreeOfLifeClassifier

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

# Single prompt template - fast and highly effective for standard CLIP models
TEMPLATES = [
    "a photo of a {}.",
]

print("1. Loading TreeOfLifeClassifier (for species list)…")
clf = TreeOfLifeClassifier()
txt_names = clf.txt_names

print("\n2. Filtering for phylum Chordata…")
animal_labels = []   # "Genus species" display labels

for i, entry in enumerate(txt_names):
    try:
        inner  = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
        tokens = [t for t in inner if isinstance(t, str) and t.strip()]
        if "chordata" in [t.lower() for t in tokens]:
            # Display label: "Genus species" (last two tokens)
            label = f"{tokens[-2]} {tokens[-1]}" if len(tokens) >= 2 else tokens[-1]
            animal_labels.append(label)
    except Exception:
        continue

print(f"   Chordata species: {len(animal_labels)}")

print("\n3. Loading BioCLIP 2 (ViT-L/14) for text encoding…")
model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
model.eval().cpu()
tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
print(f"   text output_dim={model.text_projection.shape[-1]}")   # should be 768

print("\n4. Computing ensemble text embeddings in batches…")
batch_size = 256
all_embs = []

with torch.no_grad():
    for start in range(0, len(animal_labels), batch_size):
        end   = min(start + batch_size, len(animal_labels))
        batch = animal_labels[start:end]

        if start % 5000 == 0:
            print(f"   {start}/{len(animal_labels)}…", flush=True)

        # Average over all prompt templates (ensemble)
        template_embs = []
        for tmpl in TEMPLATES:
            prompts = [tmpl.format(name) for name in batch]
            toks    = tokenizer(prompts)
            feats   = model.encode_text(toks, normalize=True)   # (B, 768)
            template_embs.append(feats.cpu().numpy())

        # Average and re-normalize
        avg = np.mean(template_embs, axis=0)   # (B, 768)
        norms = np.linalg.norm(avg, axis=1, keepdims=True)
        avg_normed = avg / np.maximum(norms, 1e-8)
        all_embs.append(avg_normed.astype(np.float32))

emb = np.vstack(all_embs)
print(f"   Embeddings shape: {emb.shape}")    # (N, 768)
print(f"   Row norms: min={np.linalg.norm(emb, axis=1).min():.4f}, max={np.linalg.norm(emb, axis=1).max():.4f}")

print("\n5. Saving…")
np.save(str(OUT_DIR / "bioclip2_animal_embeddings_fp32.npy"), emb)
with open(OUT_DIR / "bioclip2_animal_labels.json", "w") as f:
    json.dump(animal_labels, f)

emb_mb = (OUT_DIR / "bioclip2_animal_embeddings_fp32.npy").stat().st_size / 1e6
print(f"   ✅ bioclip2_animal_embeddings_fp32.npy  ({emb_mb:.1f} MB)")
print(f"   ✅ bioclip2_animal_labels.json  ({len(animal_labels)} labels)")

# Quick sanity — check known animals
for name in ["Panthera leo", "Canis lupus", "Loxodonta africana"]:
    hits = [(i, l) for i, l in enumerate(animal_labels) if name.lower() in l.lower()]
    print(f"   {name}: {'found at idx='+str(hits[0][0]) if hits else 'NOT FOUND'}")

print("\n6. Upload:")
print("   huggingface-cli upload kindaoddtea/animal-pokedex-models exported_models/bioclip2_animal_embeddings_fp32.npy bioclip2_animal_embeddings_fp32.npy")
print("   huggingface-cli upload kindaoddtea/animal-pokedex-models exported_models/bioclip2_animal_labels.json bioclip2_animal_labels.json")
