"""
test_accuracy.py — Check if Cacatua goffiniana exists in the label set,
and test BioCLIP v1's ability to distinguish cockatoo species.
"""
import json
import numpy as np
import torch
import open_clip

print("1. Loading BioCLIP v1...")
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
model.eval()
tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")

print("2. Loading exported embeddings and labels...")
emb = np.load("exported_models/bioclip1_animal_embeddings_fp32.npy")
with open("exported_models/bioclip1_animal_labels.json") as f:
    labels = json.load(f)

print(f"   {emb.shape[0]} species, {emb.shape[1]}D")

# Check if Cacatua goffiniana is in the labels
print("\n3. Searching for cockatoo species in dataset...")
cockatoo_families = ["cacatua", "calyptorhynch", "eolophus", "nymphicus", "callocephalon", "probosciger"]
for family in cockatoo_families:
    matches = [(i, l) for i, l in enumerate(labels) if family in l.lower()]
    if matches:
        print(f"\n   '{family}' matches ({len(matches)}):")
        for i, l in matches:
            print(f"     [{i}] {l}")

goffin_idx = [i for i, l in enumerate(labels) if "goffiniana" in l.lower()]
print(f"\n   Exact 'goffiniana' matches: {goffin_idx}")
if not goffin_idx:
    print("   ❌ Cacatua goffiniana NOT FOUND in labels!")
    # Also check: maybe it's under a different name
    cacatua_matches = [(i, l) for i, l in enumerate(labels) if "cacatua" in l.lower()]
    print(f"\n   All Cacatua species ({len(cacatua_matches)}):")
    for i, l in cacatua_matches:
        print(f"     [{i}] {l}")

# Test: Use text-to-text similarity as a proxy
# Encode "a photo of Cacatua goffiniana" and see what text embeddings match
print("\n4. Text-to-text similarity test...")
test_text = "Cacatua goffiniana"
text_tokens = tokenizer([test_text])
with torch.no_grad():
    text_emb = model.encode_text(text_tokens, normalize=True).numpy()

sims = emb @ text_emb.T
sims = sims.squeeze()
top_idx = np.argsort(sims)[::-1][:10]
print(f"\n   Query: '{test_text}'")
print(f"   Top-10 text-to-text matches:")
for rank, idx in enumerate(top_idx):
    print(f"     #{rank+1}: {labels[idx]:40s} sim={sims[idx]:.4f}")

# Also check inter-species similarity between cockatoo species
if goffin_idx:
    g_emb = emb[goffin_idx[0]]
    # Find other cockatoos
    other_cockatoos = [(i, l) for i, l in enumerate(labels) if "cacatua" in l.lower() and i != goffin_idx[0]]
    print(f"\n5. Inter-species similarity (Goffin's vs other Cacatua):")
    for i, l in other_cockatoos[:5]:
        sim = float(np.dot(g_emb, emb[i]))
        print(f"   {l}: {sim:.4f}")
