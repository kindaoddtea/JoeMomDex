import json, numpy as np
emb = np.load("exported_models/bioclip1_animal_embeddings_fp32.npy")
with open("exported_models/bioclip1_animal_labels.json") as f:
    labels = json.load(f)
print(f"Total: {len(labels)} species, {emb.shape[1]}D")
print("\nCacatua species:")
for i, l in enumerate(labels):
    if "cacatua" in l.lower():
        print(f"  [{i}] {l}")
goffin = [i for i, l in enumerate(labels) if "goffiniana" in l.lower()]
print(f"\nGoffin matches: {goffin}")
if goffin:
    g = emb[goffin[0]]
    sims = emb @ g
    top_idx = np.argsort(sims)[::-1][:10]
    print("\nMost similar to goffiniana embedding:")
    for rank, idx in enumerate(top_idx):
        print(f"  #{rank+1}: {labels[idx]:40s} sim={sims[idx]:.4f}")
