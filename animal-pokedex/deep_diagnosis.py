"""
deep_diagnosis.py
Checks whether the model correctly predicts lions in Python,
and whether "Panthera leo" is even in the labels at all.
Also cross-checks the label/embedding row alignment.
"""
import json
import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

def preprocess(img):
    w, h = img.size
    scale = 224 / min(w, h)
    sw, sh = max(round(w*scale), 224), max(round(h*scale), 224)
    img = img.resize((sw, sh), Image.BILINEAR)
    x0, y0 = (sw-224)//2, (sh-224)//2
    img = img.crop((x0, y0, x0+224, y0+224))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2,0,1)[np.newaxis]

# Load
labels = json.load(open("exported_models/bioclip2_animal_labels.json"))
embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
sess   = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")

print(f"Labels: {len(labels)}, Embeddings: {embs.shape}")
print(f"Emb row 0 norm: {np.linalg.norm(embs[0]):.4f}")

# Check label search
for name in ["Panthera leo", "Potamochoerus larvatus", "Panthera tigris", "Felis catus"]:
    hits = [(i, l) for i, l in enumerate(labels) if name.lower() in l.lower()]
    if hits:
        print(f"  '{name}' found at indices: {hits[:3]}")
    else:
        print(f"  '{name}' NOT FOUND in labels")

# Check first 5 and last 5 labels
print(f"\nFirst 5 labels: {labels[:5]}")
print(f"Labels 100-105: {labels[100:105]}")

# Run on a synthetic "tawny" image and show detailed output
img = Image.fromarray(np.full((480,360,3), [200,165,100], dtype=np.uint8))
inp = preprocess(img)
raw = sess.run(["image_embedding"], {"pixel_values": inp})[0][0]
norm = np.linalg.norm(raw)
emb = raw / max(norm, 1e-8)
print(f"\nSynthetic tawny frame: raw_norm={norm:.4f}")
sims = embs @ emb
top5_idx = np.argsort(sims)[::-1][:5]
print("Top-5:")
for r, idx in enumerate(top5_idx):
    print(f"  {r+1}. [{idx:5d}] {labels[idx]:<45s} sim={sims[idx]:.4f}")

# What does Potamochoerus larvatus embed look like?
pot_hits = [(i,l) for i,l in enumerate(labels) if "Potamochoerus" in l]
if pot_hits:
    pi = pot_hits[0][0]
    pot_sim = float(embs[pi] @ emb)
    print(f"\nPotamochoerus larvatus [{pi}]: sim={pot_sim:.4f}")
    leo_hits = [(i,l) for i,l in enumerate(labels) if "Panthera leo" in l]
    if leo_hits:
        li = leo_hits[0][0]
        leo_sim = float(embs[li] @ emb)
        print(f"Panthera leo [{li}]: sim={leo_sim:.4f}")
        delta = leo_sim - pot_sim
        print(f"Delta (lion - bushpig): {delta:.4f} ({'lion wins' if delta > 0 else 'bushpig wins ← BUG'})")

# Check if row=Potamochoerus index gives a valid embedding
print(f"\nPotamochoerus embedding first 5 values: {embs[pi][:5] if pot_hits else 'N/A'}")
