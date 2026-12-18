"""
diag2.py — writes results to a file to avoid terminal truncation
"""
import json, numpy as np, onnxruntime as ort
from PIL import Image
import sys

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

out = open("/tmp/diag2.txt", "w")

labels = json.load(open("exported_models/bioclip2_animal_labels.json"))
embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
sess   = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")

out.write(f"Labels: {len(labels)}, Embeddings: {embs.shape}\n")

# Synthetic tawny image
img = Image.fromarray(np.full((480,360,3), [200,165,100], dtype=np.uint8))
inp = preprocess(img)
raw = sess.run(["image_embedding"], {"pixel_values": inp})[0][0]
norm = float(np.linalg.norm(raw))
emb = raw / max(norm, 1e-8)
sims = embs @ emb

top15 = np.argsort(sims)[::-1][:15]
out.write(f"\nTop-15 for tawny image (raw_norm={norm:.4f}):\n")
for r, idx in enumerate(top15):
    out.write(f"  {r+1:2d}. [{idx:5d}] {labels[idx]:<45s} sim={sims[idx]:.4f}\n")

# Named species check
for name in ["Panthera leo", "Potamochoerus larvatus", "Panthera tigris", "Loxodonta africana"]:
    hits = [(i, l) for i, l in enumerate(labels) if name.lower() in l.lower()]
    if hits:
        i = hits[0][0]
        out.write(f"\n{name}: idx={i}, label='{labels[i]}', sim={sims[i]:.4f}\n")
    else:
        out.write(f"\n{name}: NOT FOUND\n")

# Check what labels near row 0 look like
out.write(f"\nFirst 20 labels:\n")
for i, l in enumerate(labels[:20]):
    out.write(f"  [{i:4d}] {l}  norm={np.linalg.norm(embs[i]):.4f}\n")

out.close()
print("Done — see /tmp/diag2.txt")
