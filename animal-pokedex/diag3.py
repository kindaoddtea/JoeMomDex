"""
diag3.py — targeted diagnosis: top-5 + named species sims
"""
import json, numpy as np, onnxruntime as ort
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

labels = json.load(open("exported_models/bioclip2_animal_labels.json"))
embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
sess   = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")

# Tawny image
img = Image.fromarray(np.full((480,360,3), [200,165,100], dtype=np.uint8))
inp = preprocess(img)
raw = sess.run(["image_embedding"], {"pixel_values": inp})[0][0]
norm = float(np.linalg.norm(raw))
emb = raw / max(norm, 1e-8)
sims = embs @ emb

print(f"raw_norm={norm:.4f}")
top5 = np.argsort(sims)[::-1][:5]
for r, idx in enumerate(top5):
    print(f"TOP{r+1}|{idx}|{labels[idx]}|{sims[idx]:.4f}")

# Named
for name in ["Panthera leo", "Potamochoerus larvatus"]:
    hits = [(i,l) for i,l in enumerate(labels) if name.lower() in l.lower()]
    if hits:
        i = hits[0][0]
        print(f"NAMED|{name}|{i}|{labels[i]}|{sims[i]:.4f}")
    else:
        print(f"NAMED|{name}|NOT_FOUND")
