"""
cross_check.py
Uses the bioclip library's OWN classify() method (trusted reference)
to classify a real test input, so we can compare against our ONNX pipeline.
"""
from bioclip import TreeOfLifeClassifier
from PIL import Image
import numpy as np
import onnxruntime as ort
import json

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# ─── 1. Create a tawny animal-like test image ───────────────────────────────
# Using a gradient from tawny/orange upper half to green lower half (like a lion on grass)
h, w = 480, 640
img_arr = np.zeros((h, w, 3), dtype=np.uint8)
# Upper half: tawny (lion fur)
img_arr[:h//2, :] = [210, 170, 100]
# Lower half: green (grass)
img_arr[h//2:, :] = [60, 140, 50]
img = Image.fromarray(img_arr).convert("RGB")
img.save("/tmp/lion_test.jpg")
print("Saved test image /tmp/lion_test.jpg")

# ─── 2. Run bioclip library's own classify() ───────────────────────────────
print("\n=== BioCLIP library classify() ===")
clf = TreeOfLifeClassifier()
try:
    result = clf.predict_image(img, top_k=5)
    print("Top-5 from library:")
    for r in result:
        print(f"  {r}")
except Exception as e:
    print(f"  predict_image failed: {e}")
    # Try alternate API
    try:
        result = clf.classify(img_path="/tmp/lion_test.jpg", top_k=5)
        for r in result:
            print(f"  {r}")
    except Exception as e2:
        print(f"  classify also failed: {e2}")

# ─── 3. Our ONNX pipeline ─────────────────────────────────────────────────
print("\n=== Our ONNX pipeline ===")
def preprocess(img):
    w_, h_ = img.size
    scale = 224 / min(w_, h_)
    sw, sh = max(round(w_*scale), 224), max(round(h_*scale), 224)
    img = img.resize((sw, sh), Image.BILINEAR)
    x0, y0 = (sw-224)//2, (sh-224)//2
    img = img.crop((x0, y0, x0+224, y0+224))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2,0,1)[np.newaxis]

labels = json.load(open("exported_models/bioclip2_animal_labels.json"))
embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
sess   = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")

inp = preprocess(img)
raw = sess.run(["image_embedding"], {"pixel_values": inp})[0][0]
norm = float(np.linalg.norm(raw))
emb  = raw / max(norm, 1e-8)
sims = embs @ emb
top5 = np.argsort(sims)[::-1][:5]
print(f"raw_norm={norm:.4f}")
print("Top-5:")
for r, idx in enumerate(top5):
    print(f"  {r+1}. {labels[idx]} sim={sims[idx]:.4f}")
