"""
bioclip_direct_test.py
Use the bioclip library's internal model.encode_image() directly with the
correct preprocessing, and compare against our ONNX output for the same image.
"""
import torch
import numpy as np
import open_clip
from PIL import Image
import json, onnxruntime as ort

# ─── 1. Load BioCLIP 2 via open_clip (PyTorch reference) ─────────────────
print("Loading BioCLIP 2 via open_clip...")
model, preprocess_fn, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
model.eval()

# ─── 2. Create test image ─────────────────────────────────────────────────
img_arr = np.zeros((480, 640, 3), dtype=np.uint8)
img_arr[:240, :] = [210, 170, 100]  # tawny top half
img_arr[240:, :] = [60, 140, 50]   # green bottom half
img = Image.fromarray(img_arr)

# ─── 3. Get PyTorch embedding (ground truth preprocessing) ────────────────
with torch.no_grad():
    img_tensor = preprocess_fn(img).unsqueeze(0)  # bioclip's own preprocessing!
    pt_emb = model.encode_image(img_tensor, normalize=True).squeeze()
    pt_emb_np = pt_emb.numpy()

print(f"PyTorch embedding: shape={pt_emb_np.shape}, norm={np.linalg.norm(pt_emb_np):.4f}")
print(f"  First 5: {pt_emb_np[:5]}")

# ─── 4. Get ONNX embedding (our preprocessing) ────────────────────────────
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

def preprocess_onnx(img):
    w, h = img.size
    scale = 224 / min(w, h)
    sw, sh = max(round(w*scale), 224), max(round(h*scale), 224)
    img2 = img.resize((sw, sh), Image.BILINEAR)  # BILINEAR vs torchvision BICUBIC!
    x0, y0 = (sw-224)//2, (sh-224)//2
    img2 = img2.crop((x0, y0, x0+224, y0+224))
    arr = np.array(img2).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2,0,1)[np.newaxis]

sess = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")
inp_onnx = preprocess_onnx(img)
raw_onnx = sess.run(["image_embedding"], {"pixel_values": inp_onnx})[0][0]
onnx_emb = raw_onnx / max(np.linalg.norm(raw_onnx), 1e-8)

print(f"\nONNX embedding:    shape={onnx_emb.shape}, norm={np.linalg.norm(onnx_emb):.4f}")
print(f"  First 5: {onnx_emb[:5]}")

# ─── 5. How similar are the two embeddings? ───────────────────────────────
cosine_sim = float(pt_emb_np @ onnx_emb)
print(f"\nCosine(PyTorch, ONNX) = {cosine_sim:.4f}  (1.0=perfect, <0.9=bad)")

# ─── 6. Compare top-5 for both ────────────────────────────────────────────
embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
labels = json.load(open("exported_models/bioclip2_animal_labels.json"))

for label, emb in [("PyTorch", pt_emb_np), ("ONNX", onnx_emb)]:
    sims = embs @ emb
    top5 = np.argsort(sims)[::-1][:5]
    print(f"\nTop-5 ({label}):")
    for r, idx in enumerate(top5):
        print(f"  {r+1}. {labels[idx]} sim={sims[idx]:.4f}")
