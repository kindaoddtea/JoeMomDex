"""
diagnose_android.py
===================
Verifies the ONNX image encoder and text embeddings are aligned.
Run with:  source venv/bin/activate && python diagnose_android.py
"""
import json
import time
import numpy as np
import torch
import open_clip
import onnxruntime as ort
from PIL import Image
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
ONNX_PATH   = "exported_models/bioclip2_image_encoder_fp16.onnx"
EMB_PATH    = "exported_models/text_embeddings_fp16.npy"
LABELS_PATH = "exported_models/species_labels.json"
TEST_IMAGE  = "inputs/test_image.jpg"   # any local image file

def make_test_image():
    """Create a synthetic 224×224 RGB image if no test image exists."""
    img = Image.new("RGB", (640, 480), color=(200, 150, 50))
    img.save(TEST_IMAGE)
    print(f"  Created synthetic test image: {TEST_IMAGE}")

# ── 1. Load ONNX session ─────────────────────────────────────────────────────
print("=" * 60)
print("1. Loading ONNX model…")
sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
print(f"   Input name : {sess.get_inputs()[0].name}")
print(f"   Output name: {sess.get_outputs()[0].name}")
print(f"   Input shape: {sess.get_inputs()[0].shape}")
print(f"   Output shape: {sess.get_outputs()[0].shape}")

# ── 2. Load PyTorch BioCLIP 2 ────────────────────────────────────────────────
print("\n2. Loading PyTorch BioCLIP 2…")
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
model.eval().cpu()
print(f"   Model loaded OK, visual type: {type(model.visual).__name__}")

# ── 3. Create test image & preprocess identically ────────────────────────────
print("\n3. Preprocessing test image…")
p = Path(TEST_IMAGE)
if not p.exists():
    Path("inputs").mkdir(exist_ok=True)
    make_test_image()

img_pil = Image.open(TEST_IMAGE).convert("RGB")
img_tensor = preprocess(img_pil).unsqueeze(0)  # [1, 3, 224, 224]
print(f"   Tensor shape: {img_tensor.shape}, range: [{img_tensor.min():.3f}, {img_tensor.max():.3f}]")
print(f"   Tensor[0,0,:5] = {img_tensor[0,0,0,:5].tolist()}")

# ── 4. PyTorch inference ─────────────────────────────────────────────────────
print("\n4. PyTorch inference…")
with torch.no_grad():
    t0 = time.time()
    pt_emb = model.visual(img_tensor).squeeze(0).numpy()
    t1 = time.time()
pt_emb_norm = pt_emb / np.maximum(np.linalg.norm(pt_emb), 1e-8)
print(f"   PyTorch time: {(t1-t0)*1000:.0f}ms")
print(f"   Embedding dim: {pt_emb.shape[0]}")
print(f"   Embedding[0:5]: {pt_emb[:5]}")
print(f"   Norm: {np.linalg.norm(pt_emb):.4f}")

# ── 5. ONNX inference ────────────────────────────────────────────────────────
print("\n5. ONNX inference…")
# Use SAME tensor as PyTorch (already [1,3,224,224] float32)
onnx_input = img_tensor.numpy()
t0 = time.time()
onnx_out = sess.run(None, {"pixel_values": onnx_input})
t1 = time.time()
onnx_emb = onnx_out[0][0]  # [768]
onnx_emb_norm = onnx_emb / np.maximum(np.linalg.norm(onnx_emb), 1e-8)
print(f"   ONNX time: {(t1-t0)*1000:.0f}ms")
print(f"   Embedding dim: {onnx_emb.shape[0]}")
print(f"   Embedding[0:5]: {onnx_emb[:5]}")
print(f"   Norm: {np.linalg.norm(onnx_emb):.4f}")

# ── 6. Check alignment between PyTorch and ONNX ──────────────────────────────
print("\n6. Checking PyTorch vs ONNX alignment…")
cosine = np.dot(pt_emb_norm, onnx_emb_norm)
max_abs_diff = np.max(np.abs(pt_emb_norm - onnx_emb_norm))
print(f"   Cosine similarity (should be > 0.99): {cosine:.6f}")
print(f"   Max abs diff (should be < 0.01):      {max_abs_diff:.6f}")
if cosine < 0.99:
    print("   ⚠️  WARNING: Large mismatch! ONNX model may be wrong version.")
else:
    print("   ✅ PyTorch and ONNX outputs match well.")

# ── 7. Load text embeddings and check top-5 ──────────────────────────────────
print("\n7. Loading text embeddings and running similarity search…")
labels = json.load(open(LABELS_PATH))
emb = np.load(EMB_PATH)  # already float16 normalized
print(f"   Shape: {emb.shape}, dtype: {emb.dtype}")
print(f"   Row norm[0]: {np.linalg.norm(emb[0].astype(np.float32)):.4f}  (should be ~1.0)")

# Check the row for "Panthera leo"
lion_idx = next((i for i, l in enumerate(labels) if "panthera leo" in l.lower()), None)
if lion_idx is not None:
    print(f"   Found 'Panthera leo' at index {lion_idx}: '{labels[lion_idx]}'")
    print(f"   Lion emb[0:5]: {emb[lion_idx].astype(np.float32)[:5]}")

# Similarity of ONNX embedding against all text embeddings
print("\n   Running similarity search with ONNX embedding…")
emb_fp32 = emb.astype(np.float32)  # load full matrix into RAM for diagnosis
t0 = time.time()
sims = emb_fp32 @ onnx_emb_norm    # [N] dot products
t1 = time.time()
print(f"   Similarity search time (numpy): {(t1-t0)*1000:.0f}ms")

top5 = np.argsort(sims)[::-1][:5]
print("\n   Top-5 results (ONNX emb vs text embeddings):")
for rank, idx in enumerate(top5):
    print(f"     #{rank+1}: [{idx}] \"{labels[idx]}\" (sim={sims[idx]:.4f})")

print("\n   Sim for 'Panthera leo':", sims[lion_idx] if lion_idx else "not found")

# ── 8. PyTorch similarity search ─────────────────────────────────────────────
print("\n8. Running similarity search with PyTorch embedding…")
t0 = time.time()
sims_pt = emb_fp32 @ pt_emb_norm
t1 = time.time()
print(f"   Similarity search time (numpy): {(t1-t0)*1000:.0f}ms")

top5_pt = np.argsort(sims_pt)[::-1][:5]
print("\n   Top-5 results (PyTorch emb vs text embeddings):")
for rank, idx in enumerate(top5_pt):
    print(f"     #{rank+1}: [{idx}] \"{labels[idx]}\" (sim={sims_pt[idx]:.4f})")

print("\n   Sim for 'Panthera leo':", sims_pt[lion_idx] if lion_idx else "not found")

print("\n" + "=" * 60)
print("Diagnosis complete.")
