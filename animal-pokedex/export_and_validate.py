"""
export_and_validate.py
======================
Exports BioCLIP v1 to ONNX (jit.trace, static batch=1) and immediately
validates that the ONNX output matches the PyTorch output.

DO NOT UPLOAD until this script prints "SAFE TO UPLOAD".

Run:
    source venv/bin/activate
    python export_and_validate.py
"""
import torch
import torch.nn as nn
import numpy as np
import open_clip
import onnxruntime as ort
from pathlib import Path

OUT_DIR = Path("exported_models")
ONNX_PATH = OUT_DIR / "bioclip1_image_encoder_fp32.onnx"

# ── 1. Load model ──────────────────────────────────────────────────────────────
print("1. Loading BioCLIP v1 (ViT-B/16)...")
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
model.eval()
print(f"   output_dim={model.visual.output_dim}")  # should be 512

# ── 2. Verify PyTorch is working first ─────────────────────────────────────────
print("\n2. Verifying PyTorch model...")
# Use diverse structured inputs rather than random noise
# (ViT encoders produce high cosine similarity for random Gaussian inputs)
d1 = torch.zeros(1, 3, 224, 224)                   # all black
d2 = torch.ones(1, 3, 224, 224)                    # all white (pre-normalized)
d3 = torch.zeros(1, 3, 224, 224); d3[0, 0] = 1.0  # red channel only

with torch.no_grad():
    e1_pt = model.encode_image(d1, normalize=True).numpy()
    e2_pt = model.encode_image(d2, normalize=True).numpy()
    e3_pt = model.encode_image(d3, normalize=True).numpy()

cos_pt_12 = float(np.dot(e1_pt[0], e2_pt[0]))
cos_pt_13 = float(np.dot(e1_pt[0], e3_pt[0]))
print(f"   PyTorch cos(black, white) = {cos_pt_12:.4f}")
print(f"   PyTorch cos(black, red)   = {cos_pt_13:.4f}")
assert cos_pt_12 < 0.999, f"Model outputs identical embeddings for black and white! ({cos_pt_12})"
print("   ✅ PyTorch model is correct")

# ── 3. Export ──────────────────────────────────────────────────────────────────
print("\n3. Exporting ONNX (Dynamo exporter, static batch=1, opset 18)...")

class Wrapper(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.encode_image(x, normalize=False)

wrapper = Wrapper(model).eval()

print("   Exporting to ONNX…")
torch.onnx.export(
    wrapper, d1, str(ONNX_PATH),
    input_names=["pixel_values"],
    output_names=["image_embedding"],
    opset_version=18,
    dynamo=True,
)
onnx_mb = ONNX_PATH.stat().st_size / 1e6
data_path = Path(str(ONNX_PATH) + ".data")
print(f"   ✅ {ONNX_PATH} ({onnx_mb:.1f} MB)")
if data_path.exists():
    print(f"   ✅ {data_path} ({data_path.stat().st_size/1e6:.1f} MB)")

# ── 4. Validate ONNX output matches PyTorch ────────────────────────────────────
print("\n4. Validating ONNX model...")
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

e1_onnx = sess.run(None, {"pixel_values": d1.numpy()})[0]
e2_onnx = sess.run(None, {"pixel_values": d2.numpy()})[0]

# Normalize for comparison (wrapper exports unnormalized)
e1_n = e1_onnx[0] / np.linalg.norm(e1_onnx[0])
e2_n = e2_onnx[0] / np.linalg.norm(e2_onnx[0])

cos_onnx  = float(np.dot(e1_n, e2_n))
pt_vs_onnx = float(np.dot(e1_pt[0], e1_n))  # e1_pt is already normalized

print(f"   ONNX cos_sim(black, white)  = {cos_onnx:.4f}  (expect < 0.999)")
print(f"   PyTorch vs ONNX agreement   = {pt_vs_onnx:.4f}  (expect > 0.99)")

if cos_onnx < 0.999 and pt_vs_onnx > 0.99:
    print("\n✅ ALL CHECKS PASSED — SAFE TO UPLOAD")
    print("\nUpload commands:")
    print(f"  huggingface-cli upload kindaoddtea/animal-pokedex-models {ONNX_PATH} bioclip1_image_encoder_fp32.onnx")
    if data_path.exists():
        print(f"  huggingface-cli upload kindaoddtea/animal-pokedex-models {data_path} bioclip1_image_encoder_fp32.onnx.data")
else:
    print("\n❌ VALIDATION FAILED — do NOT upload!")
    if cos_onnx >= 0.9:
        print(f"   ONNX outputs near-constant across images (cos={cos_onnx:.4f})")
    if pt_vs_onnx <= 0.99:
        print(f"   ONNX doesn't match PyTorch (agreement={pt_vs_onnx:.4f})")
