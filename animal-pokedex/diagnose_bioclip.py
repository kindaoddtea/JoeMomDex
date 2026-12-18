"""
diagnose_bioclip.py — Diagnose why ONNX outputs are near-constant
"""
import torch
import torch.nn as nn
import numpy as np
import open_clip
import onnxruntime as ort
from pathlib import Path

OUT_DIR = Path("exported_models")

# ── 1. PyTorch sanity check ─────────────────────────────────────────────────────
print("1. Loading PyTorch model...")
model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
model.eval()

d1 = torch.randn(1, 3, 224, 224)
d2 = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    e1_pt = model.encode_image(d1, normalize=False).numpy()
    e2_pt = model.encode_image(d2, normalize=False).numpy()

cos_pt = float(np.dot(e1_pt[0], e2_pt[0]) / (np.linalg.norm(e1_pt[0]) * np.linalg.norm(e2_pt[0])))
print(f"   PyTorch cos_sim: {cos_pt:.4f}  norm1={np.linalg.norm(e1_pt[0]):.3f}")

if cos_pt > 0.95:
    print("   ❌ Even PyTorch model is broken!")
else:
    print("   ✅ PyTorch model is fine")

# ── 2. Export fresh ONNX and immediately validate ───────────────────────────────
print("\n2. Exporting fresh ONNX...")

class Wrapper(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.encode_image(x, normalize=False)

wrapper = Wrapper(model).eval()

ONNX_PATH = OUT_DIR / "bioclip1_image_encoder_fp32.onnx"

d_export = torch.from_numpy(e1_pt * 0 + 1).reshape(1, 3, 224, 224)  # ones image
d_export = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    traced = torch.jit.trace(wrapper, d_export, strict=False)

torch.onnx.export(
    traced,
    d_export,
    str(ONNX_PATH),
    input_names=["pixel_values"],
    output_names=["image_embedding"],
    opset_version=14,
    dynamo=False,
    do_constant_folding=True,
)
print(f"   Exported: {ONNX_PATH.stat().st_size / 1e6:.1f} MB")

# ── 3. Validate the freshly exported ONNX ──────────────────────────────────────
print("\n3. Validating exported ONNX...")
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

d1_np = d1.numpy()
d2_np = d2.numpy()

e1_onnx = sess.run(None, {"pixel_values": d1_np})[0]
e2_onnx = sess.run(None, {"pixel_values": d2_np})[0]

cos_onnx = float(np.dot(e1_onnx[0], e2_onnx[0]) / (np.linalg.norm(e1_onnx[0]) * np.linalg.norm(e2_onnx[0])))

print(f"   ONNX cos_sim: {cos_onnx:.4f}  norm1={np.linalg.norm(e1_onnx[0]):.3f}")

# ── 4. Compare PyTorch vs ONNX ──────────────────────────────────────────────────
print("\n4. Comparing PyTorch vs ONNX output...")
pt_onnx_diff = np.max(np.abs(e1_pt - e1_onnx))
pt_onnx_cos  = float(np.dot(e1_pt[0], e1_onnx[0]) / (np.linalg.norm(e1_pt[0]) * np.linalg.norm(e1_onnx[0])))
print(f"   Max abs diff:   {pt_onnx_diff:.6f}")
print(f"   PT vs ONNX cos: {pt_onnx_cos:.6f}")

if cos_onnx < 0.95 and pt_onnx_cos > 0.99:
    print("\n✅ ONNX is correct and matches PyTorch! SAFE TO UPLOAD.")
elif cos_onnx > 0.95:
    print("\n❌ ONNX outputs are still near-constant. Investigate further.")
else:
    print("\n❌ ONNX doesn't match PyTorch. Check export.")
