"""
export_bioclip2_encoder.py
==========================
Exports BioCLIP 2 image encoder (ViT-L/14, 768D) to FP32 ONNX.

Uses the PROVEN working formula:
  - Dynamo exporter (torch.export) — handles SDPA natively
  - Static batch=1 (no dynamic_axes) — avoids all reshape baking
  - opset 18

Run inside WSL venv:
    source venv/bin/activate
    python export_bioclip2_encoder.py

Then validate:
    python validate_bioclip2.py

Output:
    exported_models/bioclip2_image_encoder_fp32.onnx  (+ .onnx.data)
"""
import torch
import torch.nn as nn
import numpy as np
import open_clip
import onnxruntime as ort
from pathlib import Path

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)
ONNX_PATH = OUT_DIR / "bioclip2_image_encoder_fp32.onnx"

# ── 1. Load BioCLIP 2 (ViT-L/14, 768D) ────────────────────────────────────────
print("1. Loading BioCLIP 2 (ViT-L/14)...")
model, _, preprocess = open_clip.create_model_and_transforms(
    "hf-hub:imageomics/bioclip-2"
)
model.eval().cpu()
print(f"   output_dim={model.visual.output_dim}")  # should be 768

# ── 2. Wrap encode_image ────────────────────────────────────────────────────────
class Wrapper(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.encode_image(x, normalize=False)

wrapper = Wrapper(model).eval()

# ── 3. Verify PyTorch model ─────────────────────────────────────────────────────
print("\n2. Verifying PyTorch model...")
d1 = torch.zeros(1, 3, 224, 224)   # all black
d2 = torch.ones(1, 3, 224, 224)    # all white
with torch.no_grad():
    e1 = model.encode_image(d1, normalize=True).numpy()
    e2 = model.encode_image(d2, normalize=True).numpy()
cos = float(np.dot(e1[0], e2[0]))
print(f"   cos(black, white) = {cos:.4f}  (expect < 0.999)")
assert cos < 0.999, f"Model broken: cos={cos}"
print("   ✅ PyTorch model correct, 768D output")

# ── 4. Export with Dynamo + static batch=1 ─────────────────────────────────────
print("\n3. Exporting ONNX (Dynamo, static batch=1, opset 18)...")
torch.onnx.export(
    wrapper, d1, str(ONNX_PATH),
    input_names=["pixel_values"],
    output_names=["image_embedding"],
    opset_version=18,
    dynamo=True,   # handles SDPA natively; NO dynamic_axes (static batch=1)
)
onnx_mb = ONNX_PATH.stat().st_size / 1e6
data_path = Path(str(ONNX_PATH) + ".data")
print(f"   ✅ {ONNX_PATH} ({onnx_mb:.1f} MB)")
if data_path.exists():
    print(f"   ✅ {data_path} ({data_path.stat().st_size/1e6:.1f} MB)  ← upload this too!")

# ── 5. Validate ONNX matches PyTorch ───────────────────────────────────────────
print("\n4. Validating ONNX...")
sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
e1_onnx = sess.run(None, {"pixel_values": d1.numpy()})[0][0]
e2_onnx = sess.run(None, {"pixel_values": d2.numpy()})[0][0]
e1_n = e1_onnx / np.linalg.norm(e1_onnx)
e2_n = e2_onnx / np.linalg.norm(e2_onnx)
cos_onnx = float(np.dot(e1_n, e2_n))
pt_vs_onnx = float(np.dot(e1[0], e1_n))
print(f"   ONNX cos(black, white) = {cos_onnx:.4f}  (expect < 0.999)")
print(f"   PT vs ONNX agreement   = {pt_vs_onnx:.4f}  (expect > 0.99)")

if cos_onnx < 0.999 and pt_vs_onnx > 0.99:
    print("\n✅ ALL CHECKS PASSED — SAFE TO UPLOAD")
    print("\nUpload:")
    print(f"  huggingface-cli upload kindaoddtea/animal-pokedex-models {ONNX_PATH} bioclip2_image_encoder_fp32.onnx")
    if data_path.exists():
        print(f"  huggingface-cli upload kindaoddtea/animal-pokedex-models {data_path} bioclip2_image_encoder_fp32.onnx.data")
else:
    print("\n❌ VALIDATION FAILED — DO NOT UPLOAD")
