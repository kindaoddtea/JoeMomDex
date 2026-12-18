"""
export_bioclip1_encoder.py
=========================
Exports the BioCLIP v1 image encoder (ViT-B/16) to FP32 ONNX.

Why ViT-B/16 and FP32?
1. ViT-L/14 (BioCLIP 2) has 300M parameters, ViT-B/16 has ~86M (3.5x faster).
2. FP16 on Android CPU causes massive slowdowns due to continuous
   FP16->FP32->FP16 conversions. FP32 allows native XNNPACK acceleration.

Why encode_image wrapper (not model.visual)?
  Tracing model.visual directly exposes internal ViT reshape ops that ONNX 
  Runtime cannot handle - it causes a "Reshape {1,768} → {197,1,768}" crash  
  at inference time. Wrapping encode_image() gives ONNX a clean [B,512] output.

Run inside WSL venv:
    source venv/bin/activate
    python export_bioclip1_encoder.py

Output:
    exported_models/bioclip1_image_encoder_fp32.onnx  (+ .onnx.data)
"""
import torch
import torch.nn as nn
import open_clip
from pathlib import Path

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

FP32_PATH = OUT_DIR / "bioclip1_image_encoder_fp32.onnx"

# ── 1. Load BioCLIP v1 (ViT-B/16) ──────────────────────────────────────────────
print("Loading BioCLIP v1 (ViT-B/16) from HuggingFace Hub…")
model, _, preprocess = open_clip.create_model_and_transforms(
    "hf-hub:imageomics/bioclip"
)
model.eval().cpu()

# ── 2. Wrap encode_image to give ONNX a clean, single-output module ────────────
class BioCLIPImageEncoder(nn.Module):
    """Thin wrapper: pixel_values → image embedding [B, 512], NOT normalized."""
    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.clip_model.encode_image(pixel_values, normalize=False)

encoder = BioCLIPImageEncoder(model)
encoder.eval()

# Verify output shape
dummy = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    out = encoder(dummy)
print(f"  Output shape: {out.shape}")  # should be [1, 512]
assert out.shape == (1, 512), f"Expected [1,512], got {out.shape}"

# ── 3. Export FP32 ONNX: jit.trace → TorchScript exporter, static batch=1 ─────
#
# Root cause of prior crashes: nn.MultiheadAttention in open_clip's ViT exports
# internal Reshape nodes with wrong static shapes that break ONNX Runtime.
#
# Fixes applied:
#   1. jit.trace produces a TorchScript graph that ONNX can reason about better
#   2. Static batch size (no dynamic_axes) → aggressive constant folding removes
#      all problematic MHA reshapes from the final graph
#   3. opset_version=14 has better native MHA support
#
# This is safe because we ALWAYS run batch=1 on mobile.
print("Tracing with torch.jit.trace…")
with torch.no_grad():
    traced = torch.jit.trace(encoder, dummy, strict=False)

print("Exporting to ONNX (static batch=1, opset 14)…")
torch.onnx.export(
    traced,
    dummy,
    str(FP32_PATH),
    input_names=["pixel_values"],
    output_names=["image_embedding"],
    opset_version=14,
    dynamo=False,
    do_constant_folding=True,
    # No dynamic_axes: always batch=1 on mobile phone
)
onnx_size = FP32_PATH.stat().st_size / 1e6
data_path = Path(str(FP32_PATH) + ".data")
data_size = (data_path.stat().st_size / 1e6) if data_path.exists() else 0
print(f"  ✓ {FP32_PATH} ({onnx_size:.1f} MB)")
if data_size:
    print(f"  ✓ {data_path} ({data_size:.1f} MB)  ← upload this too!")
print("\nDone! Upload both files to HuggingFace.")
