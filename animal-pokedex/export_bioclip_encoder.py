"""
export_bioclip_encoder.py
=========================
Exports the BioCLIP 2 image encoder (ViT-L/14) to ONNX and converts to FP16.

NOTE: We use FP16 (not INT8 dynamic quantization) because ONNX Runtime Android
excludes the ConvInteger operator that dynamic quantization produces.
FP16 is natively accelerated on ARM64 (NEON half-precision) and fully supported.

Run inside WSL venv:
    source venv/bin/activate
    python export_bioclip_encoder.py

Output:
    exported_models/bioclip2_image_encoder_fp32.onnx   (~1.3 GB, temporary)
    exported_models/bioclip2_image_encoder_fp16.onnx   (~660 MB, ship this one)
"""
import os
import torch
import open_clip
from pathlib import Path

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

FP32_PATH = OUT_DIR / "bioclip2_image_encoder_fp32.onnx"
FP16_PATH  = OUT_DIR / "bioclip2_image_encoder_fp16.onnx"

# ── 1. Load BioCLIP 2 ─────────────────────────────────────────────────────────
print("Loading BioCLIP 2 from HuggingFace Hub…")
model, _, preprocess = open_clip.create_model_and_transforms(
    "hf-hub:imageomics/bioclip-2"
)
model.eval().cpu()

visual = model.visual  # ViT-L/14 image encoder trunk

# ── 2. Export FP32 ONNX ──────────────────────────────────────────────────────
dummy = torch.randn(1, 3, 224, 224)

print("Exporting FP32 ONNX…")
torch.onnx.export(
    visual,
    dummy,
    str(FP32_PATH),
    input_names=["pixel_values"],
    output_names=["image_embedding"],
    opset_version=17,
    dynamic_axes={
        "pixel_values":    {0: "batch_size"},
        "image_embedding": {0: "batch_size"},
    },
)
print(f"  ✓ {FP32_PATH} ({FP32_PATH.stat().st_size / 1e9:.2f} GB)")

# ── 3. Convert to FP16 (ONNX Runtime Android compatible) ─────────────────────
print("Converting to FP16…")
import onnx
from onnxconverter_common import float16

model_fp32 = onnx.load(str(FP32_PATH))
model_fp16 = float16.convert_float_to_float16(model_fp32, keep_io_types=True)
onnx.save(model_fp16, str(FP16_PATH))
print(f"  ✓ {FP16_PATH} ({FP16_PATH.stat().st_size / 1e6:.0f} MB) — ship this one!")

# Cleanup large FP32 file
FP32_PATH.unlink(missing_ok=True)

print("\nDone! Now run export_text_embeddings.py")
