"""
export/export_bioclip2_encoder.py
=================================
Exports BioCLIP 2 image encoder (ViT-L/14, 768D) to FP32 ONNX with fixed batch sizes.
Static shapes are strictly required by Qualcomm Hexagon NPU (QNN HTP execution provider).

Exports:
  - exported_models/bioclip2_image_encoder_b1_fp32.onnx (batch=1)
  - exported_models/bioclip2_image_encoder_b2_fp32.onnx (batch=2, for original + horizontal flip TTA)
  - exported_models/bioclip2_config.json (learned logit_scale, embed_dim, preprocess params)
"""

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import open_clip

OUT_DIR = Path(__file__).resolve().parent.parent / "animal-pokedex" / "exported_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("📦 BioCLIP 2 Image Encoder Exporter (Static Batches for Snapdragon NPU)")
print("=" * 70)

print("\n1. Loading BioCLIP 2 (ViT-L/14, 768D)...")
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
model.eval().cpu()

embed_dim = model.visual.output_dim
logit_scale = float(model.logit_scale.exp())
print(f"   output_dim  : {embed_dim} (expected 768)")
print(f"   logit_scale : {logit_scale:.2f}")

# Extract preprocessing constants
cfg = {
    "model_name": "imageomics/bioclip-2",
    "embed_dim": embed_dim,
    "logit_scale": logit_scale,
    "target_size": 224,
    "mean": [0.48145466, 0.4578275, 0.40821073],
    "std": [0.26862954, 0.26130258, 0.27577711],
    "interpolation": "bicubic"
}

cfg_path = OUT_DIR / "bioclip2_config.json"
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
print(f"   Saved configuration to {cfg_path}")


class EncoderWrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        # Return unnormalized embeddings; normalization is done in application / TTA
        return self.m.encode_image(pixel_values, normalize=False)


wrapper = EncoderWrapper(model).eval()

# Export for requested batch sizes (b1 for standard inference, b2 for 2-view TTA)
for batch in (1, 2):
    onnx_file = OUT_DIR / f"bioclip2_image_encoder_b{batch}_fp32.onnx"
    print(f"\n2. Exporting batch={batch} to {onnx_file.name} (Dynamo, opset 18, static shape)...")
    dummy_input = torch.randn(batch, 3, 224, 224)

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(onnx_file),
        input_names=["pixel_values"],
        output_names=["image_embedding"],
        opset_version=18,
        dynamo=True,
    )

    size_mb = onnx_file.stat().st_size / 1e6
    data_file = Path(str(onnx_file) + ".data")
    print(f"   ✅ Exported {onnx_file.name} ({size_mb:.1f} MB)")
    if data_file.exists():
        print(f"   ✅ Data file: {data_file.name} ({data_file.stat().st_size / 1e6:.1f} MB)")

print("\n" + "=" * 70)
print("✅ BioCLIP 2 encoder exports completed successfully!")
print("=" * 70)
