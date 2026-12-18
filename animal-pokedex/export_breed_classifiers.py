"""
export_breed_classifiers.py
===========================
Exports the dog and cat breed ViT classifiers from HuggingFace → ONNX → FP16.

NOTE: FP16 is used instead of INT8 dynamic quantization because ONNX Runtime
Android excludes the ConvInteger operator that dynamic INT8 quantization produces.

Run inside WSL venv:
    source venv/bin/activate
    python export_breed_classifiers.py

Outputs:
    exported_models/dog_breed_classifier_fp16.onnx   (~25 MB)
    exported_models/cat_breed_classifier_fp16.onnx   (~25 MB)
    exported_models/dog_breed_labels.json
    exported_models/cat_breed_labels.json
"""
import json
import onnx
import torch
import numpy as np
from pathlib import Path
from onnxconverter_common import float16
from transformers import AutoImageProcessor, AutoModelForImageClassification

OUT_DIR = Path("exported_models")
OUT_DIR.mkdir(exist_ok=True)

CONFIGS = [
    {
        "hf_id":    "wesleyacheng/dog-breeds-multiclass-image-classification-with-vit",
        "name":     "dog_breed",
        "fp32_out": OUT_DIR / "dog_breed_fp32.onnx",
        "fp16_out": OUT_DIR / "dog_breed_classifier_fp16.onnx",
        "lbl_out":  OUT_DIR / "dog_breed_labels.json",
    },
    {
        "hf_id":    "dima806/67_cat_breeds_image_detection",
        "name":     "cat_breed",
        "fp32_out": OUT_DIR / "cat_breed_fp32.onnx",
        "fp16_out": OUT_DIR / "cat_breed_classifier_fp16.onnx",
        "lbl_out":  OUT_DIR / "cat_breed_labels.json",
    },
]

for cfg in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Processing: {cfg['name']} ({cfg['hf_id']})")
    print(f"{'='*60}")

    # ── Load model ───────────────────────────────────────────────────────────
    print("  Loading model…")
    processor = AutoImageProcessor.from_pretrained(cfg["hf_id"])
    model = AutoModelForImageClassification.from_pretrained(cfg["hf_id"])
    model.eval()

    # ── Save labels ──────────────────────────────────────────────────────────
    labels = list(model.config.id2label.values())
    with open(cfg["lbl_out"], "w") as f:
        json.dump(labels, f)
    print(f"  ✓ {cfg['lbl_out']} ({len(labels)} classes)")

    # ── Export FP32 ONNX via TorchScript trace ───────────────────────────────
    # HF ViT returns a ModelOutput (dict subclass) — jit.trace can't handle dicts.
    # Wrap the model so it returns only the logits tensor.
    class LogitsWrapper(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, pixel_values): return self.m(pixel_values).logits

    dummy = torch.randn(1, 3, 224, 224)
    print("  Exporting FP32 ONNX…")
    wrapped = LogitsWrapper(model).eval()

    torch.onnx.export(
        wrapped,
        dummy,
        str(cfg["fp32_out"]),
        export_params=True,
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=14,
    )
    print(f"  ✓ {cfg['fp32_out']} ({cfg['fp32_out'].stat().st_size / 1e6:.0f} MB)")

    # ── Convert to FP16 (ONNX Runtime Android compatible) ────────────────────
    print("  Converting to FP16…")
    model_fp32 = onnx.load(str(cfg["fp32_out"]))
    model_fp16 = float16.convert_float_to_float16(model_fp32, keep_io_types=True)
    onnx.save(model_fp16, str(cfg["fp16_out"]))
    print(f"  ✓ {cfg['fp16_out']} ({cfg['fp16_out'].stat().st_size / 1e6:.0f} MB)")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cfg["fp32_out"].unlink(missing_ok=True)

print("\nAll breed classifiers exported successfully!")


print("\n\n✅ All breed classifiers exported!")
print("Now download LLM + TTS models. Run:")
print("  python download_llm_tts.py")
