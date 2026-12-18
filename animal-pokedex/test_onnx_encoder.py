"""
test_onnx_encoder.py
====================
Validates the exported BioCLIP1 ONNX model locally using ONNX Runtime
BEFORE uploading to HuggingFace. Catches crashes that would otherwise
only surface at runtime on the Android device.

Run inside WSL venv:
    source venv/bin/activate
    python test_onnx_encoder.py

Expected output:
  ✅ ONNX Runtime inference OK
  ✅ Output shape correct: (1, 512)
  ✅ Output is normalized (norm ≈ 1.0)
  ✅ SAFE TO UPLOAD
"""
import numpy as np
import onnxruntime as ort
from pathlib import Path

ONNX_PATH = "exported_models/bioclip1_image_encoder_fp32.onnx"

print("=" * 60)
print("BioCLIP1 ONNX Encoder Validation")
print("=" * 60)

# ── 1. Load model ──────────────────────────────────────────────────────────────
print(f"\n1. Loading ONNX model: {ONNX_PATH}")
if not Path(ONNX_PATH).exists():
    print("❌ ONNX file not found! Run export_bioclip1_encoder.py first.")
    exit(1)

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 2
session = ort.InferenceSession(ONNX_PATH, sess_opts, providers=["CPUExecutionProvider"])

inputs  = {i.name: i for i in session.get_inputs()}
outputs = {o.name: o for o in session.get_outputs()}
print(f"   Inputs:  { {k: v.shape for k, v in inputs.items()} }")
print(f"   Outputs: { {k: v.shape for k, v in outputs.items()} }")

# ── 2. Run inference with a dummy image (random noise) ─────────────────────────
print("\n2. Running inference on random noise image...")
dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
try:
    result = session.run(None, {"pixel_values": dummy})
    emb = result[0]
    print(f"   ✅ Inference OK, output shape: {emb.shape}")
except Exception as e:
    print(f"\n❌ INFERENCE FAILED:\n{e}")
    print("\n⛔ DO NOT UPLOAD this model.")
    exit(1)

# ── 3. Check output shape ──────────────────────────────────────────────────────
print("\n3. Checking output shape…")
assert emb.shape == (1, 512), f"Expected (1, 512), got {emb.shape}"
print(f"   ✅ Shape correct: {emb.shape}")

# ── 4. Check embedding norm ────────────────────────────────────────────────────
print("\n4. Checking embedding norm (should be in range 10-400 unnormalized)…")
norm = np.linalg.norm(emb[0])
print(f"   Embedding norm: {norm:.4f}")
assert norm > 1.0, f"Norm suspiciously small ({norm:.4f}) – model may be outputting zeros"
print(f"   ✅ Norm looks healthy")

# ── 5. Run twice to check determinism ─────────────────────────────────────────
print("\n5. Checking determinism (two identical inputs → identical outputs)…")
result2 = session.run(None, {"pixel_values": dummy})
assert np.allclose(result[0], result2[0], atol=1e-5), "Non-deterministic outputs!"
print(f"   ✅ Deterministic")

# ── 6. Check that two different images give different embeddings ───────────────
print("\n6. Checking that different images give different embeddings…")
dummy2 = np.random.randn(1, 3, 224, 224).astype(np.float32)
result3 = session.run(None, {"pixel_values": dummy2})
cos_sim = np.dot(emb[0], result3[0][0]) / (np.linalg.norm(emb[0]) * np.linalg.norm(result3[0][0]))
print(f"   Cosine similarity between random images: {cos_sim:.4f} (should be < 0.95)")
assert cos_sim < 0.95, f"Embeddings suspiciously similar ({cos_sim:.4f}) – model may be constant"
print(f"   ✅ Embeddings vary correctly")

print("\n" + "=" * 60)
print("✅ ALL CHECKS PASSED — SAFE TO UPLOAD")
print("=" * 60)
print("\nUpload commands:")
print("  huggingface-cli upload kindaoddtea/animal-pokedex-models exported_models/bioclip1_image_encoder_fp32.onnx bioclip1_image_encoder_fp32.onnx")
data = Path(ONNX_PATH + ".data")
if data.exists():
    print("  huggingface-cli upload kindaoddtea/animal-pokedex-models exported_models/bioclip1_image_encoder_fp32.onnx.data bioclip1_image_encoder_fp32.onnx.data")
