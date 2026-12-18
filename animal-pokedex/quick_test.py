"""
quick_test.py — Quick ONNX model validation
"""
import numpy as np
import onnxruntime as ort

print("ORT version:", ort.__version__)
sess = ort.InferenceSession(
    "exported_models/bioclip1_image_encoder_fp32.onnx",
    providers=["CPUExecutionProvider"]
)
d1 = np.random.randn(1, 3, 224, 224).astype(np.float32)
d2 = np.random.randn(1, 3, 224, 224).astype(np.float32)
e1 = sess.run(None, {"pixel_values": d1})[0]
e2 = sess.run(None, {"pixel_values": d2})[0]
print("e1 norm:", np.linalg.norm(e1))
print("e2 norm:", np.linalg.norm(e2))
cos_sim = float(np.dot(e1[0], e2[0]) / (np.linalg.norm(e1[0]) * np.linalg.norm(e2[0])))
print("cos_sim:", cos_sim)
print("e1[:5]:", e1[0, :5])

if cos_sim > 0.95:
    print("\n❌ BAD MODEL: embeddings nearly identical regardless of input")
    print("   Root cause: likely a broken graph (e.g. constant-folded to zeros/garbage)")
else:
    print("\n✅ GOOD MODEL: embeddings differ correctly")
