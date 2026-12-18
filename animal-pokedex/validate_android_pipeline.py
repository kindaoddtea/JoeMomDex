"""
Validate Android pipeline using a synthetic image.
Creates two test images:
  1. A "bright yellow" image (should NOT match lion)
  2. A uniform mid-grey image (control)
Then runs the Kotlin-mirrored pipeline on both to check if the
cosine similarity produces sensible results.
"""
import numpy as np
from PIL import Image
import onnxruntime as ort
import json

# CLIP normalization constants — match Kotlin exactly
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

def preprocess_kotlin_style(img: Image.Image) -> np.ndarray:
    """Mirrors Kotlin preprocessImage() exactly: resize → center-crop → normalize → CHW."""
    w, h = img.size
    scale = 224 / min(w, h)
    sw = max(round(w * scale), 224)
    sh = max(round(h * scale), 224)
    img_resized = img.resize((sw, sh), Image.BILINEAR)
    x0 = (sw - 224) // 2
    y0 = (sh - 224) // 2
    img_crop = img_resized.crop((x0, y0, x0 + 224, y0 + 224))
    arr = np.array(img_crop).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)
    return arr[np.newaxis, :]

def run_test(sess, text_emb, labels, img, label_str):
    print(f"\n=== Test: {label_str} ===")
    inp = preprocess_kotlin_style(img)
    print(f"Input stats: mean={inp.mean():.4f}, std={inp.std():.4f}")
    
    raw_emb = sess.run(["image_embedding"], {"pixel_values": inp})[0][0]
    norm_val = np.linalg.norm(raw_emb)
    print(f"Raw embedding norm: {norm_val:.4f}")
    
    # L2 normalize (Kotlin does this too)
    emb = raw_emb / max(norm_val, 1e-8)
    
    sims = text_emb @ emb
    top10 = np.argsort(sims)[::-1][:10]
    print("Top 10 predictions:")
    for i, idx in enumerate(top10):
        print(f"  {i+1:2d}. {labels[idx]:<55s} sim={sims[idx]:.4f}")
    
    # Check Panthera leo specifically
    if "Panthera leo" in labels:
        idx = labels.index("Panthera leo")
        rank = int(np.where(np.argsort(sims)[::-1] == idx)[0][0]) + 1
        print(f"\n  Panthera leo rank: #{rank}  sim={sims[idx]:.4f}")
    if "Potamochoerus larvatus" in labels:
        idx = labels.index("Potamochoerus larvatus")
        rank = int(np.where(np.argsort(sims)[::-1] == idx)[0][0]) + 1
        print(f"  Potamochoerus larvatus rank: #{rank}  sim={sims[idx]:.4f}")

print("Loading ONNX model...")
sess = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")

print("Loading text embeddings...")
text_emb = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")

with open("exported_models/bioclip2_animal_labels.json") as f:
    labels = json.load(f)

print(f"Embeddings: {text_emb.shape}, Labels: {len(labels)}")
print(f"Embedding row 0 norm: {np.linalg.norm(text_emb[0]):.4f}")

# Create synthetic test images
# 1. Lion-coloured tawny image (R≈200, G≈165, B≈100)
lion_img = Image.fromarray(np.full((480, 640, 3), [200, 165, 100], dtype=np.uint8))
run_test(sess, text_emb, labels, lion_img, "Tawny/lion-coloured synthetic image")

# 2. Grey control image
grey_img = Image.fromarray(np.full((480, 640, 3), [128, 128, 128], dtype=np.uint8))
run_test(sess, text_emb, labels, grey_img, "Mid-grey control image")

# 3. Black image  
black_img = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
run_test(sess, text_emb, labels, black_img, "All-black image")
