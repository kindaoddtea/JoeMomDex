"""
check_onnx_dim.py
Quick check: what is the actual output dimension of our ONNX model?
And does it match the text embeddings dimension?
"""
import numpy as np
import onnxruntime as ort
import json
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

def preprocess(img):
    w, h = img.size
    scale = 224 / min(w, h)
    sw, sh = max(round(w*scale), 224), max(round(h*scale), 224)
    img = img.resize((sw, sh), Image.BILINEAR)
    x0, y0 = (sw-224)//2, (sh-224)//2
    img = img.crop((x0, y0, x0+224, y0+224))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2,0,1)[np.newaxis]

sess = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")
embs = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")

img  = Image.fromarray(np.full((224,224,3), [210,170,100], dtype=np.uint8))
inp  = preprocess(img)
raw  = sess.run(["image_embedding"], {"pixel_values": inp})[0][0]

print(f"Image encoder output dim: {raw.shape}")
print(f"Text embeddings dim: {embs.shape}")
print(f"Match: {raw.shape[0] == embs.shape[1]}")
