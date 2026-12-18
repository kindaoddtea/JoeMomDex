import torch, numpy as np, onnxruntime as ort, json
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

def preprocess_onnx(im):
    w,h = im.size
    scale = 224/min(w,h)
    sw,sh = max(round(w*scale),224), max(round(h*scale),224)
    im2 = im.resize((sw,sh), Image.BILINEAR) # Current android pipeline
    x0,y0 = (sw-224)//2, (sh-224)//2
    im2 = im2.crop((x0,y0,x0+224,y0+224))
    arr = np.array(im2).astype(np.float32)/255.0
    arr = (arr-MEAN)/STD
    return arr.transpose(2,0,1)[np.newaxis]

img = Image.open("/tmp/yt_lion.jpg").convert("RGB")
sess = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")

raw = sess.run(["image_embedding"], {"pixel_values": preprocess_onnx(img)})[0][0]
onnx_emb = raw / max(float(np.linalg.norm(raw)), 1e-8)

embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
labels = json.load(open("exported_models/bioclip2_animal_labels.json"))

sims = embs @ onnx_emb
top5 = np.argsort(sims)[::-1][:5]
print("ONNX PIPELINE (like Android) PREDICTIONS FOR DOG:")
for r, idx in enumerate(top5):
    print(f"  {r+1}. {labels[idx]} | sim={sims[idx]:.4f}")
