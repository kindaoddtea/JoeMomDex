"""
final_check.py — writes full results to /tmp/final.txt
"""
import torch, numpy as np, open_clip, onnxruntime as ort, json
from PIL import Image

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
out  = open("/tmp/final.txt", "w")

model, preprocess_fn, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
model.eval()

img_arr = np.zeros((480,640,3), dtype=np.uint8)
img_arr[:240,:] = [210,170,100]
img_arr[240:,:] = [60,140,50]
img = Image.fromarray(img_arr)

with torch.no_grad():
    pt_emb = model.encode_image(preprocess_fn(img).unsqueeze(0), normalize=True).squeeze().numpy()

def preprocess_onnx(im):
    w,h = im.size
    scale = 224/min(w,h)
    sw,sh = max(round(w*scale),224), max(round(h*scale),224)
    im2 = im.resize((sw,sh), Image.BILINEAR)
    x0,y0 = (sw-224)//2, (sh-224)//2
    im2 = im2.crop((x0,y0,x0+224,y0+224))
    arr = np.array(im2).astype(np.float32)/255.0
    arr = (arr-MEAN)/STD
    return arr.transpose(2,0,1)[np.newaxis]

sess = ort.InferenceSession("exported_models/bioclip2_image_encoder_fp32.onnx")
raw  = sess.run(["image_embedding"], {"pixel_values": preprocess_onnx(img)})[0][0]
onnx_emb = raw / max(float(np.linalg.norm(raw)), 1e-8)

cosine = float(pt_emb @ onnx_emb)
embs   = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
labels = json.load(open("exported_models/bioclip2_animal_labels.json"))

out.write(f"Cosine(PyTorch, ONNX) = {cosine:.4f}\n\n")

for tag, emb in [("PyTorch", pt_emb), ("ONNX", onnx_emb)]:
    sims = embs @ emb
    top5 = np.argsort(sims)[::-1][:5]
    out.write(f"Top-5 ({tag}):\n")
    for r, idx in enumerate(top5):
        out.write(f"  {r+1}. {labels[idx]} sim={sims[idx]:.4f}\n")

out.close()
print("Done")
