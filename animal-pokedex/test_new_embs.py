import json, numpy as np, onnxruntime as ort
from PIL import Image

MEAN=np.array([0.48145466,0.4578275,0.40821073], dtype=np.float32)
STD=np.array([0.26862954,0.26130258,0.27577711],dtype=np.float32)

def test_img(path):
    im=Image.open(path).convert('RGB')
    w,h=im.size
    scale=224/min(w,h)
    sw,sh=max(round(w*scale),224),max(round(h*scale),224)
    im=im.resize((sw,sh),Image.BILINEAR)
    x0,y0=(sw-224)//2,(sh-224)//2
    arr=np.array(im.crop((x0,y0,x0+224,y0+224))).astype(np.float32)/255.0
    arr=(arr-MEAN)/STD
    
    raw=ort.InferenceSession('exported_models/bioclip2_image_encoder_fp32.onnx').run(['image_embedding'],{'pixel_values':arr.transpose(2,0,1)[np.newaxis]})[0][0]
    emb=raw/max((raw**2).sum()**0.5,1e-8)
    
    embs=np.load('exported_models/bioclip2_animal_embeddings_fp32.npy')
    labs=json.load(open('exported_models/bioclip2_animal_labels.json'))
    
    sims=embs@emb
    return [(labs[i], float(sims[i])) for i in np.argsort(sims)[::-1][:5]]

print("DOG:")
print(test_img("/tmp/dog.jpg"))
print("YOUTUBE LION:")
print(test_img("/tmp/yt_lion.jpg"))
