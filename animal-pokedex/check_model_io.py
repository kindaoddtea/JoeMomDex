import onnx

m = onnx.load("exported_models/bioclip2_image_encoder_fp32.onnx")
print("INPUTS:")
for i in m.graph.input:
    shape = [d.dim_value for d in i.type.tensor_type.shape.dim]
    print(f"  name={i.name}, shape={shape}")
print("OUTPUTS:")
for o in m.graph.output:
    shape = [d.dim_value for d in o.type.tensor_type.shape.dim]
    print(f"  name={o.name}, shape={shape}")

import numpy as np
emb = np.load("exported_models/bioclip2_animal_embeddings_fp32.npy")
print(f"\nEmbeddings shape: {emb.shape}, dtype: {emb.dtype}")
