"""
diagnose2.py — Test if PyTorch model itself is broken
"""
import torch
import numpy as np
import open_clip

print("Loading BioCLIP v1...")
model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
model.eval()
print(f"Model visual output_dim: {model.visual.output_dim}")

tests = [
    ("random noise 1",  torch.randn(1, 3, 224, 224)),
    ("random noise 2",  torch.randn(1, 3, 224, 224)),
    ("all zeros",       torch.zeros(1, 3, 224, 224)),
    ("all ones",        torch.ones(1, 3, 224, 224)),
]

embeddings = {}
with torch.no_grad():
    for name, img in tests:
        e = model.encode_image(img, normalize=True).numpy()
        embeddings[name] = e[0]
        print(f"  [{name}] norm={np.linalg.norm(e[0]):.4f}  first3={e[0,:3]}")

print("\nPairwise cosine similarities:")
names = list(embeddings.keys())
for i in range(len(names)):
    for j in range(i+1, len(names)):
        a, b = embeddings[names[i]], embeddings[names[j]]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        print(f"  {names[i]} vs {names[j]}: {cos:.4f}")
