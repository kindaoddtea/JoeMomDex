from bioclip import TreeOfLifeClassifier
clf = TreeOfLifeClassifier()
attrs = [a for a in dir(clf) if not a.startswith('_')]
print("Attributes:", attrs)
# Try to find where embeddings live
for a in attrs:
    try:
        val = getattr(clf, a)
        import torch, numpy as np
        if isinstance(val, (torch.Tensor, np.ndarray)):
            print(f"  TENSOR: {a} -> shape={val.shape}")
    except Exception:
        pass
