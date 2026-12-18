"""Check exact attribute path for BioCLIP embeddings."""
from bioclip import TreeOfLifeClassifier
import torch

clf = TreeOfLifeClassifier()

# Check txt_embeddings specifically
print("=== Checking embedding attributes ===")
for attr in ['txt_embeddings', '_txt_embeddings', 'text_embeddings',
             '_subset_txt_embeddings', 'class_emb', 'txt_emb']:
    val = getattr(clf, attr, "NOT_FOUND")
    if val != "NOT_FOUND":
        if hasattr(val, 'shape'):
            print(f"  clf.{attr}: shape={val.shape}, dtype={val.dtype}")
        elif val is None:
            print(f"  clf.{attr}: None")
        else:
            print(f"  clf.{attr}: {type(val)}")

# Check if it's stored in a sub-object
print("\n=== Checking clf.model ===")
if hasattr(clf, 'model'):
    m = clf.model
    for attr in dir(m):
        if 'emb' in attr.lower() or 'name' in attr.lower() or 'label' in attr.lower():
            val = getattr(m, attr, None)
            if val is not None and not callable(val):
                info = f"shape={val.shape}" if hasattr(val, 'shape') else f"len={len(val)}" if hasattr(val, '__len__') else str(val)[:50]
                print(f"  clf.model.{attr}: {type(val).__name__} {info}")

# Check precomputed embeddings
print("\n=== Looking for embed() or get_txt_features() methods ===")
print("Methods:", [m for m in dir(clf) if 'emb' in m.lower() or 'predict' in m.lower()])

print("\n=== Direct check on txt_names sample ===")
print("First 5 names:", clf.txt_names[:5])
print("Last  5 names:", clf.txt_names[-5:])
print("Total:", len(clf.txt_names))
