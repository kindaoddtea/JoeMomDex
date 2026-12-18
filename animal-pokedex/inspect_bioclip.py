"""Inspect pybioclip internals to find embedding attributes."""
from bioclip import TreeOfLifeClassifier, Rank
import inspect

print("=== pybioclip source file ===")
print(inspect.getfile(TreeOfLifeClassifier))

print("\n=== TreeOfLifeClassifier attributes ===")
clf = TreeOfLifeClassifier()
print(dir(clf))

print("\n=== Inspecting clf internal attributes ===")
for attr in dir(clf):
    if not attr.startswith("__"):
        val = getattr(clf, attr, None)
        t = type(val).__name__
        if hasattr(val, 'shape'):
            print(f"  {attr}: {t} shape={val.shape}")
        elif hasattr(val, '__len__') and not callable(val):
            print(f"  {attr}: {t} len={len(val)}")
        elif not callable(val):
            print(f"  {attr}: {t} = {str(val)[:80]}")
