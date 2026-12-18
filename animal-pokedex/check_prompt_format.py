"""
check_prompt_format.py
See exact prompt format BioCLIP uses internally vs what we exported.
Also quick-check using the bioclip API directly on a tawny image.
"""
from bioclip import TreeOfLifeClassifier
import json

clf = TreeOfLifeClassifier()

# Show what txt_names looks like for well-known species
print("=== Inspecting txt_names structure ===")
print(f"Total entries: {len(clf.txt_names)}")
print(f"\ntxt_names[0] type: {type(clf.txt_names[0])}")
print(f"txt_names[0]: {clf.txt_names[0]}")
print(f"\ntxt_names[1]: {clf.txt_names[1]}")

# Search for Panthera leo in txt_names
for i, entry in enumerate(clf.txt_names[:]):
    try:
        inner = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
        tokens = [t for t in inner if isinstance(t, str) and t.strip()]
        if "leo" in [t.lower() for t in tokens] and "panthera" in [t.lower() for t in tokens]:
            print(f"\nFound Panthera leo at index {i}:")
            print(f"  raw entry: {entry}")
            print(f"  tokens: {tokens}")
            full = " ".join(tokens)
            print(f"  full prompt: '{full}'")
            break
    except Exception as e:
        pass

# Also check the actual text_emb from the bioclip library
print("\n=== txt_emb shape ===")
if hasattr(clf, 'txt_emb'):
    import torch
    print(f"clf.txt_emb: {clf.txt_emb.shape}")
    
# Check what we exported vs what bioclip uses
print("\n=== Our exported prompts ===")
our_labels = json.load(open("exported_models/bioclip2_animal_labels.json"))
print(f"Label 4389x area: {our_labels[43890:43895]}")
