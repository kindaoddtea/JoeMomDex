"""
Extract the taxonomy logic from bioclip tree of life
"""
from bioclip import TreeOfLifeClassifier
import json

clf = TreeOfLifeClassifier()
# See what clf has
print("Attributes:", dir(clf))

# We want the taxonomy paths for each class
nodes = clf.txt_emb_nodes
print("Total nodes:", len(nodes))
print("First node:", nodes[0])

# Find Bison bison
for n in nodes:
    if "Bison bison" in n:
        print("Found Bison:", n)

