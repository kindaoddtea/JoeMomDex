from bioclip import TreeOfLifeClassifier
import json

clf = TreeOfLifeClassifier()
attrs = dir(clf)
with open("/tmp/attrs.txt", "w") as f:
    f.write("\n".join(attrs))
