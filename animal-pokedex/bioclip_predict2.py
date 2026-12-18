from bioclip import TreeOfLifeClassifier, Rank
from PIL import Image
import numpy as np
import json

clf = TreeOfLifeClassifier()
preds = clf.predict("/tmp/lion_test.jpg", Rank.SPECIES)

with open("/tmp/preds.json", "w") as f:
    json.dump(preds, f, indent=2)

print("Saved preds to /tmp/preds.json")
