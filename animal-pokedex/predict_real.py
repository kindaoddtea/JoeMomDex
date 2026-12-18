from bioclip import TreeOfLifeClassifier, Rank
import json

clf = TreeOfLifeClassifier()
preds = clf.predict("/tmp/yt_lion.jpg", Rank.SPECIES)

with open("/tmp/real_preds.json", "w") as f:
    json.dump(preds, f, indent=2)
