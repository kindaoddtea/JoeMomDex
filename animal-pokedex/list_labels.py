from bioclip import TreeOfLifeClassifier
import json

clf = TreeOfLifeClassifier()
labels = clf.get_label_data()
print([k for k in labels.keys()])
