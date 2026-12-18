from bioclip import TreeOfLifeClassifier
import json

clf = TreeOfLifeClassifier()
labels = clf.get_label_data()
# labels is usually a pandas dataframe or a dict of lists
print(type(labels))
print(type(labels['species']))
print("First 5 species:", labels['species'][:5])
print("First 5 families:", labels['family'][:5])
print("First 5 common names:", labels['common_name'][:5])
