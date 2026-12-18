from bioclip import TreeOfLifeClassifier
import pandas as pd

clf = TreeOfLifeClassifier()
df = clf.get_label_data()

bison = df[df['species'] == 'Bison bison']
print(bison.to_dict('records'))

leo = df[df['species'] == 'Panthera leo']
print(leo.to_dict('records'))
