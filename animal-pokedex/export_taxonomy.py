import json
import pandas as pd
from bioclip import TreeOfLifeClassifier

print("Loading BioCLIP dataframe...")
clf = TreeOfLifeClassifier()
df = clf.get_label_data()

print("Loading animal labels...")
with open("exported_models/bioclip2_animal_labels.json") as f:
    animal_labels = json.load(f)
    
animal_set = set(animal_labels)
out_dict = {}

print("Filtering dataframe...")
# Instead of iterating, filter first
mask = df['species'].isin(animal_set)
animal_df = df[mask].copy()

for _, row in animal_df.iterrows():
    species = row.get('species')
    cname = row.get('common_name', '')
    if pd.isna(cname): cname = ''
    fam = row.get('family', '')
    if pd.isna(fam): fam = ''
    cls = row.get('class', '')
    if pd.isna(cls): cls = ''
    
    out_dict[species] = [str(cname).title(), str(fam).title(), str(cls).title()]

print(f"Exporting {len(out_dict)} rows...")
with open("exported_models/bioclip_taxonomy.json", "w") as f:
    json.dump(out_dict, f, separators=(',', ':'))

print("Done!")
