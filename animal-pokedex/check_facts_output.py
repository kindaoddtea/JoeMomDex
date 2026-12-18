import json
with open("../AnimalPokedexAndroid/app/src/main/assets/species_facts.json") as f:
    d = json.load(f)
print("CATS:", d.get('Felis catus'))
print("DOGS:", d.get('Canis lupus familiaris'))
print("TIGER:", d.get('Panthera tigris'))
print("GECKO:", d.get('Hemidactylus frenatus'))
print("\nRandom 3:")
import random
for k in random.sample(list(d.keys()), 3):
    print(k, "=>", d[k])
