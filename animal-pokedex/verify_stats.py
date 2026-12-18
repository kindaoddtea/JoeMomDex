import json

path = "../AnimalPokedexAndroid/app/src/main/assets/species_facts.json"
try:
    with open(path) as f:
        d = json.load(f)
    
    hits = sum(1 for k in d if ' ' in k)
    fallbacks = sum(1 for k in d if ' ' not in k)
    
    print("=" * 40)
    print("FINAL DATABASE STATISTICS")
    print("=" * 40)
    print(f"Direct Species Matches : {hits:,}")
    print(f"Genus Level Fallbacks  : {fallbacks:,}")
    print("-" * 40)
    print(f"Total Coverage         : {len(d):,}")
    
    print("\nSample Pets/Breeds Check:")
    for b in ["Golden Retriever", "Pug", "Felis catus", "Canis lupus familiaris", "Periplaneta americana", "Ophiophagus hannah"]:
        if b in d:
             print(f" - {b}: {d[b].get('d', 'Unknown')} | {d[b].get('f', '')}")
        else:
             print(f" - {b}: MISSING")
except Exception as e:
    print(e)
