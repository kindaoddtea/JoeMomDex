import json

cache = json.load(open("/tmp/wiki_cache.json"))
hits = [k for k,v in cache.items() if v]
misses = [k for k,v in cache.items() if not v]

print("Hits:", len(hits))
print("Misses:", len(misses))
print("\nFirst 10 hits:", hits[:10])
print("\nFirst 10 misses:", misses[:10])

india_list = ["Panthera tigris", "Panthera leo persica", "Panthera pardus", "Elephas maximus"]
for t in india_list:
    print(f"Status of {t}: {cache.get(t, 'Not tried')}")
