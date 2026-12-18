import json
with open('/tmp/wiki_cache.json') as f:
    c = json.load(f)
print("Canis:", repr(c.get('Canis lupus familiaris')))
print("Golden:", repr(c.get('Golden Retriever')))
print("Felis:", repr(c.get('Felis catus')))
