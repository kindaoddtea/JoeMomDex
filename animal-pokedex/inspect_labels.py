import json

with open("exported_models/bioclip2_animal_labels.json") as f:
    labels = json.load(f)

print(f"Total labels: {len(labels)}")
print("First 30 labels:")
for l in labels[:30]:
    print(repr(l))

# Check label types
types = set(type(l).__name__ for l in labels[:200])
print("\nTypes in first 200:", types)

# Check if they're lists or strings  
if isinstance(labels[0], list):
    print("\nLabels are lists, first item:", labels[0])
elif isinstance(labels[0], str):
    print("\nLabels are strings")
    # Count words
    single = sum(1 for l in labels[:1000] if len(l.split()) == 1)
    two = sum(1 for l in labels[:1000] if len(l.split()) == 2)
    more = sum(1 for l in labels[:1000] if len(l.split()) > 2)
    print(f"First 1000: 1-word={single}, 2-word={two}, >2-word={more}")
