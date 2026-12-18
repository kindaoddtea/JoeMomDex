import json
try:
    preds = json.load(open("/tmp/real_preds.json"))
    print("TOP PREDICTIONS:")
    for p in preds:
        print(f"{p.get('species', 'Unknown')} | {p.get('score', 0):.4f}")
except Exception as e:
    print("Error:", e)
