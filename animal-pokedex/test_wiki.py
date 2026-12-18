import requests, re

def test_wiki(name):
    print(f"Testing {name}...")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{name.replace(' ', '_')}"
    r = requests.get(url, headers={'User-Agent': 'Test/1.0'}, timeout=10)
    if r.status_code != 200:
        print(f"FAILED {r.status_code}")
        return
    data = r.json()
    extract = data.get('extract', '')
    print("Extract:", extract[:100], "...")
    
    raw = re.sub(r'\([^)]{0,80}\)', '', extract)
    raw = re.sub(r'\s+', ' ', raw).strip()
    sentences = re.split(r'(?<=[.!?])\s+', raw)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 30]
    print(f"Sentences: {len(sentences)}")
    for s in sentences:
        print(" -", s)
        
test_wiki("Panthera tigris")
test_wiki("Felis catus")
