"""
build_species_facts.py
======================
Fetches Wikipedia summaries for BioCLIP 2 species and builds a compact
species_facts.json for the Pokédex Android app.

Strategy:
  1. Load bioclip2_animal_labels.json  (~58K binomial names)
  2. Prioritise Indian species first (large iNaturalist presence in India)
  3. Query Wikipedia REST API:   /api/rest_v1/page/summary/{title}
     → `description`  = short descriptor  ("Species of big cat")
     → `extract`      = intro paragraph   (pick the best fact sentence)
  4. Build genus-level fallbacks from every successful species entry
  5. Write species_facts.json  (target: 15–30 KB, ~4000+ entries)

Run (inside venv):
    cd ./animal-pokedex
    source venv/bin/activate
    python build_species_facts.py

Output:
    ../AnimalPokedexAndroid/app/src/main/assets/species_facts.json
"""
import json, re, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

# ── Paths ─────────────────────────────────────────────────────────────────────
LABELS_JSON = Path("exported_models/bioclip2_animal_labels.json")
OUT_JSON    = Path("../AnimalPokedexAndroid/app/src/main/assets/species_facts.json")
SESSION_CACHE = Path("/tmp/wiki_cache.json")   # resume across runs

# ── Config ────────────────────────────────────────────────────────────────────
MAX_WORKERS   = 10      # Wikipedia allows ~200 req/s, but we need to stay under radar
FACT_MAX_CHARS = 200    # truncate fact sentence at this length
TARGET_SPECIES = 999999 # Scan everything!

WIKIPEDIA_API = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"
HEADERS = {"User-Agent": "AnimalPokedex/2.0 (learning project; kindaoddtea@users.noreply.github.com)"}

# ── Indian species priority list ─────────────────────────────────────────────
# These will be fetched first so they're guaranteed to be in the DB
INDIA_PRIORITY = [
    # Mammals
    "Panthera tigris", "Panthera leo persica", "Panthera pardus",
    "Elephas maximus", "Rhinoceros unicornis", "Rhinoceros sondaicus",
    "Dicerorhinus sumatrensis",
    "Axis axis", "Axis porcinus", "Cervus unicolor", "Rucervus duvaucelii",
    "Antilope cervicapra", "Gazella bennettii", "Tetracerus quadricornis",
    "Bubalus arnee", "Bos gaurus", "Capricornis sumatraensis",
    "Neofelis nebulosa", "Prionailurus bengalensis", "Prionailurus viverrinus",
    "Caracal caracal", "Catopuma temminckii",
    "Cuon alpinus", "Canis aureus", "Vulpes bengalensis",
    "Ursus thibetanus", "Helarctos malayanus", "Melursus ursinus",
    "Manis crassicaudata", "Manis pentadactyla",
    "Lutra lutra", "Lutrogale perspicillata", "Aonyx cinerea",
    "Viverra zibetha", "Viverricula indica",
    "Herpestes edwardsii", "Herpestes urva",
    "Hystrix indica", "Ratufa indica", "Funambulus palmarum",
    "Macaca mulatta", "Macaca radiata", "Macaca leonina",
    "Semnopithecus entellus", "Trachypithecus johnii",
    "Nomascus leucogenys", "Hoolock hoolock",
    "Sus scrofa", "Sus andamanensis",
    "Dugong dugon", "Balaenoptera musculus", "Balaenoptera physalus",
    "Platanista gangetica", "Orcaella brevirostris",
    # Birds
    "Pavo cristatus", "Terpsichore afra",
    "Sarcogyps calvus", "Gyps bengalensis", "Gyps indicus",
    "Haliaeetus leucogaster", "Haliaeetus leucoryphus",
    "Aquila rapax", "Aquila clanga", "Spilornis cheela",
    "Falco peregrinus", "Falco tinnunculus",
    "Bubo bubo", "Bubo coromandus", "Strix ocellata",
    "Alcedo atthis", "Halcyon smyrnensis", "Ceryle rudis",
    "Dendrocopos darjellensis", "Picus xanthopygaeus",
    "Dicrurus macrocercus", "Dicrurus paradiseus",
    "Acridotheres tristis", "Gracula religiosa",
    "Pycnonotus cafer", "Pycnonotus jocosus",
    "Psittacula eupatria", "Psittacula krameri", "Psittacula alexandri",
    "Hierococcyx varius", "Cuculus canorus",
    "Upupa epops",
    "Anthropoides virgo", "Grus antigone",
    "Ciconia ciconia", "Ciconia nigra", "Anastomus oscitans",
    "Pelecanus onocrotalus", "Pelecanus philippensis",
    "Ardea cinerea", "Ardea alba", "Egretta garzetta",
    "Mycteria leucocephala", "Leptoptilos javanicus", "Leptoptilos dubius",
    "Threskiornis melanocephalus", "Platalea leucorodia",
    "Phoenicopterus roseus",
    "Anser anser", "Anser indicus", "Tadorna ferruginea",
    "Aix galericulata",
    "Porphyrio poliocephalus",
    "Vanellus indicus", "Charadrius dubius",
    "Ardeotis nigriceps", "Houbaropsis bengalensis",
    "Gallus gallus", "Tragopan satyra", "Lophophorus impejanus",
    "Francolinus francolinus",
    "Loriculus vernalis", "Chalcopsitta atra",
    # Reptiles
    "Crocodylus palustris", "Crocodylus porosus", "Gavialis gangeticus",
    "Varanus bengalensis", "Varanus salvator",
    "Naja naja", "Naja kaouthia", "Ophiophagus hannah",
    "Bungarus caeruleus", "Bungarus fasciatus",
    "Daboia russelii", "Echis carinatus",
    "Python molurus", "Python reticulatus",
    "Calotes versicolor",
    "Batagur baska", "Melanochelys trijuga", "Indotestudo elongata",
    "Lepidochelys olivacea", "Chelonia mydas", "Eretmochelys imbricata",
    # Amphibians
    "Raorchestes ponmudi", "Nasikabatrachus sahyadrensis",
    # Fish
    "Notopterus notopterus", "Labeo rohita", "Catla catla",
    "Wallago attu", "Bagarius bagarius",
    # Insects & Household Pests
    "Periplaneta americana", "Blattella germanica", "Cimex lectularius", "Musca domestica", 
    "Aedes aegypti", "Anopheles stephensi", "Culex quinquefasciatus", 
    "Lepisma saccharinum", "Pediculus humanus",
    "Hemidactylus frenatus", "Hemidactylus flaviviridis",
    "Solenopsis invicta", "Monomorium pharaonis", "Camponotus compressus",
    # Pets & Domestic (Some might use sub-species or common names but we fetch them as binomials if they match)
    "Canis lupus familiaris", "Felis catus", 
    "Cavia porcellus", "Mesocricetus auratus",
    "Oryctolagus cuniculus",
    "Equus caballus", "Equus asinus", 
    "Bos taurus indicus", "Bubalus bubalis",
    "Capra hircus", "Ovis aries",
    "Sus domesticus", "Camelus dromedarius",
    "Gallus domesticus", "Columba livia domestica",
    "Anas platyrhynchos domesticus",
    # Common Aquarium Fish
    "Carassius auratus", "Pterophyllum", "Poecilia reticulata", "Betta splendens",
]

# We also force-add some raw string names for common breeds to the fetch queue 
# even if they aren't in the strict scientific labels list, so we get facts for them.
INDIA_BREEDS_AND_PETS_COMMON = [
    "Labrador Retriever", "German Shepherd", "Golden Retriever", "Pug", "Beagle", "Rottweiler", 
    "Indian Spitz", "Pomeranian", "Dobermann", "Dachshund", "Shih Tzu", "Siberian Husky",
    "Bulldog", "Boxer dog", "Great Dane", "Dalmatian dog", "Cocker Spaniel", "St. Bernard dog",
    "Indian Pariah Dog", "Mudhol Hound", "Rajapalayam dog", "Kanni", "Chippiparai", "Kombai dog",
    "Persian cat", "Siamese cat", "Maine Coon", "Bengal cat", "Sphynx cat", "Ragdoll", "British Shorthair",
    "Budgerigar", "Cockatiel", "Rose-ringed parakeet", "Zebra finch", "Lovebird", 
    "Koi", "Neon tetra", "Tiger barb",
]

# ── Wikipedia query ───────────────────────────────────────────────────────────
def _best_fact(extract: str) -> str:
    """
    Pick the most information-dense sentence from the Wikipedia intro.
    Prefers sentences with numbers/measurements, otherwise picks sentence 2.
    """
    # Strip wiki markup leftovers
    raw = re.sub(r'\([^)]{0,80}\)', '', extract)
    raw = re.sub(r'\s+', ' ', raw).strip()
    sentences = re.split(r'(?<=[.!?])\s+', raw)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 30]
    if not sentences:
        return ""
    # Prefer a sentence with a number or measurement
    for s in sentences[1:]:
        if re.search(r'\d', s):
            return s[:FACT_MAX_CHARS]
    return sentences[min(1, len(sentences)-1)][:FACT_MAX_CHARS]


def _clean_descriptor(description: str) -> str:
    """Turn 'species of big cat' → 'Big Cat' """
    d = re.sub(r'^(species|subspecies|genus|family|order)\s+of\s+', '', description, flags=re.I)
    d = re.sub(r'\s+in\s+(the|a)\s+family.*', '', d, flags=re.I)
    words = d.strip().split()[:4]   # max 4 words
    return ' '.join(w.capitalize() for w in words)


def fetch_wiki(name: str):
    """Returns {d, t, f}, None on hard failure (404), or 'RATE_LIMIT' to signal retry."""
    url = WIKIPEDIA_API.format(requests.utils.quote(name.replace(' ', '_')))
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        
        if r.status_code == 429:
            return "RATE_LIMIT"

        # Fallback to search endpoint if exact title match fails
        if r.status_code == 404:
            search_url = f"https://en.wikipedia.org/w/rest.php/v1/search/page?q={requests.utils.quote(name)}&limit=1"
            search_r = requests.get(search_url, headers=HEADERS, timeout=10)
            if search_r.status_code == 429:
                return "RATE_LIMIT"
            if search_r.status_code == 200 and search_r.json().get('pages'):
                best_match_key = search_r.json()['pages'][0]['key']
                url = WIKIPEDIA_API.format(best_match_key)
                r = requests.get(url, headers=HEADERS, timeout=10)
                if r.status_code == 429:
                    return "RATE_LIMIT"
        
        if r.status_code != 200:
            return None
        data = r.json()
        if data.get("type") == "disambiguation":
            return None
        description = data.get("description", "")
        extract     = data.get("extract", "")
        if not extract:
            return None
        fact = _best_fact(extract)
        if not fact:
            return None
        desc = _clean_descriptor(description) if description else "Wild Animal"
        # Rough type from description
        lower_d = description.lower()
        if any(w in lower_d for w in ["bird", "parrot", "raptor", "owl", "penguin", "duck", "eagle", "falcon", "crane", "flamingo"]):
            typ = "Bird"
        elif any(w in lower_d for w in ["fish", "shark", "ray", "eel"]):
            typ = "Fish"
        elif any(w in lower_d for w in ["reptile", "snake", "lizard", "crocodile", "turtle", "tortoise", "gecko"]):
            typ = "Reptile"
        elif any(w in lower_d for w in ["frog", "toad", "salamander", "amphibian"]):
            typ = "Amphibian"
        elif any(w in lower_d for w in ["insect", "beetle", "butterfly", "moth", "ant", "bee"]):
            typ = "Insect"
        elif any(w in lower_d for w in ["spider", "scorpion", "arachnid"]):
            typ = "Arachnid"
        else:
            typ = "Animal"
        return {"d": desc, "t": typ, "f": fact}
    except Exception:
        return None


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("1. Loading species labels…")
    with open(LABELS_JSON) as f:
        all_labels = json.load(f)   # list of "Genus species" strings

    # Deduplicate while preserving order
    seen = set()
    labels = []
    for l in all_labels:
        if l not in seen:
            seen.add(l)
            labels.append(l)
    print(f"   {len(labels):,} unique species")

    # Load existing cache
    cache: dict = {}
    if SESSION_CACHE.exists():
        cache = json.loads(SESSION_CACHE.read_text())
        print(f"   Resuming from cache ({len(cache):,} entries)")

    # Build priority queue: India list first, then rest sorted alphabetically
    india_set   = set(INDIA_PRIORITY)
    priority    = [s for s in INDIA_PRIORITY if s in seen]
    rest        = [s for s in labels if s not in india_set]
    ordered     = priority + rest
    fetch_queue = [s for s in ordered if s not in cache]
    # Inject the common breeds so they have json entries too
    for breed in INDIA_BREEDS_AND_PETS_COMMON:
        if breed not in fetch_queue and breed not in cache:
            # Randomise placement to avoid rate limit spikes on just breeds
            fetch_queue.insert(0, breed)

    print(f"\n2. Fetching Wikipedia (workers={MAX_WORKERS})…")
    print(f"   {len(cache):,} cached, {len(fetch_queue):,} to fetch")
    print(f"   India-priority entries: {len(priority)}")

    batch_size  = 500
    ok_count    = sum(1 for v in cache.values() if v is not None)

    for batch_start in range(0, len(fetch_queue), batch_size):
        if ok_count >= TARGET_SPECIES:
            print(f"\n   Reached target of {TARGET_SPECIES} successful lookups. Stopping.")
            break
        batch = fetch_queue[batch_start : batch_start + batch_size]
        rate_limited = False
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(fetch_wiki, name): name for name in batch}
            for fut in as_completed(futures):
                name = futures[fut]
                result = fut.result()
                if result == "RATE_LIMIT":
                    # Put it back in the queue and wait
                    fetch_queue.insert(0, name)
                    rate_limited = True
                    continue
                if result == "RATE_LIMIT": pass # just double checking
                cache[name] = result
                if result:
                    ok_count += 1
        
        if rate_limited:
            print("   [!] Rate limited (429). Sleeping 5 seconds...")
            time.sleep(5.0)
        else:
            time.sleep(0.5)   # brief courtesy pause between batches

        # Persist cache after each batch
        SESSION_CACHE.write_text(json.dumps(cache))

    # ── Build output dict ─────────────────────────────────────────────────────
    print("\n3. Building output dict…")
    result: dict = {}

    # Species-level entries
    for name, entry in cache.items():
        if entry:
            result[name] = entry

    # Genus-level fallback: inherit from the first successful species in genus
    genus_done = set()
    for name, entry in cache.items():
        if not entry:
            continue
        genus = name.split()[0]
        if genus not in genus_done and genus not in result:
            result[genus] = entry
            genus_done.add(genus)

    print(f"   Species entries : {sum(1 for k in result if ' ' in k):,}")
    print(f"   Genus  fallbacks: {sum(1 for k in result if ' ' not in k):,}")
    print(f"   Total           : {len(result):,}")

    # ── Write output ──────────────────────────────────────────────────────────
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')))
    size_kb = OUT_JSON.stat().st_size / 1024
    print(f"\n✅ Written: {OUT_JSON}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
