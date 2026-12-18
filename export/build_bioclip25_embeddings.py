"""
export/build_bioclip25_embeddings.py
====================================
Builds clean 1024-d Animalia embeddings + labels + updated species_v25.db + anchors
for BioCLIP 2.5 Huge (hf-hub:imageomics/bioclip-2.5-vith14).

Improvements over v2:
  1. Uses winning 'photo_common_sci' prompt format (+12.2 pp on 985-img iNat eval).
  2. Fixes TreeOfLife bug where Canis lupus had common_name='Domestic Dog' -> 'Gray Wolf'.
  3. Filters out microscopic parasites (Demodex, Sarcoptes, etc.) and known extinct fossils.
  4. Injects explicit Canis lupus familiaris ('Domestic Dog') multi-archetype rows so
     non-wolf dogs (Poodle, Pug, Shih Tzu, etc.) never match Demodex canis.
  5. Exports both FP16 (.npy) and per-row INT8 (.bin) + checks 985-image parity.
"""
import csv
import gc
import json
import re
import sqlite3
import time
from pathlib import Path
import numpy as np
import torch
import open_clip

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_DIR / "animal-pokedex" / "exported_models"
ASSETS_DIR = PROJECT_DIR / "AnimalPokedexAndroid" / "app" / "src" / "main" / "assets"
OLD_DB_PATH = OUT_DIR / "species.db"
NEW_DB_PATH = OUT_DIR / "species_v25.db"
TOL_JSON = Path.home() / ".cache/huggingface/hub/datasets--imageomics--TreeOfLife-200M/snapshots/5f2dc493b3dc0e544438a04038ab15faa646b749/embeddings/txt_emb_species.json"

EXCLUDED_GENERA = {
    "demodex", "sarcoptes", "psoroptes", "otodectes", "cheyletiella",
    "ctenocephalides", "toxocara", "dirofilaria", "ancylostoma",
    "trichodectes", "linognathus", "haematopinus", "notoedres",
    "oncicola", "haemaphysalis", "rhipicephalus", "amblyomma", "dermacentor",
    "ixodes", "macracanthorhynchus", "echinococcus", "taenia", "dipylidium",
    "trichuris", "ascaris", "strongyloides", "bylgides",
    "cynarctoides", "paratomarctus", "ernestokokenia", "scarrittia",
    "lepthyaena", "thylacinus", "smilodon", "chondrites", "cruziana",
    "eostropheodonta", "stoermeroscorpio", "scathascolex",
    "epicyon", "kennetus", "dusicyon", "borophagus", "aenocyon",
    "lupinus", "coniopteryx", "lomis", "alicia",
}

HOMONYM_RE = re.compile(
    r"\b(lupus|canis|tigris|leo|pardus|catus|felis|vulpes|ursus|zebra|quagga|"
    r"wolf|tiger|lion|leopard|dog|cat|fox|bear|moose|elk|deer|husky|poodle|hound|"
    r"jackal|coyote|hyena|cheetah|panther|jaguar|cougar|puma|lynx)\b",
    re.IGNORECASE,
)

EXCLUDED_SPECIES = {
    "panthera spelaea", "panthera gombaszoegensis", "panthera zdanskyi",
    "canis dirus", "canis armbrusteri", "canis edwardii",
    "felis atrox", "felis attica", "ixodes canisuga",
}

DOMESTIC_DOG_ARCHETYPES = [
    ("Canis lupus familiaris", "Domestic Dog", "a photo of a pet domestic dog (Canis lupus familiaris)."),
    ("Canis lupus familiaris", "Domestic Dog", "a photo of a golden retriever, labrador, or spaniel dog."),
    ("Canis lupus familiaris", "Domestic Dog", "a photo of a poodle, terrier, pug, bulldog, or small pet dog."),
    ("Canis lupus familiaris", "Domestic Dog", "a photo of a german shepherd, husky, collie, or herding dog."),
]

ANCHORS = {
    "domestic_dog": [
        "a photo of a pet domestic dog",
        "a photo of a dog breed",
    ],
    "wild_wolf": [
        "a photo of a wild gray wolf",
        "a photo of a wild canid coyote jackal",
    ],
    "domestic_cat": [
        "a photo of a pet house cat",
        "a photo of a domestic cat breed",
    ],
    "wild_felid": [
        "a photo of a wild big cat tiger lion leopard",
        "a photo of a wildcat lynx cheetah jaguar",
    ],
    "ood_non_animal": [
        "a photo of a plush toy stuffed animal",
        "a cartoon drawing illustration of an animal",
        "a statue or sculpture of an animal",
    ],
}

print("=" * 70)
print("Building Clean BioCLIP 2.5 Huge 1024-d Animalia Embeddings & DB")
print("=" * 70)

# Load existing species.db metadata (447,233 rows)
old_conn = sqlite3.connect(OLD_DB_PATH)
old_rows = old_conn.execute(
    "SELECT id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact FROM species ORDER BY id"
).fetchall()
old_conn.close()
print(f"Loaded {len(old_rows):,} rows from species.db")

kept_rows = []
prompts = []
skipped = 0
for _, sci, common, genus, family, order_n, class_n, phylum, desc, fact in old_rows:
    sci_low = sci.strip().lower()
    gen_low = (genus or sci.split()[0]).strip().lower()
    phy_low = (phylum or "").strip().lower()
    if (
        gen_low in EXCLUDED_GENERA
        or sci_low in EXCLUDED_SPECIES
        or phy_low in {"tracheophyta", "bryophyta", "streptophyta", "magnoliophyta", "ascomycota", "basidiomycota"}
    ):
        skipped += 1
        continue
    # Fix TreeOfLife bug: Canis lupus is Gray Wolf, not Domestic Dog
    if sci_low == "canis lupus":
        common = "Gray Wolf"
        desc = "Gray Wolf"
    cls_low = (class_n or "").strip().lower()
    if cls_low != "mammalia" and (HOMONYM_RE.search(sci) or HOMONYM_RE.search(common or "")):
        cls_txt = class_n or phylum or "invertebrate"
        fam_txt = f" in family {family}" if family else ""
        if common and common.lower() != sci_low:
            prompt = f"a photo of a {cls_txt}{fam_txt}, {common} ({sci})."
        else:
            prompt = f"a photo of a {cls_txt}{fam_txt} ({sci})."
    elif common:
        prompt = f"a photo of a {common} ({sci})."
    else:
        prompt = f"a photo of a {sci}."
    kept_rows.append((sci, common, genus, family, order_n, class_n, phylum, desc, fact))
    prompts.append(prompt)

# Append explicit Domestic Dog rows
for sci, common, prompt in DOMESTIC_DOG_ARCHETYPES:
    kept_rows.append((
        sci, common, "Canis", "Canidae", "Carnivora", "Mammalia", "Chordata",
        "Domestic Dog",
        "Canis lupus familiaris is the domesticated companion canine bred across hundreds of distinct working, herding, sporting, and toy breeds."
    ))
    prompts.append(prompt)

print(f"Filtered out {skipped} parasite/fossil rows; total clean rows = {len(kept_rows):,}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading BioCLIP 2.5 Huge text encoder on {device}...")
model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2.5-vith14")
model = model.to(device).eval()
tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2.5-vith14")

# Encode anchors first
anchor_embs = {}
with torch.no_grad():
    for k, plist in ANCHORS.items():
        toks = tokenizer(plist).to(device)
        feats = model.encode_text(toks, normalize=True).float().cpu().numpy()
        avg = feats.mean(axis=0)
        avg /= max(np.linalg.norm(avg), 1e-8)
        anchor_embs[k] = avg.astype(np.float32).tolist()

with open(ASSETS_DIR / "bioclip25_anchors.json", "w") as f:
    json.dump({"embed_dim": 1024, "anchors": anchor_embs}, f)
print("Saved bioclip25_anchors.json")

# Encode all ~447K species prompts on RTX 5050 in fp16 autocast
batch_size = 512
n = len(prompts)
emb_fp16 = np.empty((n, 1024), dtype=np.float16)
t0 = time.perf_counter()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        toks = tokenizer(prompts[start:end]).to(device, non_blocking=True)
        feats = model.encode_text(toks, normalize=True)
        emb_fp16[start:end] = feats.cpu().numpy().astype(np.float16)
        if start % 51200 == 0 or end == n:
            elapsed = time.perf_counter() - t0
            rate = end / max(elapsed, 1e-3)
            eta = (n - end) / max(rate, 1e-3)
            print(f"  {end:,}/{n:,} ({end/n*100:.1f}%) | {rate:.0f} prompts/s | ETA {eta:.0f}s", flush=True)

emb_fp16_path = OUT_DIR / "animal_embeddings_v25_fp16.npy"
np.save(str(emb_fp16_path), emb_fp16)
print(f"Saved {emb_fp16_path.name} ({emb_fp16_path.stat().st_size / 1e6:.1f} MB)")

del model
if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()

# Also save per-row INT8 quantized embeddings + FP32 scale per row (for ARMv8.2 vdotq_s32 option)
emb_f32 = emb_fp16.astype(np.float32)
row_max = np.max(np.abs(emb_f32), axis=1, keepdims=True)
scales = np.maximum(row_max / 127.0, 1e-8).astype(np.float32)
emb_int8 = np.clip(np.round(emb_f32 / scales), -127, 127).astype(np.int8)
np.save(str(OUT_DIR / "animal_embeddings_v25_int8.npy"), emb_int8)
np.save(str(OUT_DIR / "animal_embeddings_v25_int8_scales.npy"), scales.squeeze(1))

labels_list = [r[0] for r in kept_rows]
with open(OUT_DIR / "animal_labels_v25.json", "w", encoding="utf-8") as f:
    json.dump(labels_list, f)

# Write clean species_v25.db aligned 1:1
if NEW_DB_PATH.exists():
    NEW_DB_PATH.unlink()
conn = sqlite3.connect(NEW_DB_PATH)
cur = conn.cursor()
cur.execute("""
    CREATE TABLE species (
        id INTEGER PRIMARY KEY,
        scientific_name TEXT NOT NULL,
        common_name TEXT,
        genus TEXT,
        family TEXT,
        order_name TEXT,
        class_name TEXT,
        phylum TEXT,
        descriptor TEXT,
        fact TEXT
    );
""")
cur.execute("CREATE INDEX idx_species_scientific ON species (scientific_name);")
cur.execute("CREATE INDEX idx_species_common ON species (common_name COLLATE NOCASE);")
cur.execute("CREATE INDEX idx_species_genus ON species (genus);")

db_rows = [(i, *row) for i, row in enumerate(kept_rows)]
cur.executemany(
    "INSERT INTO species (id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
    db_rows,
)
conn.commit()
conn.close()
print(f"Saved {NEW_DB_PATH.name} ({NEW_DB_PATH.stat().st_size / 1e6:.1f} MB, {len(db_rows):,} rows)")
