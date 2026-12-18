"""
export/build_species_db.py
==========================
Constructs the unified SQLite species database (species.db) for the 447K Animalia model.

Key design:
  - Table 'species': rowid / id matches the EXACT embedding index in animal_embeddings_fp16.npy (0 .. 447,232).
  - Instant O(1) indexed lookup in Android SQLite without loading 447K objects into JVM heap.
  - Pre-merges Wikipedia facts from species_facts.json with hierarchical fallback to Genus / Family.
  - Bundled into assets or downloaded with model weights.

Output:
  exported_models/species.db
"""

import json
import sqlite3
from pathlib import Path
from bioclip import TreeOfLifeClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
EXPORTED_MODELS = PROJECT_DIR / "animal-pokedex" / "exported_models"
ASSETS_DIR = PROJECT_DIR / "AnimalPokedexAndroid" / "app" / "src" / "main" / "assets"

LABELS_PATH = EXPORTED_MODELS / "animal_labels.json"
FACTS_PATH = ASSETS_DIR / "species_facts.json"
OUT_DB_PATH = EXPORTED_MODELS / "species.db"


def main():
    print("=" * 70)
    print("🗄️  Building SQLite Species Database for 447K Animalia")
    print("=" * 70)

    print(f"1. Loading labels from {LABELS_PATH.name}...")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    print(f"   Total species rows: {len(labels):,}")

    facts = {}
    if FACTS_PATH.exists():
        print(f"2. Loading facts from {FACTS_PATH.name}...")
        with open(FACTS_PATH, "r", encoding="utf-8") as f:
            facts = json.load(f)
        print(f"   Total fact entries: {len(facts):,}")

    print("3. Loading TreeOfLifeClassifier taxonomy trees...")
    clf = TreeOfLifeClassifier()
    txt_names = clf.txt_names

    # Filter Animalia rows to match exactly how animal_embeddings was built
    animal_records = []
    print("   Mapping taxonomy paths to Animalia labels...")
    label_idx = 0
    for i, entry in enumerate(txt_names):
        try:
            inner = entry[0] if (isinstance(entry, list) and isinstance(entry[0], list)) else entry
            tokens = [t for t in inner if isinstance(t, str) and t.strip()]
            if tokens and tokens[0].lower() == "animalia":
                scientific_name = labels[label_idx] if label_idx < len(labels) else ""
                animal_records.append((label_idx, scientific_name, tokens))
                label_idx += 1
        except Exception:
            continue

    assert len(animal_records) == len(labels), (
        f"Mismatch: {len(animal_records)} taxonomy rows vs {len(labels)} labels"
    )

    print(f"4. Writing SQLite database: {OUT_DB_PATH}...")
    if OUT_DB_PATH.exists():
        OUT_DB_PATH.unlink()

    conn = sqlite3.connect(OUT_DB_PATH)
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
    cur.execute("CREATE INDEX idx_species_genus ON species (genus);")

    rows_to_insert = []
    for idx, sc_name, tokens in animal_records:
        phylum = tokens[1] if len(tokens) > 1 else ""
        class_name = tokens[2] if len(tokens) > 2 else ""
        order_name = tokens[3] if len(tokens) > 3 else ""
        family = tokens[4] if len(tokens) > 4 else ""
        genus = tokens[-2] if len(tokens) >= 2 else ""
        common_name = ""

        # Check Wikipedia facts
        fact_entry = facts.get(sc_name)
        if fact_entry:
            descriptor = fact_entry.get("d", "") or f"Wild {genus or 'Animal'}"
            fact = fact_entry.get("f", "")
        else:
            # Hierarchical fallback
            descriptor = f"Wild {genus or 'Species'}"
            group_desc = class_name or phylum or "Animalia"
            family_desc = f"of the {family} family" if family else ""
            fact = f"A member of {group_desc} {family_desc}, documented in the Tree of Life classification."

        rows_to_insert.append((
            idx,
            sc_name,
            common_name,
            genus,
            family,
            order_name,
            class_name,
            phylum,
            descriptor,
            fact
        ))

    cur.executemany("""
        INSERT INTO species (id, scientific_name, common_name, genus, family, order_name, class_name, phylum, descriptor, fact)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, rows_to_insert)

    conn.commit()
    conn.close()

    db_mb = OUT_DB_PATH.stat().st_size / 1e6
    print(f"✅ {OUT_DB_PATH.name} created successfully ({db_mb:.1f} MB, {len(rows_to_insert):,} rows)")
    print("=" * 70)


if __name__ == "__main__":
    main()
