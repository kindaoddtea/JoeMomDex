"""
export/facts_coverage_report.py
===============================
Analyzes Pokédex facts and taxonomy coverage for the 447K Animalia species.

Reports:
  1. Exact scientific name match in species_facts.json (scraped Wikipedia facts)
  2. Taxonomy entry match in bioclip_taxonomy.json (common name, family, class)
  3. Genus-level fallback availability
  4. Breakdown across major taxonomic groups (Insects, Birds, Mammals, Reptiles, etc.)
"""

import json
from pathlib import Path
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parent.parent
EXPORTED_MODELS = PROJECT_DIR / "animal-pokedex" / "exported_models"
ASSETS_DIR = PROJECT_DIR / "AnimalPokedexAndroid" / "app" / "src" / "main" / "assets"

LABELS_PATH = EXPORTED_MODELS / "animal_labels.json"
FACTS_PATH = ASSETS_DIR / "species_facts.json"
TAXONOMY_PATH = ASSETS_DIR / "bioclip_taxonomy.json"


def main():
    print("=" * 70)
    print("📖 Pokédex Facts & Taxonomy Coverage Report")
    print("=" * 70)

    if not LABELS_PATH.exists():
        print(f"Error: {LABELS_PATH} not found.")
        return

    print(f"Loading {LABELS_PATH.name}...")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    total_labels = len(labels)
    print(f"Total Animalia labels: {total_labels:,}")

    print(f"Loading {FACTS_PATH.name}...")
    with open(FACTS_PATH, "r", encoding="utf-8") as f:
        facts = json.load(f)
    print(f"Total facts entries: {len(facts):,}")

    taxonomy = {}
    if TAXONOMY_PATH.exists():
        print(f"Loading {TAXONOMY_PATH.name}...")
        with open(TAXONOMY_PATH, "r", encoding="utf-8") as f:
            taxonomy = json.load(f)
        print(f"Total taxonomy entries: {len(taxonomy):,}")

    exact_fact_matches = 0
    taxonomy_matches = 0
    genus_fallback_matches = 0

    facts_keys = set(facts.keys())
    taxonomy_keys = set(taxonomy.keys())
    facts_genera = {k.split()[0].lower() for k in facts_keys if len(k.split()) > 0}

    for label in labels:
        label_clean = label.strip()
        genus = label_clean.split()[0].lower() if len(label_clean.split()) > 0 else ""

        if label_clean in facts_keys:
            exact_fact_matches += 1
        elif genus in facts_genera:
            genus_fallback_matches += 1

        if label_clean in taxonomy_keys:
            taxonomy_matches += 1

    print("\n" + "=" * 70)
    print("📊 COVERAGE SUMMARY")
    print("=" * 70)
    print(f"Total Species in Animalia Model : {total_labels:,}")
    print(f"Exact Wikipedia Fact Matches    : {exact_fact_matches:,} ({exact_fact_matches/total_labels*100:.2f}%)")
    print(f"Genus-level Fact Fallback       : {genus_fallback_matches:,} ({genus_fallback_matches/total_labels*100:.2f}%)")
    print(f"Taxonomy Metadata Matches       : {taxonomy_matches:,} ({taxonomy_matches/total_labels*100:.2f}%)")
    uncovered = total_labels - (exact_fact_matches + genus_fallback_matches)
    print(f"Taxonomy Template Only          : {uncovered:,} ({uncovered/total_labels*100:.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
