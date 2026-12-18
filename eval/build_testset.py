"""
eval/build_testset.py
=====================
Builds a curated, labeled evaluation dataset for the Animal Pokédex v2 benchmark.

Target distribution (~1,000 images):
  - ~35% Insects & Invertebrates (Lepidoptera, Coleoptera, Hymenoptera, Odonata, Araneae, Hemiptera, etc.)
  - ~25% Birds (Aves, prioritized Indian & common species)
  - ~15% Mammals (Mammalia)
  - ~10% Reptiles & Amphibians
  - ~5%  Fish (Actinopterygii)
  - ~10% Domestic pets (Dogs & Cats for breed testing)

Sources:
  - iNaturalist API (research-grade, CC-licensed: CC-BY, CC-BY-NC, CC0)
  - Lat/Long geo coordinates preserved for Phase 5 GeoPrior evaluation
"""

import csv
import json
import os
import sys
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

EVAL_DIR = Path(__file__).resolve().parent
IMAGES_DIR = EVAL_DIR / "images"
LABELS_CSV = EVAL_DIR / "labels.csv"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Target counts per group
TARGET_COUNTS = {
    "insects_invertebrates": 350,
    "birds": 250,
    "mammals": 150,
    "reptiles_amphibians": 100,
    "fish": 50,
    "domestic": 100,
}

# iNaturalist taxon IDs for each group
TAXON_QUERIES = [
    # ── Insects & Invertebrates (~350) ───────────────────────────────────────
    {"group": "insects_invertebrates", "taxon_id": 47157, "subgroup": "butterflies_moths", "count": 60},
    {"group": "insects_invertebrates", "taxon_id": 47208, "subgroup": "beetles",           "count": 50},
    {"group": "insects_invertebrates", "taxon_id": 47201, "subgroup": "bees_wasps_ants",   "count": 50},
    {"group": "insects_invertebrates", "taxon_id": 47792, "subgroup": "dragonflies",        "count": 40},
    {"group": "insects_invertebrates", "taxon_id": 47118, "subgroup": "spiders",            "count": 40},
    {"group": "insects_invertebrates", "taxon_id": 47744, "subgroup": "true_bugs",          "count": 35},
    {"group": "insects_invertebrates", "taxon_id": 47651, "subgroup": "grasshoppers",       "count": 35},
    {"group": "insects_invertebrates", "taxon_id": 47822, "subgroup": "flies",              "count": 20},
    {"group": "insects_invertebrates", "taxon_id": 47115, "subgroup": "molluscs",           "count": 20},

    # ── Birds (~250, mix of Indian + global) ─────────────────────────────────
    {"group": "birds", "taxon_id": 3, "place_id": 6681, "subgroup": "indian_birds", "count": 150},  # India place_id=6681
    {"group": "birds", "taxon_id": 3, "subgroup": "global_birds", "count": 100},

    # ── Mammals (~150) ───────────────────────────────────────────────────────
    {"group": "mammals", "taxon_id": 40151, "place_id": 6681, "subgroup": "indian_mammals", "count": 80},
    {"group": "mammals", "taxon_id": 40151, "subgroup": "global_mammals", "count": 70},

    # ── Reptiles & Amphibians (~100) ─────────────────────────────────────────
    {"group": "reptiles_amphibians", "taxon_id": 26036, "subgroup": "reptiles", "count": 60},
    {"group": "reptiles_amphibians", "taxon_id": 20978, "subgroup": "amphibians", "count": 40},

    # ── Fish (~50) ───────────────────────────────────────────────────────────
    {"group": "fish", "taxon_id": 47178, "subgroup": "ray_finned_fishes", "count": 50},

    # ── Domestic Pets (~100) ─────────────────────────────────────────────────
    {"group": "domestic", "taxon_id": 47144, "subgroup": "dogs", "count": 50},  # Canis lupus familiaris
    {"group": "domestic", "taxon_id": 118552, "subgroup": "cats", "count": 50}, # Felis catus
]

HEADERS = {
    "User-Agent": "AnimalPokedexEval/2.0 (research benchmark; https://github.com/kindaoddtea/JoeMomDex)"
}

CSV_FIELDS = [
    "file", "scientific_name", "common_name", "genus", "family", "order",
    "class", "phylum", "group", "subgroup", "latitude", "longitude",
    "inat_id", "photo_url", "license", "source"
]


def fetch_observations(query_cfg, per_page=100):
    """Fetches observation records from iNaturalist API."""
    url = "https://api.inaturalist.org/v1/observations"
    params = {
        "taxon_id": query_cfg["taxon_id"],
        "quality_grade": "research",
        "photos": "true",
        "licensed": "true",
        "photo_license": "cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa,cc0",
        "per_page": min(per_page, query_cfg["count"] * 2),
        "order": "desc",
        "order_by": "votes",  # high community validation
    }
    if "place_id" in query_cfg:
        params["place_id"] = query_cfg["place_id"]

    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            return resp.json().get("results", [])
        else:
            print(f"  Warning: HTTP {resp.status_code} for query {query_cfg.get('subgroup')}")
            return []
    except Exception as e:
        print(f"  Error fetching query {query_cfg.get('subgroup')}: {e}")
        return []


def download_image(img_url, dest_path):
    """Downloads an image file with retries."""
    try:
        resp = requests.get(img_url, headers=HEADERS, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 1000:
            with open(dest_path, "wb") as f:
                f.write(resp.content)
            return True
    except Exception:
        pass
    return False


def extract_taxonomy_ranks(taxon_obj):
    """Extracts genus, family, order, class, phylum from iNat taxon ancestors."""
    ranks = {"genus": "", "family": "", "order": "", "class": "", "phylum": ""}
    ancestors = taxon_obj.get("ancestors", []) + [taxon_obj]
    for anc in ancestors:
        r = anc.get("rank")
        if r in ranks:
            ranks[r] = anc.get("name", "")
    return ranks


def main(max_total=1000):
    print("=" * 70)
    print("🐾 Animal Pokédex v2 — Test Harness Builder")
    print(f"Targeting: ~{max_total} images across diverse animal taxa (focus on insects)")
    print("=" * 70)

    # Read existing records if partially downloaded
    existing_records = {}
    if LABELS_CSV.exists():
        with open(LABELS_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_records[row["file"]] = row
        print(f"Loaded {len(existing_records)} existing records from labels.csv")

    collected_records = list(existing_records.values())
    seen_inat_ids = {r["inat_id"] for r in collected_records if "inat_id" in r}

    for q in TAXON_QUERIES:
        group = q["group"]
        subgroup = q["subgroup"]
        count_needed = q["count"]

        # Check existing count for this subgroup
        current_count = sum(1 for r in collected_records if r.get("subgroup") == subgroup)
        if current_count >= count_needed:
            print(f"[{group} / {subgroup}] Already have {current_count}/{count_needed} records, skipping.")
            continue

        needed = count_needed - current_count
        print(f"[{group} / {subgroup}] Fetching ~{needed} records from iNaturalist...")
        obs_list = fetch_observations(q, per_page=min(needed * 2, 200))
        time.sleep(1.0)  # Friendly API pacing

        saved_for_q = 0
        for obs in obs_list:
            if saved_for_q >= needed:
                break

            inat_id = str(obs.get("id"))
            if inat_id in seen_inat_ids:
                continue

            taxon = obs.get("taxon")
            if not taxon or taxon.get("rank") != "species":
                continue

            photos = obs.get("photos", [])
            if not photos:
                continue

            photo = photos[0]
            # Use 'medium' resolution (up to 500x500 px) for crisp ViT evaluation
            photo_url = photo.get("url", "")
            if not photo_url:
                continue
            photo_url_med = photo_url.replace("square.", "medium.")

            filename = f"{subgroup}_{inat_id}.jpg"
            dest_path = IMAGES_DIR / filename

            # Download photo
            if not dest_path.exists():
                success = download_image(photo_url_med, dest_path)
                if not success:
                    continue

            tax_ranks = extract_taxonomy_ranks(taxon)
            coords = obs.get("location") or ""
            lat, lon = "", ""
            if coords and "," in coords:
                parts = coords.split(",")
                lat, lon = parts[0].strip(), parts[1].strip()

            record = {
                "file": filename,
                "scientific_name": taxon.get("name", ""),
                "common_name": taxon.get("preferred_common_name", "") or taxon.get("name", ""),
                "genus": tax_ranks["genus"],
                "family": tax_ranks["family"],
                "order": tax_ranks["order"],
                "class": tax_ranks["class"],
                "phylum": tax_ranks["phylum"],
                "group": group,
                "subgroup": subgroup,
                "latitude": lat,
                "longitude": lon,
                "inat_id": inat_id,
                "photo_url": photo_url_med,
                "license": photo.get("license_code", "cc-by"),
                "source": "inaturalist_research_grade"
            }

            collected_records.append(record)
            seen_inat_ids.add(inat_id)
            saved_for_q += 1

        print(f"  -> Added {saved_for_q} images for {subgroup} (total now: {len(collected_records)})")

        # Save to CSV incrementally so evaluation can run immediately
        with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(collected_records)

    print("\n" + "=" * 70)
    print(f"✅ Finished! Total test images: {len(collected_records)}")
    print(f"Saved to: {LABELS_CSV}")
    print("Group breakdown:")
    for grp in TARGET_COUNTS.keys():
        cnt = sum(1 for r in collected_records if r.get("group") == grp)
        print(f"  - {grp}: {cnt}")
    print("=" * 70)


if __name__ == "__main__":
    main()
