"""
Stage 1: Smart species classification using a 3-layer router.

  Layer 1 — TreeOfLifeClassifier (pybioclip, BioCLIP 2): full 952K-taxa
             taxonomy. No candidate list needed.
  Layer 2 — Dog breed router: if Layer 1 returns genus Canis,
             hand off to a 120-breed ViT specialist.
  Layer 3 — Cat breed router: if Layer 1 returns genus Felis,
             hand off to a 67-breed ViT specialist.
"""
from __future__ import annotations

import torch
from PIL import Image
from bioclip import TreeOfLifeClassifier, Rank
from transformers import pipeline as hf_pipeline

from src.timer import T


# ── Domestic-taxon routing keys (genus-level matching) ───────────────────────
# Route ANY Canis or Felis detection to breed specialists, because BioCLIP
# returns 'Canis lupus' for domestic dogs — breed sits below species rank.
_DOG_GENERA = {"canis", "lycalopex"}    # Canis lupus, C. lupus familiaris, etc.
_CAT_GENERA = {"felis", "prionailurus"} # Felis catus, F. silvestris, etc.

# ── Friendly common-name overrides for Latin binomials the LLM dislikes ──────
_COMMON_NAMES: dict[str, str] = {
    "canis lupus":            "Gray Wolf",
    "canis lupus familiaris": "Domestic Dog",
    "canis familiaris":       "Domestic Dog",
    "felis catus":            "Domestic Cat",
    "felis silvestris":       "Wildcat",
    "vulpes vulpes":          "Red Fox",
    "ursus arctos":           "Brown Bear",
    "panthera leo":           "African Lion",
    "panthera tigris":        "Bengal Tiger",
    "loxodonta africana":     "African Elephant",
    "elephas maximus":        "Asian Elephant",
    "bos taurus":             "Domestic Cow",
    "equus caballus":         "Horse",
}

# ── HuggingFace breed model IDs ───────────────────────────────────────────────
_DOG_MODEL = "wesleyacheng/dog-breeds-multiclass-image-classification-with-vit"
_CAT_MODEL = "dima806/67_cat_breeds_image_detection"


def _device_str() -> str:
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except AttributeError:
        pass
    return "cpu"


class SmartSpeciesClassifier:
    """Full-taxonomy animal classifier with automatic domestic-breed routing."""

    def __init__(self):
        device = _device_str()
        device_index = 0 if device in ("cuda", "mps") else -1

        with T("Load TreeOfLifeClassifier (BioCLIP 2, 952K taxa)"):
            self._tol = TreeOfLifeClassifier()

        with T("Load dog breed classifier (wesleyacheng, 120 breeds)"):
            self._dog_clf = hf_pipeline(
                "image-classification",
                model=_DOG_MODEL,
                device=device_index,
                top_k=5,
            )

        with T("Load cat breed classifier (dima806, 67 breeds)"):
            self._cat_clf = hf_pipeline(
                "image-classification",
                model=_CAT_MODEL,
                device=device_index,
                top_k=5,
            )

    # ─────────────────────────────────────────────────────────────────────────
    def classify(self, image_path: str, top_k: int = 5) -> dict:
        """
        Returns a dict with:
          top_species      str   — display name of best match
          top_confidence   float — [0, 1] confidence of top result
          confidence_gap   float — gap between top-1 and top-2
          top_k_results    list  — [(name, score), ...] top_k entries
          source           str   — "bioclip" | "dog_breed" | "cat_breed"
        """
        # ── Layer 1: full-taxonomy classification ──────────────────────────
        with T("BioCLIP predict (Layer 1)"):
            raw = self._tol.predict(image_path, Rank.SPECIES, k=top_k)

        top = raw[0]
        top_genus = (top.get("genus") or "").lower().split()[0]
        print(f"    genus={top_genus!r}  species={top.get('species')!r}  "
              f"score={top.get('score', 0):.3f}")

        # ── Layer 2/3: domestic-animal routing (genus-level) ──────────────
        if top_genus in _DOG_GENERA:
            print(f"    → Routing to dog breed classifier")
            return self._breed_classify(image_path, self._dog_clf, source="dog_breed")

        if top_genus in _CAT_GENERA:
            print(f"    → Routing to cat breed classifier")
            return self._breed_classify(image_path, self._cat_clf, source="cat_breed")

        print(f"    → Wild species path (no routing)")
        # ── Wild species — use BioCLIP result directly ─────────────────────
        results = [
            (_resolve_name(r), float(r["score"]))
            for r in raw[:top_k]
        ]
        gap = results[0][1] - results[1][1] if len(results) > 1 else results[0][1]

        return {
            "top_species":    results[0][0],
            "top_confidence": results[0][1],
            "confidence_gap": gap,
            "top_k_results":  results,
            "source":         "bioclip",
        }

    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _breed_classify(image_path: str, clf, source: str) -> dict:
        """Run a HuggingFace image-classification pipeline and normalise output."""
        with T(f"Open & preprocess image ({source})"):
            image = Image.open(image_path).convert("RGB")

        with T(f"ViT inference ({source})"):
            raw = clf(image)

        results = [
            (_prettify_breed(r["label"]), float(r["score"]))
            for r in raw
        ]
        gap = results[0][1] - results[1][1] if len(results) > 1 else results[0][1]

        return {
            "top_species":    results[0][0],
            "top_confidence": results[0][1],
            "confidence_gap": gap,
            "top_k_results":  results,
            "source":         source,
        }


def _resolve_name(r: dict) -> str:
    """Return a friendly display name for a pybioclip result dict."""
    species = (r.get("species") or r.get("genus") or r.get("family") or "").strip()
    return _COMMON_NAMES.get(species.lower(), species)


def _prettify_breed(label: str) -> str:
    """
    HuggingFace label IDs often arrive as 'n02085620-Chihuahua' or
    'german_shepherd'. Normalise to Title Case display name.
    """
    if label.startswith("n") and "-" in label[:10]:
        label = label.split("-", 1)[1]
    return label.replace("_", " ").title()


# ── Backwards-compat alias so pipeline.py doesn't need changes ───────────────
SpeciesClassifier = SmartSpeciesClassifier


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "inputs/test_image.jpg"
    clf = SmartSpeciesClassifier()
    result = clf.classify(path)
    print(f"\nSource  : {result['source']}")
    print(f"Top     : {result['top_species']} ({result['top_confidence']:.2%})")
    print(f"Gap     : {result['confidence_gap']:.2%}")
    print("\nTop 5:")
    for name, score in result["top_k_results"]:
        print(f"  {name}: {score:.2%}")
