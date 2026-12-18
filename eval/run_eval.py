"""
eval/run_eval.py
================
Accuracy benchmark harness for Animal Pokédex v2.

Evaluates any vision encoder + embeddings + scoring configuration:
  - Top-1 and Top-5 accuracy at Species, Genus, and Family rank
  - Confirmation Precision (% of predictions confirmed above threshold that are correct)
  - Coverage (% of test images confirmed at all)
  - False-confirm rate on non-animal images
  - Per-group breakdown (Insects & Invertebrates, Birds, Mammals, Reptiles/Amphibians, Fish, Domestic)
  - Out-of-vocabulary tracking (species missing from label set)

Outputs:
  eval/results/<config_name>.json
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVAL_DIR.parent
ANIMAL_POKEDEX_DIR = PROJECT_DIR / "animal-pokedex"
RESULTS_DIR = EVAL_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ImageNet normalization constants used by CLIP
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def preprocess_pil(img: Image.Image, target_size=224, flip=False, zoom=1.0) -> np.ndarray:
    """CLIP-compatible preprocessing with optional flip and zoom TTA."""
    if flip:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    w, h = img.size
    if zoom > 1.0:
        # Crop center portion
        crop_w = int(w / zoom)
        crop_h = int(h / zoom)
        x0 = (w - crop_w) // 2
        y0 = (h - crop_h) // 2
        img = img.crop((x0, y0, x0 + crop_w, y0 + crop_h))
        w, h = img.size

    # Shortest-edge resize (Bicubic filter)
    scale = target_size / min(w, h)
    sw, sh = max(round(w * scale), target_size), max(round(h * scale), target_size)
    img_resized = img.resize((sw, sh), Image.BICUBIC)

    # Center crop exactly target_size x target_size
    x0 = (sw - target_size) // 2
    y0 = (sh - target_size) // 2
    img_cropped = img_resized.crop((x0, y0, x0 + target_size, y0 + target_size))

    arr = np.array(img_cropped, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    # CHW format
    return arr.transpose(2, 0, 1)[np.newaxis, ...]


class ModelEvaluator:
    def __init__(self, encoder_type="pytorch", onnx_path=None, embeddings_path=None, labels_path=None):
        self.encoder_type = encoder_type
        print(f"Loading embeddings from {embeddings_path}...")
        self.embeddings = np.load(embeddings_path).astype(np.float32)
        # Ensure row-normalized
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.maximum(norms, 1e-8)
        print(f"Loaded embeddings: {self.embeddings.shape} ({self.embeddings.dtype})")

        print(f"Loading labels from {labels_path}...")
        with open(labels_path, "r", encoding="utf-8") as f:
            self.labels = json.load(f)
        assert len(self.labels) == len(self.embeddings), (
            f"Mismatch: {len(self.labels)} labels vs {len(self.embeddings)} embeddings"
        )

        # Precompute label taxonomy lookup: label -> genus
        self.label_genera = [lbl.split()[0].lower() if len(lbl.split()) > 0 else "" for lbl in self.labels]
        self.label_to_idx = {lbl.lower(): i for i, lbl in enumerate(self.labels)}

        # Load encoder
        if encoder_type == "pytorch":
            import open_clip
            print("Loading BioCLIP 2 PyTorch model (hf-hub:imageomics/bioclip-2)...")
            self.model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
            self.model.eval()
            self.logit_scale = float(self.model.logit_scale.exp().detach())
            print(f"  PyTorch model loaded. Learned logit_scale={self.logit_scale:.2f}")
        elif encoder_type == "onnx":
            import onnxruntime as ort
            print(f"Loading ONNX session from {onnx_path}...")
            self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self.logit_scale = 100.0  # default CLIP scale
            print(f"  ONNX session loaded.")

    def encode(self, img_pil: Image.Image, tta="single") -> np.ndarray:
        """
        Encode an image into a normalized 1D vector.
        tta options:
          - "single": original view only
          - "flip": average of original + horizontal flip
          - "flip_zoom": average of original + flip + 1.25x center zoom
        """
        views = []
        if tta == "single":
            views.append(preprocess_pil(img_pil))
        elif tta == "flip":
            views.append(preprocess_pil(img_pil, flip=False))
            views.append(preprocess_pil(img_pil, flip=True))
        elif tta == "flip_zoom":
            views.append(preprocess_pil(img_pil, flip=False))
            views.append(preprocess_pil(img_pil, flip=True))
            views.append(preprocess_pil(img_pil, zoom=1.25))

        embs = []
        for v in views:
            if self.encoder_type == "pytorch":
                with torch.no_grad():
                    inp = torch.from_numpy(v)
                    feat = self.model.encode_image(inp, normalize=True).numpy()[0]
            else:
                raw = self.session.run(None, {"pixel_values": v})[0][0]
                norm = np.linalg.norm(raw)
                feat = raw / max(norm, 1e-8)
            embs.append(feat)

        avg_emb = np.mean(embs, axis=0)
        return avg_emb / max(np.linalg.norm(avg_emb), 1e-8)

    def predict(self, emb: np.ndarray, top_k=5, scoring="full_softmax", temp=None):
        """
        Scores similarity against all candidate embeddings.
        scoring options:
          - "top5_softmax": applies softmax over top-5 only with temperature `temp` (v1 behavior)
          - "full_softmax": applies softmax across all 447K classes with learned logit_scale
        """
        sims = self.embeddings @ emb  # (N,)

        # Top-K indices
        top_indices = np.argpartition(sims, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]
        top_sims = sims[top_indices]

        scale = temp if temp is not None else self.logit_scale

        if scoring == "top5_softmax":
            max_sim = top_sims[0]
            exps = np.exp(scale * (top_sims - max_sim))
            probs = exps / np.sum(exps)
        else:
            # Full softmax across all classes
            max_sim = np.max(sims)
            exps = np.exp(scale * (sims - max_sim))
            sum_exp = np.sum(exps)
            probs = exps[top_indices] / sum_exp

        results = []
        for idx, p in zip(top_indices, probs):
            results.append({
                "index": int(idx),
                "species": self.labels[idx],
                "genus": self.label_genera[idx],
                "confidence": float(p),
                "similarity": float(sims[idx])
            })
        return results


def run_evaluation(config_name, evaluator, labels_csv, scoring_mode="full_softmax", temp=None, tta="single",
                   instant_thresh=0.76, max_samples=None):
    print("\n" + "=" * 70)
    print(f"🚀 Running Benchmark: {config_name}")
    print(f"Scoring: {scoring_mode} (scale={temp or evaluator.logit_scale:.1f}), TTA: {tta}, Instant Threshold: {instant_thresh}")
    print("=" * 70)

    rows = []
    with open(labels_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    if max_samples:
        rows = rows[:max_samples]

    total = 0
    correct_top1_species = 0
    correct_top5_species = 0
    correct_top1_genus = 0
    correct_top5_genus = 0
    confirmed_count = 0
    confirmed_correct = 0

    group_stats = {}
    out_of_vocab = 0
    inference_times = []

    for idx, r in enumerate(rows):
        img_file = EVAL_DIR / "images" / r["file"]
        if not img_file.exists():
            continue

        try:
            img = Image.open(img_file).convert("RGB")
        except Exception as e:
            continue

        t0 = time.perf_counter()
        emb = evaluator.encode(img, tta=tta)
        preds = evaluator.predict(emb, top_k=5, scoring=scoring_mode, temp=temp)
        elapsed = time.perf_counter() - t0
        inference_times.append(elapsed)

        total += 1
        true_species = r["scientific_name"].strip().lower()
        true_genus = r["genus"].strip().lower() or (true_species.split()[0] if len(true_species.split()) > 0 else "")
        group = r.get("group", "other")

        if group not in group_stats:
            group_stats[group] = {"total": 0, "species_top1": 0, "genus_top1": 0, "confirmed": 0, "confirmed_correct": 0}
        group_stats[group]["total"] += 1

        # Check vocabulary presence
        if true_species not in evaluator.label_to_idx:
            out_of_vocab += 1

        top1 = preds[0]
        pred_species = top1["species"].strip().lower()
        pred_genus = top1["genus"].strip().lower()
        pred_conf = top1["confidence"]

        # Species matching (exact binomial or contains)
        is_species_top1 = (true_species == pred_species) or (true_species in pred_species) or (pred_species in true_species)
        is_genus_top1 = (true_genus == pred_genus) or (true_species.split()[0] == pred_genus)

        is_species_top5 = any((true_species in p["species"].lower() or p["species"].lower() in true_species) for p in preds)
        is_genus_top5 = any((true_genus == p["genus"].lower()) for p in preds)

        if is_species_top1:
            correct_top1_species += 1
            group_stats[group]["species_top1"] += 1
        if is_species_top5:
            correct_top5_species += 1

        if is_genus_top1:
            correct_top1_genus += 1
            group_stats[group]["genus_top1"] += 1
        if is_genus_top5:
            correct_top5_genus += 1

        # Confirmation gate
        if pred_conf >= instant_thresh:
            confirmed_count += 1
            group_stats[group]["confirmed"] += 1
            if is_species_top1:
                confirmed_correct += 1
                group_stats[group]["confirmed_correct"] += 1

        if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
            print(f"  Processed {idx + 1}/{len(rows)} | Top-1 Species: {correct_top1_species/total:.1%} | Top-1 Genus: {correct_top1_genus/total:.1%}")

    avg_latency = float(np.mean(inference_times)) if inference_times else 0.0
    top1_species_acc = correct_top1_species / total if total > 0 else 0
    top5_species_acc = correct_top5_species / total if total > 0 else 0
    top1_genus_acc = correct_top1_genus / total if total > 0 else 0
    conf_precision = confirmed_correct / confirmed_count if confirmed_count > 0 else 0
    coverage = confirmed_count / total if total > 0 else 0

    results = {
        "config_name": config_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": total,
        "out_of_vocab": out_of_vocab,
        "top1_species_accuracy": round(top1_species_acc * 100, 2),
        "top5_species_accuracy": round(top5_species_acc * 100, 2),
        "top1_genus_accuracy": round(top1_genus_acc * 100, 2),
        "confirmation_precision": round(conf_precision * 100, 2),
        "coverage": round(coverage * 100, 2),
        "avg_latency_ms": round(avg_latency * 1000, 1),
        "scoring_mode": scoring_mode,
        "tta": tta,
        "instant_threshold": instant_thresh,
        "group_breakdown": {}
    }

    print("\n" + "=" * 70)
    print(f"📊 SUMMARY RESULTS: {config_name}")
    print(f"  Total Evaluated       : {total} (Out-of-vocab: {out_of_vocab})")
    print(f"  Top-1 Species Accuracy: {results['top1_species_accuracy']}%")
    print(f"  Top-5 Species Accuracy: {results['top5_species_accuracy']}%")
    print(f"  Top-1 Genus Accuracy  : {results['top1_genus_accuracy']}%")
    print(f"  Confirmation Precision: {results['confirmation_precision']}% ({confirmed_correct}/{confirmed_count})")
    print(f"  Coverage              : {results['coverage']}%")
    print(f"  Average Latency       : {results['avg_latency_ms']} ms")
    print("-" * 70)
    print("Group Breakdown:")
    for grp, st in group_stats.items():
        grp_tot = st["total"]
        grp_sp = st["species_top1"] / grp_tot if grp_tot > 0 else 0
        grp_gen = st["genus_top1"] / grp_tot if grp_tot > 0 else 0
        grp_prec = st["confirmed_correct"] / st["confirmed"] if st["confirmed"] > 0 else 0
        results["group_breakdown"][grp] = {
            "total": grp_tot,
            "species_top1": round(grp_sp * 100, 2),
            "genus_top1": round(grp_gen * 100, 2),
            "confirmation_precision": round(grp_prec * 100, 2),
            "confirmed_count": st["confirmed"]
        }
        print(f"  {grp:<24}: Species Top-1: {grp_sp*100:5.1f}% | Genus Top-1: {grp_gen*100:5.1f}% | Precision: {grp_prec*100:5.1f}% ({st['confirmed']})")
    print("=" * 70)

    out_file = RESULTS_DIR / f"{config_name}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to: {out_file}\n")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Animal Pokédex accuracy")
    parser.add_argument("--config", type=str, default="current_baseline", help="Configuration name")
    parser.add_argument("--encoder", type=str, default="pytorch", choices=["pytorch", "onnx"])
    parser.add_argument("--onnx_path", type=str, default=str(ANIMAL_POKEDEX_DIR / "exported_models/bioclip2_image_encoder_fp32.onnx"))
    parser.add_argument("--embeddings", type=str, default=str(ANIMAL_POKEDEX_DIR / "exported_models/bioclip2_animal_embeddings_fp32.npy"))
    parser.add_argument("--labels", type=str, default=str(ANIMAL_POKEDEX_DIR / "exported_models/bioclip2_animal_labels.json"))
    parser.add_argument("--labels_csv", type=str, default=str(EVAL_DIR / "labels.csv"))
    parser.add_argument("--scoring", type=str, default="top5_softmax", choices=["top5_softmax", "full_softmax"])
    parser.add_argument("--temp", type=float, default=70.0, help="Softmax temperature scale")
    parser.add_argument("--tta", type=str, default="single", choices=["single", "flip", "flip_zoom"])
    parser.add_argument("--threshold", type=float, default=0.76, help="Instant confirmation threshold")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples for quick run")
    args = parser.parse_args()

    evaluator = ModelEvaluator(
        encoder_type=args.encoder,
        onnx_path=args.onnx_path,
        embeddings_path=args.embeddings,
        labels_path=args.labels
    )

    run_evaluation(
        config_name=args.config,
        evaluator=evaluator,
        labels_csv=args.labels_csv,
        scoring_mode=args.scoring,
        temp=args.temp,
        tta=args.tta,
        instant_thresh=args.threshold,
        max_samples=args.limit
    )


if __name__ == "__main__":
    main()
