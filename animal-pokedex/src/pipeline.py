"""
Full end-to-end Pokédex pipeline: image -> species -> narration -> voice.
"""
import json
import time
from pathlib import Path

from src.classifier import SpeciesClassifier
from src.narrator import PokedexNarrator
from src.speaker import PokedexSpeaker
from src.timer import T


class PokedexPipeline:
    def __init__(self):
        print("\n── Model Loading ─────────────────────────────────────────────")
        with T("TOTAL model loading"):
            self.classifier = SpeciesClassifier()
            self.narrator   = PokedexNarrator()
            self.speaker    = PokedexSpeaker()
        print()

    def run(self, image_path: str, output_dir: str = "outputs"):
        Path(output_dir).mkdir(exist_ok=True)
        image_name = Path(image_path).stem

        print("── Inference ─────────────────────────────────────────────────")
        pipeline_start = time.perf_counter()

        # ── Stage 1: classify ──────────────────────────────────────────────
        with T("STAGE 1 — classify"):
            classification = self.classifier.classify(image_path)

        print(f"\n[1/3] Identified : {classification['top_species']} "
              f"({classification['top_confidence']:.1%} confidence, "
              f"gap: {classification['confidence_gap']:.1%})  "
              f"[source: {classification['source']}]")
        print("  Top-5:")
        for name, score in classification["top_k_results"]:
            print(f"    {name}: {score:.2%}")

        # ── Stage 2: narrate ───────────────────────────────────────────────
        print()
        with T("STAGE 2 — narrate"):
            narration_text = self.narrator.generate(
                classification["top_species"], classification["top_confidence"]
            )
        print(f"\n[2/3] Narration:\n  {narration_text}")

        # ── Stage 3: speak ─────────────────────────────────────────────────
        print()
        audio_path = f"{output_dir}/{image_name}_narration.wav"
        with T("STAGE 3 — speak"):
            self.speaker.speak(narration_text, output_path=audio_path)
        print(f"\n[3/3] Audio saved: {audio_path}")

        # ── Summary ────────────────────────────────────────────────────────
        total = time.perf_counter() - pipeline_start
        print(f"\n── Timing Summary ────────────────────────────────────────────")
        print(f"  Total inference: {total:.3f}s")

        result = {
            "image":          image_path,
            "species":        classification["top_species"],
            "confidence":     classification["top_confidence"],
            "confidence_gap": classification["confidence_gap"],
            "source":         classification["source"],
            "top_5_candidates": classification["top_k_results"],
            "narration":      narration_text,
        }

        json_path = f"{output_dir}/{image_name}_result.json"
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"  Result JSON   : {json_path}")
        return result
