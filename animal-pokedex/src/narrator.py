"""
Stage 2: Pokédex narration using SmolLM2 (GGUF via llama-cpp-python).
Auto-detects 360M (fast) or falls back to 1.7B if 360M not downloaded.
"""
from __future__ import annotations

import re
from pathlib import Path

from llama_cpp import Llama
from src.timer import T

_MODEL_360M = "models/llm/SmolLM2-360M-Instruct-Q4_K_M.gguf"
_MODEL_1_7B = "models/llm/SmolLM2-1.7B-Instruct-Q4_K_M.gguf"


def _find_model() -> str:
    if Path(_MODEL_1_7B).exists():
        print(f"  Using SmolLM2-1.7B (high quality)")
        return _MODEL_1_7B
    if Path(_MODEL_360M).exists():
        print(f"  Using SmolLM2-360M (fast fallback)")
        return _MODEL_360M
    raise FileNotFoundError(
        f"No GGUF model found. Download with:\n"
        f"  huggingface-cli download bartowski/SmolLM2-360M-Instruct-GGUF "
        f"SmolLM2-360M-Instruct-Q4_K_M.gguf --local-dir models/llm --local-dir-use-symlinks False"
    )


# ── 2-sentence few-shot prompt (shorter output = faster LLM + faster TTS) ────
POKEDEX_SYSTEM_PROMPT = """\
You are the Pokédex, a robotic creature encyclopedia. Output EXACTLY 2 sentences.
DO NOT use labels like "Sentence 1:" or "Sentence 2:". 
Just output the text directly. Follow this exact format:

Example input: Red Fox
Example output: Red Fox. The Cunning Creature. Recognized by its flame-orange coat \
and bushy white-tipped tail, this adaptable predator hunts across forests and city \
edges on six continents — and can hear a mouse under 20 cm of snow.

Rules:
- First sentence format: "{Species}. The {1-2 word descriptor} Creature."
- Second sentence: ONE sentence combining appearance, habitat, and one surprising fact. Under 160 chars.
- Output ONLY the two sentences. No preamble, no meta-text.\
"""


class PokedexNarrator:
    def __init__(self, model_path: str | None = None):
        if model_path is None:
            model_path = _find_model()
        with T(f"Load LLM ({Path(model_path).name})"):
            self.llm = Llama(
                model_path=model_path,
                n_ctx=512,      # shorter context = faster prefill
                n_threads=8,
                n_gpu_layers=-1,
                verbose=False,
            )

    def generate(self, species_name: str, confidence: float | None = None) -> str:
        confidence_note = ""
        if confidence is not None and confidence < 0.6:
            confidence_note = " (moderate confidence)"

        user_prompt = f"Species identified: {species_name}{confidence_note}"

        with T("LLM generate (create_chat_completion)"):
            response = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": POKEDEX_SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                max_tokens=80,      # 2 sentences ≈ 40-70 tokens
                temperature=0.7,
                top_p=0.9,
            )

        usage = response.get("usage", {})
        print(f"    prompt={usage.get('prompt_tokens','?')} tokens  "
              f"completion={usage.get('completion_tokens','?')} tokens")

        raw = response["choices"][0]["message"]["content"].strip()

        with T("Clean narration"):
            return self._clean_narration(raw, species_name)

    @staticmethod
    def _clean_narration(text: str, species_name: str) -> str:
        lines = text.splitlines()
        cleaned = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^[\d]+[.)]\s*", "", line)
            line = re.sub(r"^[-•]\s*", "", line)
            line = re.sub(r"^[A-Za-z ]{1,20}:\s+", "", line)
            line = re.sub(r"^Sentence \d+:\s*", "", line, flags=re.IGNORECASE)
            line = re.sub(r"\{([^}]+)\}", r"\1", line)
            line = re.sub(r"\*+([^*]+)\*+", r"\1", line)
            line = line.strip('"\'')
            if line:
                cleaned.append(line)

        result = " ".join(cleaned)

        if len(result) < 20 or species_name.lower() not in result.lower():
            result = (
                f"{species_name}. The Remarkable Creature. "
                f"This species inhabits diverse ecosystems worldwide — "
                f"and has fascinated naturalists for centuries."
            )

        return result


if __name__ == "__main__":
    narrator = PokedexNarrator()
    text = narrator.generate("German Shepherd", confidence=0.88)
    print(f"\nNarration:\n{text}")
