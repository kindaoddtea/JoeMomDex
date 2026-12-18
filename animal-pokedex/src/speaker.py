"""
Stage 3: Pokédex voice using Piper TTS (CPU-optimized, real-time).
Switch from Kokoro (~7s/sentence) to Piper VITS (~0.3s/sentence).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from piper.voice import PiperVoice

from src.timer import T

_DEFAULT_MODEL = "models/tts/piper/en_US-lessac-medium.onnx"


class PokedexSpeaker:
    def __init__(
        self,
        model_path: str = _DEFAULT_MODEL,
        voice: str = "en_US-lessac-medium",  # kept for compat only
    ):
        model_path = str(Path(model_path))
        with T(f"Load Piper TTS ({Path(model_path).name})"):
            self.voice_model = PiperVoice.load(model_path, use_cuda=False)
        self.sample_rate = self.voice_model.config.sample_rate
        self.voice = voice

    def speak(
        self,
        text: str,
        output_path: str = "outputs/narration.wav",
        robotic: bool = True,
    ) -> str:
        """
        Synthesizes text and saves it as a WAV file.
        (Streaming was reverted because WSL lacks a default ALSA device; 
        we must save to WAV and play through Windows PowerShell).
        """
        print(f"    text: {len(text)} chars")

        with T("Piper TTS Synthesis"):
            int16_chunks: list[np.ndarray] = [
                chunk_obj.audio_int16_array
                for chunk_obj in self.voice_model.synthesize(text)
            ]

        # Concatenate int16 arrays and convert to float32 in one pass
        with T("PCM → numpy float32"):
            combined = np.concatenate(int16_chunks) if int16_chunks else np.array([], dtype=np.int16)
            samples = combined.astype(np.float32) / 32768.0

        if robotic:
            with T("Apply robotic bitcrush"):
                samples = self._apply_robotic_effect(samples, self.sample_rate)

        with T("Write WAV to disk"):
            sf.write(output_path, samples, self.sample_rate)

        return output_path

    @staticmethod
    def _apply_robotic_effect(samples: np.ndarray, sample_rate: int) -> np.ndarray:
        bit_depth = 10
        max_val = 2 ** (bit_depth - 1)
        crushed = np.round(samples * max_val) / max_val
        blended = 0.7 * samples + 0.3 * crushed
        return np.clip(blended, -1.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    speaker = PokedexSpeaker()
    path = speaker.speak(
        "German Shepherd. The Loyal Creature. "
        "Recognized by its tan-and-black saddle pattern, this intelligent working dog "
        "excels worldwide as police, military, and guide dog — and can learn a new "
        "command in under five repetitions."
    )
    print(f"Audio saved to: {path}")
