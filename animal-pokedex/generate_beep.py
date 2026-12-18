"""
Generate assets/beep.wav — run once before using live.py.

Usage:
    python generate_beep.py
"""
import numpy as np
import soundfile as sf
from pathlib import Path

Path("assets").mkdir(exist_ok=True)

sr       = 22050
duration = 0.18    # seconds
t        = np.linspace(0, duration, int(sr * duration), endpoint=False)

# Two-tone rising beep (classic scanner/Pokédex feel)
beep  = 0.50 * np.sin(2 * np.pi * 880  * t)   # A5
beep += 0.30 * np.sin(2 * np.pi * 1320 * t)   # E6

# Short fade-in / fade-out to avoid clicks
fade_len = 300
beep[:fade_len]  *= np.linspace(0.0, 1.0, fade_len)
beep[-fade_len:] *= np.linspace(1.0, 0.0, fade_len)

out_path = "assets/beep.wav"
sf.write(out_path, beep.astype(np.float32), sr)
print(f"✓ Created {out_path}  ({duration*1000:.0f} ms, {sr} Hz)")
