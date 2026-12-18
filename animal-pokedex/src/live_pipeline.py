import threading
import time
import subprocess
from pathlib import Path

import cv2
import numpy as np

from src.classifier import SpeciesClassifier
from src.narrator import PokedexNarrator
from src.speaker import PokedexSpeaker
from src.temporal_voter import TemporalVoter, ConfirmedSpecies


def _play_audio_wsl(wav_path: str):
    """Play audio on WSL by routing through Windows PowerShell."""
    if wav_path.startswith("/mnt/"):
        drive = wav_path[5]  # 'c'
        rest = wav_path[7:].replace("/", "\\")
        win_path = f"{drive.upper()}:\\{rest}"
    else:
        # Standard relative path -> get absolute Windows path
        abs_path = Path(wav_path).absolute()
        win_path = str(abs_path).replace("/mnt/c", "C:").replace("/", "\\")

    subprocess.Popen([
        "powershell.exe", "-c",
        f"(New-Object Media.SoundPlayer '{win_path}').PlaySync()"
    ])


class LivePokedexPipeline:
    def __init__(self):
        print("Loading models...")
        self.classifier = SpeciesClassifier()
        self.narrator   = PokedexNarrator()
        self.speaker    = PokedexSpeaker()
        self.voter      = TemporalVoter(
            buffer_size=3,
            min_confidence=0.15,
            cooldown_seconds=12.0,
        )

        self._beep_path = "assets/beep.wav"

        # State (written by bg thread, read by main thread — coarse locking)
        self._lock = threading.Lock()
        self._classify_lock = threading.Lock()
        self._is_narrating = False
        self._status       = "Scanning..."
        self._display_species = ""
        self._display_text    = ""

        Path("outputs").mkdir(exist_ok=True)
        print("\n✅ Live Pokédex ready.  q = quit  r = reset cooldown\n")

    # ── Public entry point ────────────────────────────────────────────────────
    def run(self, camera_source: int | str = 0):
        """
        camera_source: int   → webcam index (0 = default)
                       str   → video file path, RTSP URL, or device path like /dev/video0
        """
        cap = cv2.VideoCapture(camera_source)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open source: {camera_source!r}\n"
                "  • For webcam in WSL: see usbipd-win instructions\n"
                "  • For file-based test: python live.py --source inputs/video.mp4"
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

        classify_interval = 0.5   # seconds between classifier calls (~2 fps)
        last_classify_at  = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Camera read failed — exiting.")
                    break

                now = time.time()

                # Throttled classification (not on every display frame)
                if now - last_classify_at >= classify_interval:
                    with self._lock:
                        narrating = self._is_narrating
                    if not narrating:
                        last_classify_at = now
                        threading.Thread(
                            target=self._classify_and_vote,
                            args=(frame.copy(),),
                            daemon=True,
                        ).start()

                self._draw_overlay(frame)
                cv2.imshow("Animal Pokédex", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    self.voter.reset()
                    with self._lock:
                        self._status = "Scanning..."
                        self._display_species = ""
                        self._display_text    = ""
                    print("\n[RESET] Cooldown cleared.")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    # ── Classification thread ─────────────────────────────────────────────────
    def _classify_and_vote(self, frame: np.ndarray):
        if not self._classify_lock.acquire(blocking=False):
            return  # Previous classification still running; skip this frame

        try:
            temp_path = "outputs/_live_frame.jpg"
            cv2.imwrite(temp_path, frame)

            t0 = time.perf_counter()
            result = self.classifier.classify(temp_path)
            elapsed = time.perf_counter() - t0

            species    = result["top_species"]
            confidence = result["top_confidence"]
            source     = result.get("source", "bioclip")
            streak     = self.voter.current_streak + 1

            print(
                f"  [{elapsed:.2f}s] {species} ({confidence:.0%})  "
                f"streak {streak}/{self.voter.buffer_size}   ",
                end="\r",
            )

            with self._lock:
                if confidence >= self.voter.min_confidence:
                    self._status = (
                        f"Scanning... {species} ({confidence:.0%})  "
                        f"[{streak}/{self.voter.buffer_size}]"
                    )
                else:
                    self._status = f"Scanning...  (no animal detected, conf={confidence:.0%})"

            confirmed = self.voter.submit(species, confidence, source)
            if confirmed:
                print(f"\n\n🎯 CONFIRMED: {confirmed.species} ({confirmed.confidence:.0%})")
                self._on_confirmed(confirmed)
        except Exception as e:
            print(f"\n[classify error] {e}")
        finally:
            self._classify_lock.release()

    # ── Confirmation callback ─────────────────────────────────────────────────
    def _on_confirmed(self, confirmed: ConfirmedSpecies):
        with self._lock:
            self._display_species = confirmed.species
            self._status = f"✅ {confirmed.species}"

        if Path(self._beep_path).exists():
            _play_audio_wsl(self._beep_path)

        t = threading.Thread(
            target=self._narrate_and_speak,
            args=(confirmed,),
            daemon=True,
        )
        t.start()

    # ── Background narration + TTS thread ─────────────────────────────────────
    def _narrate_and_speak(self, confirmed: ConfirmedSpecies):
        with self._lock:
            self._is_narrating = True
            self._status = f"📝 Generating entry for {confirmed.species}..."

        try:
            narration = self.narrator.generate(confirmed.species, confirmed.confidence)
            with self._lock:
                self._display_text = narration
                self._status = f"🔊 {confirmed.species}"
            print(f"\n  Narration: {narration}")

            safe_name = confirmed.species.replace(" ", "_").replace("/", "_")
            audio_path = f"outputs/live_{safe_name}.wav"
            
            # Generate the WAV file
            self.speaker.speak(narration, output_path=audio_path, robotic=True)

            # Play audio using PowerShell wrapper
            _play_audio_wsl(audio_path)
            
            # Wait a few seconds for audio to finish speaking
            time.sleep(1 + len(narration) / 20.0)

            with self._lock:
                self._status = f"✅ {confirmed.species}  (cooldown {self.voter.cooldown_seconds:.0f}s)"
        except Exception as e:
            print(f"\n  [narration/TTS error] {e}")
            with self._lock:
                self._status = f"❌ Error: {e}"
        finally:
            with self._lock:
                self._is_narrating = False

    # ── OpenCV overlay ─────────────────────────────────────────────────────────
    def _draw_overlay(self, frame: np.ndarray):
        h, w = frame.shape[:2]

        # Semi-transparent black bar at bottom
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 130), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        with self._lock:
            status  = self._status
            species = self._display_species
            text    = self._display_text
            narrating = self._is_narrating
            cd_rem  = self.voter.cooldown_remaining

        # Status line (green)
        cv2.putText(frame, status, (20, h - 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        # Species name (large, white)
        if species:
            cv2.putText(frame, species, (20, h - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

        # Narration (truncated, grey)
        if text:
            snippet = text[:90] + ("…" if len(text) > 90 else "")
            cv2.putText(frame, snippet, (20, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1)

        # Cooldown progress bar (top edge)
        if cd_rem > 0:
            frac   = cd_rem / self.voter.cooldown_seconds
            bar_w  = int(w * frac)
            cv2.rectangle(frame, (0, 0), (bar_w, 5), (0, 200, 255), -1)

        # Scanning pulse dot (top-right)
        if not narrating and not self.voter.is_in_cooldown:
            pulse_r = 10 + int(3 * abs(time.time() % 1.0 - 0.5) * 2)
            cv2.circle(frame, (w - 30, 30), pulse_r, (0, 255, 0), -1)
        elif narrating:
            cv2.circle(frame, (w - 30, 30), 12, (0, 180, 255), -1)  # orange = processing
