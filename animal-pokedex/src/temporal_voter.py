"""
Temporal voting: require the same species label N times in a row
before confirming an identification. Prevents one-off misclassifications
from triggering false announcements.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional
import time


@dataclass
class ConfirmedSpecies:
    species: str
    confidence: float
    source: str       # "bioclip" | "dog_breed" | "cat_breed"
    timestamp: float


class TemporalVoter:
    def __init__(
        self,
        buffer_size: int = 3,
        min_confidence: float = 0.15,
        cooldown_seconds: float = 10.0,
    ):
        self.buffer_size = buffer_size
        self.min_confidence = min_confidence
        self.cooldown_seconds = cooldown_seconds

        self._buffer: deque = deque(maxlen=buffer_size)
        self._last_confirmed: Optional[ConfirmedSpecies] = None
        self._cooldown_until: float = 0.0

    def submit(
        self, species: str, confidence: float, source: str
    ) -> Optional[ConfirmedSpecies]:
        """
        Submit a new classification result.
        Returns ConfirmedSpecies if vote passes and not in cooldown.
        Returns None otherwise.
        """
        now = time.time()

        # Gate 1: confidence too low → no recognisable animal in frame
        if confidence < self.min_confidence:
            self._buffer.clear()
            return None

        # Gate 2: cooldown active for the SAME species (different species can still trigger)
        if (
            self._last_confirmed
            and now < self._cooldown_until
            and self._last_confirmed.species == species
        ):
            return None

        # New species arrived while in cooldown → clear cooldown so it can trigger
        if (
            self._last_confirmed
            and now < self._cooldown_until
            and self._last_confirmed.species != species
        ):
            self._cooldown_until = 0.0
            self._buffer.clear()

        # Add to rolling vote buffer
        self._buffer.append(species)

        # Gate 3: buffer not yet full
        if len(self._buffer) < self.buffer_size:
            return None

        # Gate 4: not unanimous
        if len(set(self._buffer)) != 1:
            return None

        # ── All gates passed → CONFIRMED ─────────────────────────────────────
        confirmed = ConfirmedSpecies(
            species=species,
            confidence=confidence,
            source=source,
            timestamp=now,
        )
        self._last_confirmed = confirmed
        self._cooldown_until = now + self.cooldown_seconds
        self._buffer.clear()
        return confirmed

    def reset(self):
        """Manually clear cooldown and vote buffer (user presses 'r')."""
        self._buffer.clear()
        self._cooldown_until = 0.0

    @property
    def is_in_cooldown(self) -> bool:
        return time.time() < self._cooldown_until

    @property
    def cooldown_remaining(self) -> float:
        return max(0.0, self._cooldown_until - time.time())

    @property
    def current_streak(self) -> int:
        """Consecutive same-label frames at the tail of the buffer."""
        if not self._buffer:
            return 0
        last = self._buffer[-1]
        count = 0
        for item in reversed(self._buffer):
            if item == last:
                count += 1
            else:
                break
        return count
