"""Counter-based piece stream (common random numbers across policies).

Design (replaces the old shared ``random.Random(seed)`` stream):

* The piece offered at ``(turn, attempt)`` depends ONLY on ``(seed, turn, attempt)``,
  where ``attempt`` = number of rerolls already spent on this turn.
* Therefore two policies playing the same seed face the identical piece on every
  turn where neither of them rerolls, no matter how their boards differ. A reroll
  only changes that single turn's draw; the next turn is back in sync.
* The island rule (no adjacent empty pair -> forced single) reuses the same draw:
  ``num1`` is identical whether the piece ends up single or double.
* There is no mutable RNG state to copy, so cloning an engine cannot leak future
  pieces. Knowing the seed still reveals the future, so agent-facing code must
  never see the seed (see ``engine/env.py``).

Per-draw distribution is unchanged from the reverse-engineered rules:
P(double | adjacent pair exists) = 2/3, num1 ~ U{1..6}, num2 ~ U({1..6} \\ {num1}),
direction ~ U{0,1}.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Optional

from .models import Piece


def salted_seed(seed: int, salt: Optional[str]) -> int:
    """Map a public seed id (e.g. 1001) to the real stream seed using a referee-only salt.

    Public seed ids are small integers, so a coding agent could brute-force them from
    the first few pieces it sees. With a secret salt the real seed is a 64-bit value
    nobody but the referee knows. ``salt=None`` keeps the public id (dev / baselines).
    """
    if not salt:
        return int(seed)
    digest = hashlib.sha256(f"unite-salt:{salt}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _fresh_seed() -> int:
    return int.from_bytes(os.urandom(8), "big")


class PieceStream:
    """Stateless, counter-based piece generator."""

    __slots__ = ("_seed",)

    def __init__(self, seed: Optional[int]) -> None:
        self._seed = _fresh_seed() if seed is None else int(seed)

    def raw(self, turn: int, attempt: int) -> tuple[int, int, int, int]:
        """The underlying uniform draw (r, num1, num2, direction) for this (turn, attempt)."""
        # str seeding uses SHA-512 internally -> deterministic across processes/platforms.
        rng = random.Random(f"unite:{self._seed}:{turn}:{attempt}")
        r = rng.randrange(3)
        num1 = rng.randrange(1, 7)
        num2 = [v for v in range(1, 7) if v != num1][rng.randrange(5)]
        direction = rng.randrange(2)
        return r, num1, num2, direction

    def draw(self, turn: int, attempt: int, has_adjacent_empty_pair: bool) -> tuple[Piece, bool]:
        """Return (piece, forced_single) for this (turn, attempt)."""
        r, num1, num2, direction = self.raw(turn, attempt)
        if not has_adjacent_empty_pair:
            return Piece(kind="single", num1=num1, num2=None, direction=0), True
        if r == 0:
            return Piece(kind="single", num1=num1, num2=None, direction=0), False
        return Piece(kind="double", num1=num1, num2=num2, direction=direction), False


class SealedStream:
    """Stream attached to preview clones: any attempt to draw a future piece fails loudly."""

    __slots__ = ()

    def draw(self, turn: int, attempt: int, has_adjacent_empty_pair: bool) -> tuple[Piece, bool]:
        raise RuntimeError("Sealed preview engine cannot generate future pieces (RNG leak guard).")
