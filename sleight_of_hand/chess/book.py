"""Compact asymmetric opening book to avoid symmetrical Berlin/Giuoco draw loops."""

from __future__ import annotations

import random

# Maps move-prefix tuple (UCI) -> sharp, sound candidate moves.
# Designed to steer out of sterile queen-trade lines (e.g. Berlin 4.O-O Nxe4)
# while staying theoretically sound against strong engines.
SHARP_BOOK: dict[tuple[str, ...], tuple[str, ...]] = {
    # White move 1: mix 1.e4, 1.d4 and 1.c4
    (): ("e2e4", "d2d4", "c2c4"),
    # Black vs 1.e4: Sicilian (c5) or French (e6) instead of symmetrical 1...e5
    ("e2e4",): ("c7c5", "e7e6"),
    # Black vs 1.d4: King's Indian / Grunfeld setup (Nf6)
    ("d2d4",): ("g8f6",),
    # Black vs 1.c4: Reversed Sicilian (e5) or Nf6
    ("c2c4",): ("e7e5", "g8f6"),
    # White vs 1...e5: Ruy Lopez / Vienna / Italian with d3 (avoiding Berlin wall)
    ("e2e4", "e7e5"): ("g1f3", "b1c3"),
    ("e2e4", "e7e5", "g1f3", "b8c6"): ("f1b5", "d2d4"),
    # Anti-Berlin: play 4.d3 instead of 4.O-O Nxe4 queenless endgame
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"): ("d2d3",),
    # Open Sicilian as White
    ("e2e4", "c7c5"): ("g1f3",),
    ("e2e4", "c7c5", "g1f3", "d7d6"): ("d2d4",),
    ("e2e4", "c7c5", "g1f3", "b8c6"): ("d2d4",),
    ("e2e4", "c7c5", "g1f3", "e7e6"): ("d2d4",),
    # Black in Open Sicilian: Najdorf / Classical / Paulsen
    ("e2e4", "c7c5", "g1f3"): ("d7d6", "b8c6", "e7e6"),
    ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4"): ("c5d4",),
    ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4"): ("g8f6",),
    ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3"): ("a7a6",),
    # Black vs 1.d4 Nf6 2.c4: King's Indian (g6) for asymmetrical middlegames
    ("d2d4", "g8f6", "c2c4"): ("g7g6", "e7e6"),
    ("d2d4", "g8f6", "c2c4", "g7g6", "b1c3"): ("f8g7", "d7d5"),
    # White after 1.d4 Nf6: c4
    ("d2d4", "g8f6"): ("c2c4",),
    ("d2d4", "d7d5"): ("c2c4",),
}

# Solid draw-friendly book used ONLY when playing Black in Armageddon (draw = win).
SOLID_ARMAGEDDON_BLACK_BOOK: dict[tuple[str, ...], tuple[str, ...]] = {
    ("e2e4",): ("e7e5",),
    ("e2e4", "e7e5", "g1f3"): ("b8c6",),
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"): ("g8f6",),
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1"): ("f6e4",),
    ("d2d4",): ("d7d5", "g8f6"),
}


def book_move(
    moves: list[str],
    legal_moves: list[str],
    *,
    armageddon_draw_wins: bool = False,
    rng: random.Random | None = None,
) -> str | None:
    """Return a legal opening book move for the current move prefix, or None."""
    key = tuple(moves)
    table = SOLID_ARMAGEDDON_BLACK_BOOK if armageddon_draw_wins else SHARP_BOOK
    candidates = table.get(key)
    if not candidates:
        return None
    legal_set = set(legal_moves)
    valid = [m for m in candidates if m in legal_set]
    if not valid:
        return None
    chooser = rng if rng is not None else random
    return chooser.choice(valid)
