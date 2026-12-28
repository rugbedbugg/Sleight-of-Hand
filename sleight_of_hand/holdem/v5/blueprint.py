"""Offline-trained 3-street MCCFR+ RNR blueprint bank lookup."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

from sleight_of_hand.holdem.equity import DECK

from .fast_eval import _board_masks, _eval_with_board_masks
from .features import PostflopFeatures

_FT_EDGES = (0.22, 0.34, 0.44, 0.53, 0.61, 0.69, 0.77, 0.84, 0.91, 1.01)
_RV_EDGES = (0.15, 0.28, 0.40, 0.50, 0.58, 0.66, 0.74, 0.81, 0.87, 0.92, 0.96, 1.01)
_STREETS = {"flop": 0, "turn": 1, "river": 2}
_AGGRESSIVE = frozenset({"raise", "bet", "all_in"})

_DIR = Path(__file__).resolve().parent
_RNR_BANK_PATH = _DIR / "rnr_bank.json.gz"
_BLUEPRINT_PATH = _DIR / "blueprint.json.gz"

_RNR_BANK_CACHE: dict[str, tuple[tuple[float, ...], ...]] | None = None
_BLUEPRINT_CACHE: dict[str, tuple[float, ...]] | None = None


def load_rnr_bank() -> dict[str, tuple[tuple[float, ...], ...]]:
    """Load the 6-archetype RNR counter-blueprint bank once into memory."""
    global _RNR_BANK_CACHE
    if _RNR_BANK_CACHE is not None:
        return _RNR_BANK_CACHE
    if not _RNR_BANK_PATH.exists():
        _RNR_BANK_CACHE = {}
        return _RNR_BANK_CACHE
    with gzip.open(_RNR_BANK_PATH, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    bank: dict[str, tuple[tuple[float, ...], ...]] = {}
    for k, mats in raw.items():
        rows: list[tuple[float, ...]] = []
        valid = True
        for vals in mats:
            tot = sum(vals)
            if tot > 0:
                rows.append(tuple(v / tot for v in vals))
            else:
                valid = False
                break
        if valid and rows:
            bank[k] = tuple(rows)
    _RNR_BANK_CACHE = bank
    return bank


def load_blueprint() -> dict[str, tuple[float, ...]]:
    """Load the single-Nash MCCFR+ blueprint fallback once into memory."""
    global _BLUEPRINT_CACHE
    if _BLUEPRINT_CACHE is not None:
        return _BLUEPRINT_CACHE
    if not _BLUEPRINT_PATH.exists():
        _BLUEPRINT_CACHE = {}
        return _BLUEPRINT_CACHE
    with gzip.open(_BLUEPRINT_PATH, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    table: dict[str, tuple[float, ...]] = {}
    for k, vals in raw.items():
        tot = sum(vals)
        if tot > 0:
            table[k] = tuple(v / tot for v in vals)
    _BLUEPRINT_CACHE = table
    return table


def _exact_uniform_river_equity(hole: tuple[int, int], board: tuple[int, ...]) -> float:
    bm = _board_masks(board)
    hr = _eval_with_board_masks(hole[0], hole[1], bm)
    dead = {hole[0], hole[1], *board}
    rem = [c for c in DECK if c not in dead]
    n = len(rem)
    wins = 0
    total = 0
    for i in range(n):
        c0 = rem[i]
        for j in range(i + 1, n):
            vr = _eval_with_board_masks(c0, rem[j], bm)
            if hr > vr:
                wins += 2
            elif hr == vr:
                wins += 1
            total += 2
    return wins / total if total > 0 else 0.5


def _fast_uniform_ft_equity(
    hole: tuple[int, int],
    board: tuple[int, ...],
    rng: random.Random,
    samples: int = 64,
) -> float:
    h0, h1 = hole
    dead = {h0, h1, *board}
    rem = [c for c in DECK if c not in dead]
    nrem = len(rem)
    missing = 5 - len(board)
    bm_base = _board_masks(board)
    wins = 0
    for _ in range(samples):
        picked = rng.sample(range(nrem), missing + 2)
        r1, r2, r3, r4, s0, s1, s2, s3 = bm_base
        for k in range(missing):
            rc = rem[picked[k]]
            b = 1 << (rc >> 2)
            r4 |= r3 & b
            r3 |= r2 & b
            r2 |= r1 & b
            r1 |= b
            st = rc & 3
            if st == 0:
                s0 |= b
            elif st == 1:
                s1 |= b
            elif st == 2:
                s2 |= b
            else:
                s3 |= b
        bm = (r1, r2, r3, r4, s0, s1, s2, s3)
        hr = _eval_with_board_masks(h0, h1, bm)
        vr = _eval_with_board_masks(rem[picked[missing]], rem[picked[missing + 1]], bm)
        if hr > vr:
            wins += 2
        elif hr == vr:
            wins += 1
    return wins / (samples * 2)


def compute_hand_bucket(
    hole: tuple[int, int],
    board: tuple[int, ...],
    feat: PostflopFeatures,
    rng: random.Random,
) -> int:
    """Compute the exact 0..11 card bucket matching the offline MCCFR+ trainer."""
    if len(board) == 5:
        eq = _exact_uniform_river_equity(hole, board)
        for b, edge in enumerate(_RV_EDGES):
            if eq < edge:
                return b
        return 11
    eq = _fast_uniform_ft_equity(hole, board, rng, samples=64)
    if feat.draw_outs >= 12 and eq < 0.72:
        return 11
    if feat.draw_outs >= 8 and eq < 0.56:
        return 10
    for b, edge in enumerate(_FT_EDGES):
        if eq < edge:
            return b
    return 9


def encode_postflop_state(
    state,
    eff_stack_now: int,
) -> tuple[int, int, str, int]:
    """Map live ChipZen action_history to (spr_id, street_idx, hist_str, n_aggr)."""
    phase_now = state.phase
    street_now = _STREETS[phase_now]
    pot = 0
    street_contrib = {0: 0, 1: 0}
    level = 0
    cur_phase = "preflop"
    flop_pot = 0
    postflop_invested = {0: 0, 1: 0}

    tokens: list[str] = []
    n_aggr = 0

    for entry in state.action_history:
        phase = entry.get("phase", "preflop")
        if phase != cur_phase:
            if cur_phase == "preflop" and phase == "flop":
                flop_pot = max(1, pot)
            elif cur_phase in _STREETS and phase in _STREETS:
                tokens.append("/")
            cur_phase = phase
            street_contrib = {0: 0, 1: 0}
            level = 0
            n_aggr = 0

        seat = int(entry["seat"])
        act = entry["action"]
        amt = int(entry.get("amount", 0))

        if act.startswith("post_"):
            if act != "post_ante":
                street_contrib[seat] = street_contrib.get(seat, 0) + amt
                level = max(level, street_contrib[seat])
            pot += amt
            continue

        owed = max(0, level - street_contrib.get(seat, 0))
        pot_before = max(1, pot)
        if act == "call":
            added = owed
            street_contrib[seat] = level
            pot += added
        elif act in _AGGRESSIVE:
            target = max(amt, street_contrib.get(seat, 0))
            added = max(0, target - street_contrib.get(seat, 0))
            street_contrib[seat] = target
            pot += added
        else:
            added = 0

        if cur_phase in _STREETS:
            postflop_invested[seat] = postflop_invested.get(seat, 0) + added
            if act == "check":
                tokens.append("k")
            elif act == "call":
                tokens.append("c")
            elif act == "fold":
                tokens.append("f")
            elif act in _AGGRESSIVE:
                ratio = added / pot_before
                if n_aggr == 0:
                    if ratio <= 0.50:
                        tokens.append("s")
                    elif ratio <= 0.98 or cur_phase == "flop":
                        tokens.append("m")
                    else:
                        tokens.append("o")
                elif n_aggr == 1:
                    tokens.append("r")
                else:
                    tokens.append("a")
                n_aggr += 1
            if act in _AGGRESSIVE and street_contrib[seat] > level:
                level = street_contrib[seat]
        else:
            if act in _AGGRESSIVE and street_contrib[seat] > level:
                level = street_contrib[seat]

    if cur_phase != phase_now:
        if cur_phase == "preflop":
            flop_pot = max(1, pot)
        elif cur_phase in _STREETS:
            tokens.append("/")
        n_aggr = 0

    if flop_pot <= 0:
        flop_pot = max(1, pot)
    eff_at_flop = eff_stack_now + max(postflop_invested.values())
    spr_flop = eff_at_flop / max(1, flop_pot)
    spr_id = 0 if spr_flop <= 3.0 else 1 if spr_flop <= 8.0 else 2
    return spr_id, street_now, "".join(tokens), n_aggr


def blueprint_prior(
    state,
    hole: tuple[int, int],
    board: tuple[int, ...],
    feat: PostflopFeatures,
    eff_stack: int,
    rng: random.Random,
    archetype_weights: tuple[float, ...] | None = None,
) -> dict[str, float] | None:
    """Return posterior-mixed RNR counter-blueprint probabilities keyed by action token.

    Tokens when checking is free: ``k`` (check), ``s`` (small), ``m`` (med), ``o`` (overbet).
    Tokens facing a bet/raise: ``f`` (fold), ``c`` (call), ``r`` (raise), ``a`` (all-in).
    """
    spr_id, street_idx, hist_str, n_aggr = encode_postflop_state(state, eff_stack)
    bucket = compute_hand_bucket(hole, board, feat, rng)
    key = f"{spr_id}|{street_idx}:{bucket}:{hist_str}"

    probs: tuple[float, ...] | None = None
    bp = load_blueprint()
    gto_probs = bp.get(key) if bp else None

    # Stay 100% on the 36M-iter Nash blueprint unless a single exploitable archetype
    # clearly beats GTO in posterior odds (Bayes factor >= 1.25 and w_k >= 0.44).
    if archetype_weights and len(archetype_weights) >= 6:
        best_k = 1 + max(range(5), key=lambda i: archetype_weights[i + 1])
        best_w = archetype_weights[best_k]
        gto_w = archetype_weights[0]
        if best_w >= 0.44 and best_w >= 1.25 * gto_w:
            bank = load_rnr_bank()
            rows = bank.get(key) if bank else None
            if rows is not None and best_k < len(rows):
                base = (
                    gto_probs
                    if (gto_probs and len(gto_probs) == len(rows[best_k]))
                    else rows[0]
                )
                alpha = min(0.65, max(0.0, (best_w - 0.38) / 0.45))
                probs = tuple(
                    (1.0 - alpha) * b + alpha * r for b, r in zip(base, rows[best_k])
                )

    if probs is None:
        probs = gto_probs
    if probs is None:
        bank = load_rnr_bank()
        rows = bank.get(key) if bank else None
        if rows is None:
            return None
        probs = rows[0]

    if state.to_call <= 0:
        toks = ("k", "s", "m", "o") if street_idx >= 1 else ("k", "s", "m")
    else:
        toks = ("f", "c", "r") if n_aggr <= 1 else ("f", "c", "a")
    n = min(len(probs), len(toks))
    return {toks[i]: probs[i] for i in range(n)}
