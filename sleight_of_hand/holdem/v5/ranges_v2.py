"""Bet-size-aware and polarized Bayesian villain range engine for v5."""

from __future__ import annotations

from dataclasses import dataclass

from sleight_of_hand.holdem.hands import CLASSES, class_combos
from sleight_of_hand.holdem.preflop import share_in_top

from .fast_eval import rank_combos_on_board

STREETS = {"flop": 3, "turn": 4, "river": 5}
AGGRESSIVE = ("raise", "all_in", "bet")


@dataclass(frozen=True)
class StreetEvent:
    street: str
    kind: str  # small_bet, med_bet, overbet, super_overbet, raise, call, check
    bet_ratio: float


@dataclass(frozen=True)
class VillainRangeV2:
    combos: tuple[tuple[int, int], ...]
    weights: tuple[float, ...]
    preflop_width: float
    events: tuple[StreetEvent, ...]
    is_capped: bool


def _extract_history_signals(
    history: list[dict],
    villain: int,
    open_width: float,
    iso_width: float,
    three_bet_width: float,
    four_bet_width: float,
) -> tuple[float, tuple[StreetEvent, ...], bool]:
    """Parse preflop width and size-tagged postflop villain events."""
    pf_width = 100.0
    pf_raises = 0
    limped = False
    pot = 0
    street_contrib = {0: 0, 1: 0}
    level = 0
    cur_phase = "preflop"
    hero_bet_street = False
    events: list[StreetEvent] = []
    is_capped = False

    for entry in history:
        phase = entry.get("phase", "preflop")
        if phase != cur_phase:
            cur_phase = phase
            street_contrib = {0: 0, 1: 0}
            level = 0
            hero_bet_street = False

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
        elif act in AGGRESSIVE:
            target = max(amt, street_contrib.get(seat, 0))
            added = max(0, target - street_contrib.get(seat, 0))
            street_contrib[seat] = target
            pot += added
        else:
            added = 0

        if cur_phase == "preflop":
            if act == "call" and pf_raises == 0 and seat != villain:
                limped = True
            if act in AGGRESSIVE and street_contrib[seat] > level:
                pf_raises += 1
                level = street_contrib[seat]
                if seat == villain:
                    if pf_raises == 1:
                        pf_width = iso_width if limped else open_width
                    elif pf_raises == 2:
                        pf_width = three_bet_width
                    else:
                        pf_width = four_bet_width
            elif act == "call" and seat == villain and pf_raises >= 1:
                # Calling a raise preflop caps villain's absolute top-3% monsters slightly
                is_capped = True
        elif cur_phase in STREETS:
            if seat != villain:
                if act in AGGRESSIVE:
                    hero_bet_street = True
            else:
                if act in AGGRESSIVE:
                    ratio = added / pot_before
                    if hero_bet_street or owed > 0:
                        events.append(StreetEvent(cur_phase, "raise", ratio))
                        is_capped = False
                    elif ratio <= 0.42:
                        events.append(StreetEvent(cur_phase, "small_bet", ratio))
                    elif ratio <= 0.88:
                        events.append(StreetEvent(cur_phase, "med_bet", ratio))
                    elif ratio <= 1.40:
                        events.append(StreetEvent(cur_phase, "overbet", ratio))
                        is_capped = False
                    else:
                        events.append(StreetEvent(cur_phase, "super_overbet", ratio))
                        is_capped = False
                elif act == "call" and owed > 0:
                    ratio = added / pot_before
                    events.append(StreetEvent(cur_phase, "call", ratio))
                    if ratio >= 0.45:
                        is_capped = True
                elif act == "check":
                    events.append(StreetEvent(cur_phase, "check", 0.0))
                    is_capped = True
            if act in AGGRESSIVE and street_contrib[seat] > level:
                level = street_contrib[seat]

    return pf_width, tuple(events), is_capped


def _preflop_combos(
    width: float, dead: set[int]
) -> tuple[list[tuple[int, int]], list[float]]:
    combos: list[tuple[int, int]] = []
    weights: list[float] = []
    for label in CLASSES:
        w = share_in_top(label, width)
        if w <= 0.0:
            continue
        for c in class_combos(label):
            if c[0] not in dead and c[1] not in dead:
                combos.append(c)
                weights.append(w)
    return combos, weights


def _narrow_merged(
    ranks: list[int],
    weights: list[float],
    keep_pct: float,
    floor: float,
) -> list[float]:
    """Linear top-keep_pct narrowing (used for merged small/medium bets)."""
    total = sum(weights)
    if total <= 0.0:
        return list(weights)
    order = sorted(range(len(weights)), key=ranks.__getitem__, reverse=True)
    target = keep_pct / 100.0 * total
    out = list(weights)
    seen = 0.0
    for idx in order:
        w = weights[idx]
        if seen < target:
            out[idx] = w
        else:
            out[idx] = w * floor
        seen += w
    return out


def _narrow_polarized(
    ranks: list[int],
    weights: list[float],
    value_pct: float,
    mid_floor: float,
    bluff_pct: float,
    bluff_floor: float,
) -> list[float]:
    """Polarized narrowing: strong value top + bluff bottom, deprioritizing medium bluff-catchers."""
    total = sum(weights)
    if total <= 0.0:
        return list(weights)
    order = sorted(range(len(weights)), key=ranks.__getitem__, reverse=True)
    val_cut = value_pct / 100.0 * total
    bluff_start = (100.0 - bluff_pct) / 100.0 * total
    out = list(weights)
    seen = 0.0
    for idx in order:
        w = weights[idx]
        if seen < val_cut:
            out[idx] = w
        elif seen >= bluff_start:
            out[idx] = w * bluff_floor
        else:
            out[idx] = w * mid_floor
        seen += w
    return out


def _narrow_capped(
    ranks: list[int],
    weights: list[float],
    cap_top_pct: float,
    cap_factor: float,
    keep_bottom_cut: float,
    bottom_floor: float,
) -> list[float]:
    """Narrowing for checks and calls: trims top monsters and worst air."""
    total = sum(weights)
    if total <= 0.0:
        return list(weights)
    order = sorted(range(len(weights)), key=ranks.__getitem__, reverse=True)
    top_cut = cap_top_pct / 100.0 * total
    bot_cut = keep_bottom_cut / 100.0 * total
    out = list(weights)
    seen = 0.0
    for idx in order:
        w = weights[idx]
        if seen < top_cut:
            out[idx] = w * cap_factor
        elif seen < bot_cut:
            out[idx] = w
        else:
            out[idx] = w * bottom_floor
        seen += w
    return out


def build_villain_range(
    hole: tuple[int, int],
    board: tuple[int, ...],
    history: list[dict],
    hero_seat: int,
    *,
    open_width: float = 75.0,
    iso_width: float = 38.0,
    three_bet_width: float = 22.0,
    four_bet_width: float = 8.0,
    villain_agg_bias: float = 0.0,
    villain_raise_bias: float = 0.0,
    villain_overbet_bias: float = 0.0,
) -> VillainRangeV2:
    """Build a bet-size-conditioned, polarized villain range from public history."""
    villain = 1 - hero_seat
    pf_width, events, is_capped = _extract_history_signals(
        history,
        villain,
        open_width=open_width,
        iso_width=iso_width,
        three_bet_width=three_bet_width,
        four_bet_width=four_bet_width,
    )
    dead = {hole[0], hole[1], *board}
    combos, weights = _preflop_combos(pf_width, dead)
    if not combos:
        combos, weights = _preflop_combos(100.0, dead)

    # Cache board rankings per street length to avoid redundant work
    rank_cache: dict[int, list[int]] = {}
    for ev in events:
        n_board = STREETS[ev.street]
        if n_board > len(board):
            continue
        if n_board not in rank_cache:
            rank_cache[n_board] = rank_combos_on_board(combos, board[:n_board])
        ranks = rank_cache[n_board]

        if ev.kind == "small_bet":
            keep = min(85.0, 62.0 + 18.0 * max(0.0, villain_agg_bias))
            floor = max(0.12, min(0.65, 0.28 + 0.35 * villain_agg_bias))
            weights = _narrow_merged(ranks, weights, keep, floor)
        elif ev.kind == "med_bet":
            keep = min(70.0, 44.0 + 18.0 * max(0.0, villain_agg_bias))
            floor = max(0.08, min(0.52, 0.16 + 0.32 * villain_agg_bias))
            weights = _narrow_merged(ranks, weights, keep, floor)
        elif ev.kind == "overbet":
            # Tight polarized baseline, widening bluffs strongly only vs observed overbettors/LAGs
            val = 24.0 if ev.street != "river" else 20.0
            bluff_f = max(
                0.06,
                min(
                    0.62,
                    0.15
                    + 0.55 * max(0.0, villain_overbet_bias)
                    + 0.30 * max(0.0, villain_agg_bias),
                ),
            )
            weights = _narrow_polarized(ranks, weights, val, 0.08, 30.0, bluff_f)
        elif ev.kind == "super_overbet":
            val = 16.0 if ev.street != "river" else 13.0
            bluff_f = max(
                0.05,
                min(
                    0.50,
                    0.11
                    + 0.48 * max(0.0, villain_overbet_bias)
                    + 0.25 * max(0.0, villain_agg_bias),
                ),
            )
            weights = _narrow_polarized(ranks, weights, val, 0.05, 26.0, bluff_f)
        elif ev.kind == "raise":
            val = 18.0 if ev.street != "river" else 13.0
            bluff_f = max(0.05, min(0.52, 0.10 + 0.45 * max(0.0, villain_raise_bias)))
            weights = _narrow_polarized(ranks, weights, val, 0.06, 28.0, bluff_f)
        elif ev.kind == "call":
            keep_cut = max(42.0, min(82.0, 76.0 - 20.0 * ev.bet_ratio))
            weights = _narrow_capped(ranks, weights, 10.0, 0.45, keep_cut, 0.14)
        elif ev.kind == "check":
            weights = _narrow_capped(ranks, weights, 14.0, 0.58, 100.0, 1.0)

    return VillainRangeV2(
        combos=tuple(combos),
        weights=tuple(weights),
        preflop_width=pf_width,
        events=events,
        is_capped=is_capped,
    )


def calling_range_for_bet(
    vr: VillainRangeV2,
    board: tuple[int, ...],
    fold_equity: float,
) -> VillainRangeV2:
    """Narrow villain's current range to the portion that continues vs hero's bet."""
    continue_pct = max(12.0, min(95.0, (1.0 - fold_equity) * 100.0))
    ranks = rank_combos_on_board(vr.combos, board)
    weights = _narrow_merged(ranks, list(vr.weights), continue_pct, 0.04)
    return VillainRangeV2(
        combos=vr.combos,
        weights=tuple(weights),
        preflop_width=vr.preflop_width,
        events=vr.events,
        is_capped=vr.is_capped,
    )
