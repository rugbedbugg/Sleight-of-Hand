"""Fast pure-Python bitmask 5-7 card evaluator and exact river equity engine."""

from __future__ import annotations

import random
from bisect import bisect_right
from itertools import accumulate

from sleight_of_hand.holdem.equity import DECK

# Precomputed lookup tables over 13-bit rank bitmasks (bit 0 = 2 .. bit 12 = A).
_STRAIGHT_HIGH = [0] * 8192
_TOP1 = [0] * 8192
_TOP2 = [0] * 8192
_TOP3 = [0] * 8192
_TOP5 = [0] * 8192

for _m in range(1, 8192):
    _bits = [r for r in range(12, -1, -1) if _m & (1 << r)]
    _TOP1[_m] = _bits[0] + 2
    if len(_bits) >= 2:
        _TOP2[_m] = ((_bits[0] + 2) << 12) | ((_bits[1] + 2) << 8)
    if len(_bits) >= 3:
        _TOP3[_m] = (
            ((_bits[0] + 2) << 12) | ((_bits[1] + 2) << 8) | ((_bits[2] + 2) << 4)
        )
    if len(_bits) >= 5:
        _TOP5[_m] = (
            ((_bits[0] + 2) << 16)
            | ((_bits[1] + 2) << 12)
            | ((_bits[2] + 2) << 8)
            | ((_bits[3] + 2) << 4)
            | (_bits[4] + 2)
        )
    # Check straights from A-high (bits 12..8) down to 6-high (bits 4..0)
    _sh = 0
    for _hi in range(12, 3, -1):
        _pat = 0x1F << (_hi - 4)
        if (_m & _pat) == _pat:
            _sh = _hi + 2
            break
    if _sh == 0 and (_m & 0x100F) == 0x100F:
        _sh = 5  # Wheel A-2-3-4-5
    _STRAIGHT_HIGH[_m] = _sh

del _m, _bits, _sh, _hi, _pat


def _eval_masks(
    r1: int,
    r2: int,
    r3: int,
    r4: int,
    s0: int,
    s1: int,
    s2: int,
    s3: int,
) -> int:
    """Evaluate packed 32-bit hand strength from pre-accumulated rank/suit bitmasks."""
    flush_mask = 0
    for sm in (s0, s1, s2, s3):
        if sm.bit_count() >= 5:
            sf = _STRAIGHT_HIGH[sm]
            if sf:
                return (8 << 20) | sf
            flush_mask = sm
            break
    if r4:
        q = _TOP1[r4]
        k = _TOP1[r1 ^ r4]
        return (7 << 20) | (q << 16) | (k << 12)
    if r3:
        t = _TOP1[r3]
        p_mask = r2 ^ (1 << (t - 2))
        if p_mask:
            return (6 << 20) | (t << 16) | (_TOP1[p_mask] << 12)
    if flush_mask:
        return (5 << 20) | _TOP5[flush_mask]
    st = _STRAIGHT_HIGH[r1]
    if st:
        return (4 << 20) | st
    if r3:
        t = _TOP1[r3]
        return (3 << 20) | (t << 16) | _TOP2[r1 ^ r3]
    if r2:
        p1 = _TOP1[r2]
        rem = r2 ^ (1 << (p1 - 2))
        if rem:
            p2 = _TOP1[rem]
            k1 = _TOP1[r1 ^ (1 << (p1 - 2)) ^ (1 << (p2 - 2))]
            return (2 << 20) | (p1 << 16) | (p2 << 12) | (k1 << 8)
        return (1 << 20) | (p1 << 16) | _TOP3[r1 ^ r2]
    return _TOP5[r1]


def _board_masks(board: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    r1 = r2 = r3 = r4 = 0
    s0 = s1 = s2 = s3 = 0
    for c in board:
        bit = 1 << (c >> 2)
        r4 |= r3 & bit
        r3 |= r2 & bit
        r2 |= r1 & bit
        r1 |= bit
        suit = c & 3
        if suit == 0:
            s0 |= bit
        elif suit == 1:
            s1 |= bit
        elif suit == 2:
            s2 |= bit
        else:
            s3 |= bit
    return (r1, r2, r3, r4, s0, s1, s2, s3)


def _eval_with_board_masks(c0: int, c1: int, bm: tuple[int, ...]) -> int:
    r1, r2, r3, r4, s0, s1, s2, s3 = bm
    b0 = 1 << (c0 >> 2)
    r4 |= r3 & b0
    r3 |= r2 & b0
    r2 |= r1 & b0
    r1 |= b0
    st0 = c0 & 3
    if st0 == 0:
        s0 |= b0
    elif st0 == 1:
        s1 |= b0
    elif st0 == 2:
        s2 |= b0
    else:
        s3 |= b0

    b1 = 1 << (c1 >> 2)
    r4 |= r3 & b1
    r3 |= r2 & b1
    r2 |= r1 & b1
    r1 |= b1
    st1 = c1 & 3
    if st1 == 0:
        s0 |= b1
    elif st1 == 1:
        s1 |= b1
    elif st1 == 2:
        s2 |= b1
    else:
        s3 |= b1

    return _eval_masks(r1, r2, r3, r4, s0, s1, s2, s3)


def rank_cards(cards: tuple[int, ...] | list[int]) -> int:
    """Rank best 5 of 5-7 integer-encoded cards as a single comparable int."""
    r1, r2, r3, r4, s0, s1, s2, s3 = _board_masks(cards)
    return _eval_masks(r1, r2, r3, r4, s0, s1, s2, s3)


def rank_combos_on_board(
    combos: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    board: tuple[int, ...] | list[int],
) -> list[int]:
    """Evaluate all 2-card combos on a shared 3-5 card board using pre-folded masks."""
    bm = _board_masks(board)
    return [_eval_with_board_masks(c0, c1, bm) for c0, c1 in combos]


def exact_river_equity(
    hole: tuple[int, int],
    board: tuple[int, ...],
    combos: tuple[tuple[int, int], ...],
    weights: tuple[float, ...],
) -> float:
    """Exact showdown equity against a weighted villain range on a 5-card river."""
    bm = _board_masks(board)
    hero_rank = _eval_with_board_masks(hole[0], hole[1], bm)
    win = 0.0
    total = 0.0
    for (c0, c1), w in zip(combos, weights):
        if w <= 0.0:
            continue
        total += w
        vr = _eval_with_board_masks(c0, c1, bm)
        if hero_rank > vr:
            win += w
        elif hero_rank == vr:
            win += 0.5 * w
    return win / total if total > 0.0 else 0.5


def fast_range_equity(
    hole: tuple[int, int],
    board: tuple[int, ...],
    combos: tuple[tuple[int, int], ...],
    weights: tuple[float, ...],
    rng: random.Random,
    samples: int = 320,
) -> float:
    """Exact equity on river; fast bitmask Monte Carlo equity on flop and turn."""
    if not combos:
        return 0.5
    if len(board) == 5:
        return exact_river_equity(hole, board, combos, weights)

    cumulative = list(accumulate(weights))
    total = cumulative[-1]
    if total <= 0.0:
        return 0.5

    h0, h1 = hole
    known = {h0, h1, *board}
    deck = [c for c in DECK if c not in known]
    missing = 5 - len(board)
    bm_base = _board_masks(board)

    share = 0.0
    n_combos = len(combos)
    for _ in range(samples):
        pick = min(bisect_right(cumulative, rng.random() * total), n_combos - 1)
        v0, v1 = combos[pick]
        # Draw missing runout cards avoiding v0 and v1
        if missing == 1:
            while True:
                rc = deck[rng.randrange(len(deck))]
                if rc != v0 and rc != v1:
                    break
            r1, r2, r3, r4, s0, s1, s2, s3 = bm_base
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
        else:
            # missing == 2 (flop)
            while True:
                rc0 = deck[rng.randrange(len(deck))]
                if rc0 != v0 and rc0 != v1:
                    break
            while True:
                rc1 = deck[rng.randrange(len(deck))]
                if rc1 != rc0 and rc1 != v0 and rc1 != v1:
                    break
            r1, r2, r3, r4, s0, s1, s2, s3 = bm_base
            for rc in (rc0, rc1):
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

        ours = _eval_with_board_masks(h0, h1, bm)
        theirs = _eval_with_board_masks(v0, v1, bm)
        if ours > theirs:
            share += 1.0
        elif ours == theirs:
            share += 0.5
    return share / samples
