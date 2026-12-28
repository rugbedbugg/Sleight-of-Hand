"""Stack-depth-aware GTO-informed heads-up preflop engine for v5."""

from __future__ import annotations

import random

from sleight_of_hand.holdem import preflop
from sleight_of_hand.holdem.decision import Decision
from sleight_of_hand.holdem.hands import COMBOS, TOTAL_COMBOS, hand_class
from sleight_of_hand.holdem.preflop import (
    Facing,
    Position,
    equity_vs_top,
    required_equity,
)
from sleight_of_hand.holdem.preflop_tables import ORDER

_RANKS = "23456789TJQKA"


def _playability_score(label: str) -> float:
    """HU postflop playability score for 25bb+ stacks (higher = better)."""
    r1 = _RANKS.index(label[0])
    r2 = _RANKS.index(label[1])
    suited = label.endswith("s")
    pair = len(label) == 2

    # Base all-in equity vs 80% range
    eq = equity_vs_top(label, 80.0)
    score = eq * 100.0

    if pair:
        # Pocket pairs realize well and flop sets
        score += 4.5 + (0.4 * r1)
    elif suited:
        # Suitedness adds huge postflop playability & flush equity
        score += 5.2
        gap = r1 - r2
        if gap == 1 and r2 >= 2:  # 54s+
            score += 4.2
        elif gap == 2 and r2 >= 3:  # 75s+
            score += 2.6
        elif gap == 3 and r2 >= 4:  # 96s+
            score += 1.2
        if r1 == 12:  # suited aces
            score += 2.5
        elif r1 == 11:  # suited kings
            score += 1.2
    else:
        gap = r1 - r2
        if gap == 1 and r2 >= 4:  # 76o+
            score += 1.4
        elif gap == 2 and r2 >= 6:  # T8o+
            score += 0.6
        # Penalize dominated offsuit junk (K2o-K5o, Q2o-Q6o, J2o-J6o)
        if r1 <= 11 and r2 <= 4 and gap >= 4:
            score -= 3.5
    return score


PLAYABILITY_ORDER: tuple[str, ...] = tuple(
    sorted(ORDER, key=_playability_score, reverse=True)
)

PLAY_PERCENTILES: dict[str, tuple[float, float]] = {}
_seen = 0
for _lbl in PLAYABILITY_ORDER:
    PLAY_PERCENTILES[_lbl] = (
        100.0 * _seen / TOTAL_COMBOS,
        100.0 * (_seen + COMBOS[_lbl]) / TOTAL_COMBOS,
    )
    _seen += COMBOS[_lbl]
del _seen, _lbl

# Polarized 3-bet bluff candidates: suited wheel aces, suited kings/connectors
_POLAR_3BET_BLUFFS = frozenset(
    {
        "A5s",
        "A4s",
        "A3s",
        "A2s",
        "K8s",
        "K7s",
        "K6s",
        "K5s",
        "Q8s",
        "J8s",
        "T8s",
        "97s",
        "87s",
        "76s",
        "65s",
    }
)

_POLAR_4BET_BLUFFS = frozenset({"A5s", "A4s", "A3s", "KJo", "KQo", "AJo"})
_DEEP_5BET_JAM = frozenset({"AA", "KK", "QQ", "AKs"})
_DEEP_4BET_VALUE = frozenset({"AA", "KK", "QQ", "JJ", "AKs", "AKo", "AQs"})


def play_share(label: str, pct: float) -> float:
    start, end = PLAY_PERCENTILES[label]
    return max(0.0, min(1.0, (pct - start) / (end - start)))


def allin_share(label: str, pct: float) -> float:
    return preflop.share_in_top(label, pct)


def _hand_realization(label: str, ip: bool) -> float:
    """Hand-class equity realization factor instead of flat 0.75 OOP."""
    if ip:
        if len(label) == 2 or label.endswith("s"):
            return 1.04
        return 0.96
    # Out of position (BB defending): suited & pairs realize well (target ~22-25% BB fold)
    if len(label) == 2:
        return 0.89
    if label.endswith("s"):
        return 0.88
    r1 = _RANKS.index(label[0])
    r2 = _RANKS.index(label[1])
    if r1 - r2 <= 2 and r2 >= 5:
        return 0.82
    if r1 >= 11:
        return 0.80
    return 0.72


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def decide_preflop_v5(
    state,
    rng: random.Random,
    *,
    opp_btn_open: float = 0.72,
    opp_btn_limp: float = 0.12,
    opp_bb_iso: float = 0.34,
    opp_bb_3bet: float = 0.15,
    opp_bb_fold_open: float = 0.34,
    opp_btn_fold_3bet: float = 0.45,
    opp_pf_raise: float = 0.13,
    shove_width_override: float | None = None,
) -> Decision | None:
    """Stack-depth-aware, opponent-adaptive heads-up preflop decision."""
    ctx, _reason = preflop.diagnose_context(state)
    if ctx is None:
        return None
    try:
        label = hand_class([str(c) for c in state.hole_cards])
    except ValueError:
        return None

    valid = set(state.valid_actions)
    eff_bb = ctx.effective_stack_bb
    bb = ctx.big_blind
    lower = min(state.min_raise, state.max_raise) if state.max_raise > 0 else 0
    upper = state.max_raise

    def do_raise(target_chips: float) -> Decision:
        if "raise" in valid and upper > 0:
            if target_chips >= 0.42 * ctx.effective_stack:
                return Decision("raise", upper)
            amt = max(lower, min(upper, round(target_chips)))
            return Decision("raise", amt)
        if "all_in" in valid:
            return Decision("all_in")
        if "call" in valid:
            return Decision("call")
        return Decision("check") if "check" in valid else Decision("fold")

    def do_jam() -> Decision:
        if "raise" in valid and upper > 0:
            return Decision("raise", upper)
        if "all_in" in valid:
            return Decision("all_in")
        return Decision("call") if "call" in valid else Decision("check")

    def do_call() -> Decision:
        if "check" in valid:
            return Decision("check")
        if "call" in valid:
            return Decision("call")
        return Decision("fold")

    def do_fold() -> Decision:
        if "check" in valid:
            return Decision("check")
        return Decision("fold") if "fold" in valid else do_call()

    # 1. BUTTON FIRST IN
    if ctx.facing is Facing.FIRST_IN:
        if eff_bb <= 8.5:
            # Modern HU SNG push/fold below 8.5bb (avoid turning >8.5bb edge into preflop flips)
            jam_top = _clamp(
                36.0 + (8.5 - eff_bb) * 5.0 + 30.0 * (opp_bb_fold_open - 0.34),
                22.0,
                78.0,
            )
            if rng.random() < allin_share(label, jam_top):
                return do_jam()
            if eff_bb >= 5.5 and rng.random() < play_share(
                label, min(88.0, jam_top + 22.0)
            ):
                return do_call()
            return do_fold()

        # Standard / deep BTN open: ~78% base, steals up to 96% vs extreme BB folders
        open_top = _clamp(
            78.0
            + 38.0 * (opp_bb_fold_open - 0.34)
            - 28.0 * max(0.0, opp_bb_3bet - 0.16),
            62.0,
            96.0,
        )
        limp_top = min(92.0, open_top + 7.0)
        p_raise = play_share(label, open_top)
        p_play = play_share(label, limp_top)
        r = rng.random()
        if r < p_raise:
            open_size = (2.25 if eff_bb >= 30.0 else 2.0) * bb
            return do_raise(open_size)
        if r < p_play:
            return do_call()
        return do_fold()

    # 2. BIG BLIND FACING LIMP
    if ctx.facing is Facing.LIMP:
        if eff_bb <= 9.0:
            jam_top = _clamp(24.0 + (9.0 - eff_bb) * 3.0, 20.0, 42.0)
            if rng.random() < allin_share(label, jam_top):
                return do_jam()
            return do_call()
        # Adaptive iso-raise width: punish frequent limpers & high folders
        iso_top = _clamp(
            32.0
            + 25.0 * max(0.0, opp_btn_limp - 0.12)
            + 20.0 * (opp_bb_fold_open - 0.34),
            24.0,
            48.0,
        )
        if rng.random() < play_share(label, iso_top):
            return do_raise(3.5 * bb)
        return do_call()

    # 3. BIG BLIND FACING BTN OPEN
    if ctx.facing is Facing.OPEN:
        open_w = _clamp(opp_btn_open * 100.0, 28.0, 95.0)
        if eff_bb <= 13.0:
            # Short-stack value 3-bet jam over BTN open (flat-call playable hands instead of flipping)
            jam_top = _clamp(
                14.0 + (13.0 - eff_bb) * 1.8 + 10.0 * max(0.0, opp_btn_open - 0.72),
                12.0,
                28.0,
            )
            if rng.random() < allin_share(label, jam_top):
                return do_jam()
        else:
            # Polarized 3-bet: top ~12.5% value + suited blocker bluffs
            val_3b = _clamp(12.5 + 14.0 * (opp_btn_fold_3bet - 0.45), 9.0, 18.0)
            if rng.random() < play_share(label, val_3b):
                return do_raise(3.2 * ctx.villain_bet)
            bluff_freq = _clamp(0.50 + 0.65 * (opp_btn_fold_3bet - 0.45), 0.18, 0.80)
            if label in _POLAR_3BET_BLUFFS and rng.random() < bluff_freq:
                return do_raise(3.2 * ctx.villain_bet)

        # Call decision using hand-class realization (targets ~25-32% BB fold)
        req = required_equity(ctx)
        eq = equity_vs_top(label, open_w) * _hand_realization(label, ip=False)
        if eff_bb >= 25.0 and (len(label) == 2 or label.endswith("s")):
            eq += 0.015
        if eq >= req:
            return do_call()
        if eq >= req - 0.02 and rng.random() < 0.35:
            return do_call()
        return do_fold()

    # 4. BUTTON FACING LIMP-RAISE (ISO)
    if ctx.facing is Facing.LIMP_RAISED:
        iso_w = _clamp(opp_bb_iso * 100.0, 20.0, 70.0)
        if rng.random() < allin_share(label, 5.5):
            return do_raise(2.8 * ctx.villain_bet)
        req = required_equity(ctx)
        eq = equity_vs_top(label, iso_w) * _hand_realization(label, ip=True)
        return do_call() if eq >= req else do_fold()

    # 5. FACING 3-BET (usually BTN IP)
    if ctx.facing is Facing.THREE_BET:
        three_w = _clamp(opp_bb_3bet * 100.0, 9.0, 50.0)
        # Adaptive 4-bet: punish heavy 3-bettors with wider value 4-bets
        if eff_bb >= 45.0:
            is_val_4b = (
                label in _DEEP_4BET_VALUE
                or (opp_bb_3bet >= 0.22 and label in {"TT", "99", "AJs", "KQs"})
                or (opp_bb_3bet >= 0.28 and label in {"88", "ATs", "AJo", "KJs", "KQo"})
            )
            if is_val_4b:
                return do_raise(2.3 * ctx.villain_bet)
            if label in _POLAR_4BET_BLUFFS and rng.random() < _clamp(
                0.15 + 0.75 * max(0.0, opp_bb_3bet - 0.16), 0.08, 0.45
            ):
                return do_raise(2.3 * ctx.villain_bet)
        else:
            val_4b = _clamp(6.0 + 28.0 * max(0.0, opp_bb_3bet - 0.15), 5.0, 18.0)
            if rng.random() < allin_share(label, val_4b):
                return do_jam() if eff_bb <= 42.0 else do_raise(2.3 * ctx.villain_bet)
        req = required_equity(ctx)
        ip = ctx.position is Position.BUTTON
        eq = equity_vs_top(label, three_w) * _hand_realization(label, ip=ip)
        if ip and eff_bb >= 25.0:
            eq += 0.03
        return do_call() if eq >= req else do_fold()

    # 6. FACING 4-BET+
    if ctx.facing is Facing.FOUR_BET_PLUS:
        if eff_bb >= 45.0:
            if label in _DEEP_5BET_JAM:
                return do_jam()
        elif rng.random() < allin_share(label, 4.0):
            return do_jam()
        req = required_equity(ctx)
        eq = equity_vs_top(label, 7.5 if eff_bb >= 45.0 else 10.0) * _hand_realization(
            label, ip=ctx.position is Position.BUTTON
        )
        return do_call() if eq >= req + 0.015 else do_fold()

    # 7. FACING SHOVE
    if ctx.facing is Facing.SHOVE:
        if shove_width_override is not None:
            w = shove_width_override
        else:
            bkt = preflop.stack_bucket(eff_bb)
            w = (
                preflop.DEFAULT_PREFLOP.reshove_width[bkt]
                if ctx.hero_acted
                else preflop.DEFAULT_PREFLOP.open_shove_width[bkt]
            )
        # Deep reshove protection: 5-bet jams at >=50bb are AA/KK/QQ/AKs (~2.5%)
        if (
            ctx.hero_acted
            and eff_bb >= 50.0
            and (shove_width_override is None or shove_width_override <= 20.0)
        ):
            w = min(w, 2.5 if ctx.raises >= 3 else 6.0)
        elif (
            ctx.hero_acted
            and eff_bb >= 35.0
            and (shove_width_override is None or shove_width_override <= 20.0)
        ):
            w = min(w, 4.5 if ctx.raises >= 3 else 8.5)
        req = required_equity(ctx)
        eq = equity_vs_top(label, w)
        return do_call() if eq >= req else do_fold()

    return None
