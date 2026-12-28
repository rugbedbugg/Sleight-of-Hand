"""Multi-sizing postflop EV decision engine for Sleight-of-Hand v5."""

from __future__ import annotations

import math
import random

from sleight_of_hand.holdem.decision import Decision
from sleight_of_hand.holdem.equity import encode
from sleight_of_hand.holdem.opponent_model import is_oop_donk

from .blueprint import blueprint_prior
from .fast_eval import fast_range_equity
from .features import PostflopFeatures, extract_features
from .opponent_model_v2 import OpponentProfile
from .ranges_v2 import VillainRangeV2, build_villain_range, calling_range_for_bet


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _street_raises(state) -> int:
    phase = state.phase
    return sum(
        1
        for e in state.action_history
        if e.get("phase") == phase and e.get("action") in ("raise", "bet", "all_in")
    )


def _is_ip(state) -> bool:
    """In HU postflop, the small blind / button acts second (in position)."""
    hero = int(state.your_seat)
    for e in state.action_history:
        if e.get("action") == "post_small_blind":
            return int(e["seat"]) == hero
    return getattr(state, "dealer_seat", -1) == hero


def _was_pf_aggressor(state) -> bool:
    hero = int(state.your_seat)
    last = None
    for e in state.action_history:
        if e.get("phase", "preflop") == "preflop" and e.get("action") in (
            "raise",
            "all_in",
        ):
            last = int(e["seat"])
    return last == hero


def _ror_gamma(
    opp: OpponentProfile,
    hero_stack: int,
    opp_stack: int,
    eff_stack: int,
    bb: int,
) -> float:
    """Elimination-match Risk-of-Ruin risk aversion parameter gamma.

    Zero against balanced/GTO, maniac or trapper opponents, when short-stacked (<20bb),
    or without a chip lead; engages gently to protect a stack lead against passive/tight
    exploitable opponents on large coin-flip stack-offs.
    """
    if eff_stack < 20 * max(1, bb) or opp.hands_observed < 5:
        return 0.0
    if hero_stack <= 1.15 * max(1, opp_stack):
        return 0.0
    em = opp.exploit_mass
    if em < 0.50:
        return 0.0
    if len(opp.archetype_weights) >= 6:
        w_aggr = opp.archetype_weights[3] + opp.archetype_weights[5]
        if w_aggr >= 0.25:
            return 0.0
    conf = _clamp(opp.hands_observed / 14.0, 0.35, 1.0)
    return 0.18 * _clamp((em - 0.45) / 0.45, 0.0, 1.0) * conf


def _bet_variance(pot: float, amt: float, fold_eq: float, eq_called: float) -> float:
    """Exact variance of chip change for a bet/raise of size amt into pot."""
    p_fold = fold_eq
    p_win = (1.0 - fold_eq) * eq_called
    p_lose = (1.0 - fold_eq) * (1.0 - eq_called)
    w_fold = pot
    w_win = pot + amt
    w_lose = -amt
    mean = p_fold * w_fold + p_win * w_win + p_lose * w_lose
    ex2 = p_fold * w_fold * w_fold + p_win * w_win * w_win + p_lose * w_lose * w_lose
    return max(0.0, ex2 - mean * mean)


def _est_fold_equity(
    frac: float,
    phase: str,
    opp: OpponentProfile,
    feat: PostflopFeatures,
    vr: VillainRangeV2,
    is_raise: bool = False,
) -> float:
    """Estimate villain fold probability anchored cleanly to MDF + opponent fold rate."""
    alpha = frac / (1.0 + frac)
    street_mult = 0.90 if phase == "flop" else 0.86 if phase == "turn" else 0.83
    base_fold = alpha * street_mult

    opp_fold = (
        opp.fold_flop
        if phase == "flop"
        else opp.fold_turn
        if phase == "turn"
        else opp.fold_river
    )
    opp_delta = (opp_fold - 0.40) * 0.95
    fold_eq = base_fold + opp_delta

    if phase == "flop" and feat.board_wetness < 0.30 and frac <= 0.42:
        fold_eq += 0.055
    elif feat.board_wetness >= 0.55:
        fold_eq -= 0.035

    if vr.is_capped and phase in ("turn", "river"):
        fold_eq += 0.05

    # Villain calling prior street(s) filters out air, lowering subsequent barrel fold equity
    v_calls = sum(1 for ev in vr.events if ev.kind == "call")
    if v_calls >= 1 and not is_raise:
        fold_eq *= 0.82**v_calls

    if is_raise:
        fold_eq = fold_eq * 0.88 if phase != "river" else fold_eq * 0.58

    return _clamp(fold_eq, 0.05, 0.74)


def _pikl_pick(
    candidates: list[tuple[Decision, float, str]],
    bp_prior: dict[str, float] | None,
    pot: float,
    opp: OpponentProfile,
    rng: random.Random,
) -> Decision:
    """piKL selection: pi(a) propto (pi_GTO(a) + eps) * exp((EV(a) - EV_max) / tau).

    When EVs are close, follows the 36M-iter MCCFR+ GTO blueprint; when exact
    range-EV identifies a clear exploit or abstraction error, overrides cleanly.
    """
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_dec, best_ev, _ = candidates[0]
    if len(candidates) == 1:
        return best_dec

    if not bp_prior:
        gap = best_ev - candidates[1][1]
        tie_band = max(1.0, 0.045 * pot)
        if gap >= tie_band:
            return best_dec
        temp = max(1.0, 0.025 * pot)
        close = [(d, ev) for d, ev, _ in candidates if best_ev - ev <= tie_band]
        weights = [math.exp((ev - best_ev) / temp) for _, ev in close]
        return rng.choices([d for d, _ in close], weights=weights)[0]

    # Tight KL temperature tau: posterior-mixed RNR blueprint guides close spots
    # without overriding clear exact-range EV edges.
    conf = _clamp(opp.hands_observed / (opp.hands_observed + 8.0), 0.0, 1.0)
    tau = max(
        1.0,
        pot * _clamp(0.042 - 0.022 * conf * opp.exploit_mass, 0.018, 0.042),
    )

    weights = []
    for _dec, ev, tok in candidates:
        p_bp = bp_prior.get(tok, 0.05)
        w = (p_bp + 0.04) * math.exp(_clamp((ev - best_ev) / tau, -30.0, 0.0))
        weights.append(w)
    if sum(weights) <= 1e-12:
        return best_dec
    return rng.choices([d for d, _, _ in candidates], weights=weights)[0]


def decide_postflop_v5(
    state,
    rng: random.Random,
    opp: OpponentProfile,
    samples: int = 256,
) -> Decision:
    """Multi-sizing EV postflop engine with exact river enumeration."""
    valid = set(state.valid_actions)
    phase = state.phase
    pot = max(1, int(state.pot))
    hero_stack = max(0, int(state.your_stack))
    opp_stack = (
        max(0, int(state.opponent_stacks[0])) if state.opponent_stacks else hero_stack
    )
    eff_stack = min(hero_stack, opp_stack)

    hole = (encode(str(state.hole_cards[0])), encode(str(state.hole_cards[1])))
    board = tuple(encode(str(c)) for c in state.board)
    feat = extract_features(hole, board, pot, eff_stack)

    vr = build_villain_range(
        hole,
        board,
        list(state.action_history),
        int(state.your_seat),
        open_width=_clamp(opp.btn_open * 100.0, 42.0, 95.0),
        iso_width=_clamp(opp.bb_iso * 100.0, 18.0, 75.0),
        three_bet_width=_clamp(opp.bb_3bet * 100.0, 9.0, 50.0),
        four_bet_width=8.5,
        villain_agg_bias=opp.agg_bias,
        villain_raise_bias=opp.raise_bias,
        villain_overbet_bias=opp.overbet_bias,
    )

    eq = fast_range_equity(hole, board, vr.combos, vr.weights, rng, samples=samples)
    bp_prior = blueprint_prior(
        state,
        hole,
        board,
        feat,
        eff_stack,
        rng,
        archetype_weights=opp.archetype_weights,
    )
    bb = max(1, int(getattr(state, "big_blind", 20)))
    gamma_ror = _ror_gamma(opp, hero_stack, opp_stack, eff_stack, bb)
    ror_scale = gamma_ror / (2.0 * max(1.0, float(eff_stack)))
    ip = _is_ip(state)
    can_raise = "raise" in valid and state.max_raise > 0 and eff_stack > 0
    lower = min(state.min_raise, state.max_raise) if can_raise else 0
    upper = state.max_raise if can_raise else 0

    def clamp_raise(target: float) -> int:
        amt = max(lower, min(upper, round(target)))
        # Snap to all-in if raising commits >= 72% of our remaining stack
        if amt >= 0.72 * upper:
            return upper
        return amt

    # =========================================================================
    # BRANCH A: CHECKING IS FREE (to_call == 0)
    # =========================================================================
    if "check" in valid and state.to_call <= 0:
        donk = is_oop_donk(state)
        pf_aggr = _was_pf_aggressor(state)

        # Realization of checking
        if phase == "river":
            check_real = 1.00
        elif feat.tier >= 1:
            check_real = 0.96 if ip else 0.89
        elif feat.draw_outs >= 8:
            check_real = 0.92 if ip else 0.85
        else:
            check_real = 0.80 if ip else 0.70
        # Trapping bonus vs very aggressive villains who stab when checked to
        trap_bonus = 0.0
        if feat.tier >= 4 and opp.agg_bias > 0.08 and not ip and phase != "river":
            trap_bonus = 0.08 * pot
        ev_check = eq * check_real * pot + trap_bonus

        candidates: list[tuple[Decision, float, str]] = [
            (Decision("check"), ev_check, "k")
        ]

        if can_raise:
            # Candidate bet fractions: small, medium, polarized overbet (keep 1-pair variance controlled)
            bet_fracs: list[float] = []
            if phase == "flop":
                bet_fracs = [0.33, 0.66]
                if feat.spr <= 1.5 and (feat.tier >= 3 or feat.draw_outs >= 9):
                    bet_fracs.append(1.10)
            elif phase == "turn":
                bet_fracs = [0.38, 0.68, 1.18]
            else:  # river
                bet_fracs = [0.35, 0.68, 1.25]

            seen_amounts: set[int] = set()
            for frac in bet_fracs:
                amt = clamp_raise(pot * frac)
                if amt in seen_amounts or amt <= 0:
                    continue
                seen_amounts.add(amt)
                eff_frac = amt / pot

                # Donk guard: rarely donk OOP into prior-street aggressor unless monster or strong draw
                if donk:
                    if feat.tier < 4 and feat.draw_outs < 9:
                        continue
                    if eff_frac > 0.75 and feat.tier < 4:
                        continue

                # Polarized overbet & river medium-pair discipline
                if phase == "river" and feat.tier in (1, 2):
                    if eff_frac >= 0.58 or amt >= 0.65 * upper:
                        continue
                    if feat.board_four_flush or feat.board_four_straight:
                        continue
                v_calls = sum(1 for ev in vr.events if ev.kind == "call")
                # Multi-barrel air discipline: give up 0-draw air on turn/river once villain called prior street(s)
                if (
                    phase == "turn"
                    and v_calls >= 1
                    and feat.tier == 0
                    and feat.draw_outs < 8
                    and eq < 0.54
                ):
                    continue
                if phase == "river" and feat.tier == 0:
                    if v_calls >= 2:
                        continue  # never fire 3rd-barrel air into a villain who called flop & turn
                    if (
                        (eff_frac >= 0.42 or amt >= 0.55 * upper)
                        and feat.blocker_score < 0.35
                        and opp.fold_river < 0.48
                    ):
                        continue
                # Against sticky callers or sticky check-raisers, skip low-equity air (keep Ace-high value bets!)
                w_station = (
                    opp.archetype_weights[1] if len(opp.archetype_weights) >= 6 else 0.0
                )
                if (
                    phase in ("flop", "turn")
                    and feat.tier == 0
                    and feat.draw_outs < 8
                    and eq < 0.50
                    and (
                        opp.fold_any < 0.28
                        or opp.fold_flop < 0.26
                        or (w_station >= 0.45 and opp.pf_raise < 0.14)
                        or (phase == "turn" and opp.fold_turn < 0.28)
                        or (
                            phase == "flop"
                            and opp.pf_raise >= 0.22
                            and opp.fold_flop < 0.42
                        )
                    )
                ):
                    continue
                # On wet flops with low-equity air, check back unless villain over-folds
                if (
                    phase == "flop"
                    and feat.tier == 0
                    and feat.draw_outs < 4
                    and eq < 0.45
                    and feat.board_wetness >= 0.42
                    and opp.fold_flop < 0.44
                ):
                    continue
                if eff_frac >= 0.90:
                    if feat.tier in (1, 2):
                        continue
                    if feat.tier == 3 and eq < 0.64:
                        continue
                    if feat.tier == 0:
                        if phase == "turn" and feat.draw_outs < 8:
                            continue
                        if phase == "river" and (
                            feat.blocker_score < 0.40
                            or not vr.is_capped
                            or opp.fold_river < 0.38
                        ):
                            continue
                        if phase == "flop":
                            continue

                fold_eq = _est_fold_equity(
                    eff_frac, phase, opp, feat, vr, is_raise=False
                )
                call_vr = calling_range_for_bet(vr, board, fold_eq)
                eq_called = fast_range_equity(
                    hole,
                    board,
                    call_vr.combos,
                    call_vr.weights,
                    rng,
                    samples=max(128, samples // 2),
                )

                ev_bet = fold_eq * pot + (1.0 - fold_eq) * (
                    eq_called * (pot + 2.0 * amt) - amt
                )
                # Flip-only RoR penalty: never penalize strong value bets (eq_called >= 0.56)
                if ror_scale > 0.0 and amt >= 0.30 * eff_stack and eq_called < 0.56:
                    ev_bet -= ror_scale * _bet_variance(
                        float(pot), float(amt), fold_eq, eq_called
                    )

                # Opponent-specific exploitation adjustments (no double-counted air c-bet bonus)
                if (
                    phase == "flop"
                    and pf_aggr
                    and eff_frac <= 0.42
                    and (feat.tier >= 1 or feat.draw_outs >= 4 or opp.fold_flop >= 0.42)
                    and opp.pf_raise < 0.21
                ):
                    ev_bet += (0.04 if ip else 0.015) * pot
                if phase == "turn" and vr.is_capped and 0.45 <= eff_frac <= 0.85:
                    ev_bet += 0.05 * pot
                if phase in ("flop", "turn") and feat.draw_outs >= 8 and feat.tier <= 1:
                    ev_bet += 0.06 * pot
                if (
                    phase == "river"
                    and feat.tier == 0
                    and vr.is_capped
                    and feat.blocker_score >= 0.25
                    and opp.fold_river >= 0.38
                ):
                    ev_bet += 0.05 * pot
                # Against calling stations: zero air bluffs, big value bets with TPGK+
                if (
                    feat.tier == 0
                    and feat.draw_outs < 8
                    and eq < 0.50
                    and opp.fold_any < 0.30
                    and phase != "river"
                ):
                    ev_bet -= 0.16 * pot
                if (
                    feat.tier == 0
                    and eq < 0.52
                    and opp.fold_any < 0.32
                    and phase == "river"
                ):
                    ev_bet -= 0.20 * pot
                if (
                    feat.tier >= 3
                    and eq_called >= 0.62
                    and opp.fold_any < 0.34
                    and eff_frac >= 0.85
                ):
                    ev_bet += 0.10 * pot

                tok = "s" if eff_frac <= 0.50 else "m" if eff_frac <= 0.98 else "o"
                candidates.append((Decision("raise", amt), ev_bet, tok))

        return _pikl_pick(candidates, bp_prior, float(pot), opp, rng)

    # =========================================================================
    # BRANCH B: FACING A BET OR RAISE (to_call > 0)
    # =========================================================================
    call_cost = min(int(state.to_call), hero_stack)
    pot_before_bet = max(1, pot - call_cost)
    bet_ratio = call_cost / pot_before_bet
    st_raises = _street_raises(state)

    candidates = [(Decision("fold"), 0.0, "f")]

    # 1. EV(call)
    adj_eq = eq
    if phase in ("flop", "turn"):
        # Implied odds for strong draws
        if feat.draw_outs >= 9:
            adj_eq += 0.06 if ip else 0.04
        elif feat.draw_outs >= 8:
            adj_eq += 0.04 if ip else 0.025
        # Defend wider IP vs tiny 0.33p stabs with pairs, draws or high cards
        if (
            ip
            and bet_ratio <= 0.45
            and (
                feat.tier >= 1
                or feat.draw_outs >= 4
                or max(hole[0] >> 2, hole[1] >> 2) >= 10
            )
        ):
            adj_eq += 0.04
        # Reverse implied odds for weak one-pair facing big bets deep
        if (
            feat.tier <= 1
            and bet_ratio >= 0.85
            and feat.spr >= 3.5
            and opp.bet_overbet < 0.30
        ):
            adj_eq -= 0.045
        if feat.tier <= 1 and st_raises >= 2:
            adj_eq -= 0.06
        # Against loose maniacs / random-raising bots (never tight nits), bluff-catch wider
        is_loose_maniac = (
            (opp.pf_raise >= 0.24 or opp.agg_bias >= 0.14)
            and opp.btn_open >= 0.55
            and opp.fold_flop < 0.45
        )
        if is_loose_maniac and feat.tier >= 1:
            adj_eq += 0.06
        if (
            (feat.board_four_flush or feat.board_four_straight)
            and feat.tier <= 3
            and st_raises >= 2
        ):
            adj_eq -= 0.14
    else:
        # River: exact enumeration already done! Apply polarized raise/overbet discipline.
        prior_raise = any(ev.kind == "raise" for ev in vr.events)
        is_loose_maniac_r = (
            (opp.pf_raise >= 0.26 or opp.agg_bias >= 0.16)
            and opp.btn_open >= 0.55
            and opp.fold_flop < 0.45
        )
        if is_loose_maniac_r and feat.tier >= 1:
            adj_eq += 0.06
        if st_raises >= 2 and feat.tier <= 2 and opp.pf_raise < 0.24:
            adj_eq -= 0.18
        elif st_raises >= 2 and feat.tier == 3:
            if feat.board_four_flush or feat.board_four_straight:
                adj_eq -= 0.16
            elif opp.pf_raise < 0.22:
                adj_eq -= 0.09
        elif (
            prior_raise and feat.tier <= 2 and bet_ratio >= 0.65 and opp.pf_raise < 0.24
        ):
            adj_eq -= 0.09  # villain raised an earlier street and now barrels river big
        elif (
            prior_raise and feat.tier == 3 and bet_ratio >= 0.70 and opp.pf_raise < 0.22
        ):
            adj_eq -= (
                0.08  # villain raised flop/turn and fires big river barrel vs 1-pair
            )
        elif bet_ratio >= 1.15 and feat.tier <= 1 and opp.bet_overbet < 0.32:
            adj_eq -= 0.07
        if (
            (feat.board_four_flush or feat.board_four_straight)
            and feat.tier <= 3
            and bet_ratio >= 0.70
        ):
            adj_eq -= 0.13
        # Nut flush blocker bonus on river bluff-catching
        if feat.blocks_nut_flush and feat.tier >= 2 and feat.board_flush_possible:
            adj_eq += 0.03

    # SPR commitment floor: never fold top pair good kicker+ at SPR <= 1.8
    if feat.spr <= 1.8 and feat.tier >= 3:
        adj_eq = max(adj_eq, call_cost / max(1.0, pot + call_cost) + 0.04)

    adj_eq = _clamp(adj_eq, 0.0, 1.0)
    ev_call = adj_eq * (pot + call_cost) - call_cost
    # Flip-only RoR penalty on large marginal stack-off calls against passive/tight opponents
    if ror_scale > 0.0 and call_cost >= 0.38 * eff_stack and adj_eq < 0.58:
        var_call = adj_eq * (1.0 - adj_eq) * ((pot + call_cost) ** 2)
        ev_call -= ror_scale * var_call
    if "call" in valid:
        candidates.append((Decision("call"), ev_call, "c"))

    # 2. EV(raise) — disciplined value raises + high-equity semi-bluffs
    if can_raise and hero_stack > call_cost:
        pot_after_call = pot + call_cost
        # Standard raise size: ~2.8x-3.2x opponent's bet (~0.75 * pot_after_call above min_raise)
        r_target = clamp_raise(lower + 0.65 * pot_after_call)
        # Risked chips from current point is roughly (call_cost + raise_over_call)
        risked = min(hero_stack, r_target)
        raise_frac = risked / max(1, pot_after_call)

        # Disciplined facing-bet raising: monsters + strong combo/flush draws (no 1-pair 3-bet-pot punts)
        allow_raise = False
        if (
            feat.tier >= 4
            or feat.tier == 3
            and st_raises == 1
            and phase != "river"
            and (feat.spr <= 2.2 or eq >= 0.78)
            or phase == "flop"
            and st_raises == 1
            and feat.draw_outs >= 9
            and bet_ratio <= 0.85
            or phase == "turn"
            and st_raises == 1
            and feat.draw_outs >= 12
            and eq >= 0.35
            and bet_ratio <= 0.75
            or phase == "river"
            and st_raises == 1
            and feat.tier == 0
            and feat.blocks_nut_flush
            and opp.fold_river >= 0.45
        ):
            allow_raise = True

        if allow_raise and (st_raises == 1 or feat.tier >= 4):
            fold_eq_r = _est_fold_equity(
                raise_frac, phase, opp, feat, vr, is_raise=True
            )
            call_vr_r = calling_range_for_bet(vr, board, max(fold_eq_r, 0.48))
            eq_called_r = fast_range_equity(
                hole,
                board,
                call_vr_r.combos,
                call_vr_r.weights,
                rng,
                samples=max(128, samples // 2),
            )
            ev_raise = fold_eq_r * pot + (1.0 - fold_eq_r) * (
                eq_called_r * (pot + 2.0 * risked - call_cost) - risked
            )
            if ror_scale > 0.0 and risked >= 0.30 * eff_stack and eq_called_r < 0.64:
                p_f = fold_eq_r
                p_w = (1.0 - fold_eq_r) * eq_called_r
                p_l = (1.0 - fold_eq_r) * (1.0 - eq_called_r)
                w_f = float(pot)
                w_w = float(pot + risked - call_cost)
                w_l = -float(risked)
                m_r = p_f * w_f + p_w * w_w + p_l * w_l
                ex2_r = p_f * w_f * w_f + p_w * w_w * w_w + p_l * w_l * w_l
                ev_raise -= ror_scale * max(0.0, ex2_r - m_r * m_r)
            if feat.tier in (1, 2) and feat.draw_outs < 8 and phase != "river":
                ev_raise -= 0.15 * pot  # prevent weak 1-pair raise spew
            r_tok = "r" if st_raises == 1 else "a"
            candidates.append((Decision("raise", r_target), ev_raise, r_tok))

    return _pikl_pick(candidates, bp_prior, float(pot), opp, rng)
