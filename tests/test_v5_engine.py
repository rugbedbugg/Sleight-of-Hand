"""Unit tests for Sleight-of-Hand v5 engine components."""

from __future__ import annotations

import random
import time

from chipzen import GameState

from bots.chipzen.bot import SleightOfHandBot
from sleight_of_hand.holdem.equity import DECK, encode, rank_hand
from sleight_of_hand.holdem.profiles import Counts
from sleight_of_hand.holdem.v5.archetype_posterior import (
    ARCHETYPE_NAMES,
    compute_archetype_posterior,
)
from sleight_of_hand.holdem.v5.fast_eval import exact_river_equity, rank_cards
from sleight_of_hand.holdem.v5.features import extract_features
from sleight_of_hand.holdem.v5.opponent_model_v2 import OpponentProfile
from sleight_of_hand.holdem.v5.postflop_ev import _ror_gamma
from sleight_of_hand.holdem.v5.ranges_v2 import build_villain_range


def test_fast_eval_matches_reference_order():
    rng = random.Random(12345)
    hands = [rng.sample(DECK, 7) for _ in range(4000)]
    ref = [rank_hand(h) for h in hands]
    fast = [rank_cards(h) for h in hands]
    for i in range(0, len(hands), 2):
        c_ref = (ref[i] > ref[i + 1]) - (ref[i] < ref[i + 1])
        c_fast = (fast[i] > fast[i + 1]) - (fast[i] < fast[i + 1])
        assert c_ref == c_fast


def test_exact_river_equity_matches_bruteforce():
    hole = (encode("As"), encode("Kh"))
    board = tuple(encode(c) for c in ("Kd", "7s", "2c", "9h", "4d"))
    combos = (
        (encode("Ad"), encode("Ac")),  # beats hero
        (encode("Ks"), encode("Qh")),  # loses to hero
        (encode("Ah"), encode("Kc")),  # ties hero
    )
    weights = (2.0, 3.0, 1.0)
    eq = exact_river_equity(hole, board, combos, weights)
    expected = (0.0 * 2.0 + 1.0 * 3.0 + 0.5 * 1.0) / 6.0
    assert abs(eq - expected) < 1e-9


def test_ranges_v2_narrows_tighter_against_overbet_than_small_bet():
    hole = (encode("Ks"), encode("Td"))
    board = tuple(encode(c) for c in ("As", "7s", "2s", "5c", "9h"))
    base_hist = [
        {"phase": "preflop", "seat": 0, "action": "post_small_blind", "amount": 50},
        {"phase": "preflop", "seat": 1, "action": "post_big_blind", "amount": 100},
        {"phase": "preflop", "seat": 0, "action": "raise", "amount": 250},
        {"phase": "preflop", "seat": 1, "action": "call", "amount": 150},
    ]
    small_hist = base_hist + [
        {"phase": "flop", "seat": 1, "action": "check", "amount": 0},
        {"phase": "flop", "seat": 0, "action": "raise", "amount": 165},
    ]
    overbet_hist = base_hist + [
        {"phase": "flop", "seat": 1, "action": "check", "amount": 0},
        {"phase": "flop", "seat": 0, "action": "raise", "amount": 750},
    ]
    vr_small = build_villain_range(hole, board, small_hist, hero_seat=1)
    vr_over = build_villain_range(hole, board, overbet_hist, hero_seat=1)
    eq_small = exact_river_equity(hole, board, vr_small.combos, vr_small.weights)
    eq_over = exact_river_equity(hole, board, vr_over.combos, vr_over.weights)
    assert eq_over < eq_small


def test_features_detects_draws_and_nut_blockers():
    hole = (encode("As"), encode("Jd"))
    board = tuple(encode(c) for c in ("Ks", "9s", "3s", "2h"))
    feat = extract_features(hole, board, pot=600, eff_stack=4000)
    assert feat.has_flush_draw
    assert feat.has_nut_flush_draw
    assert feat.blocks_nut_flush
    assert feat.draw_outs >= 9


def _make_gs(
    *,
    phase: str,
    hole: list[str],
    board: list[str],
    pot: int,
    stack: int,
    opp_stack: int,
    to_call: int,
    valid: list[str],
    history: list[dict],
    seat: int = 1,
    dealer: int = 0,
    min_raise: int = 0,
    max_raise: int = 0,
) -> GameState:
    return GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "test-v5",
            "round_id": "test-v5-r1",
            "request_id": "req-1",
            "seat": seat,
            "valid_actions": valid,
            "state": {
                "hand_number": 1,
                "phase": phase,
                "board": board,
                "your_hole_cards": hole,
                "pot": pot,
                "your_stack": stack,
                "opponent_stacks": [opp_stack],
                "your_seat": seat,
                "dealer_seat": dealer,
                "to_call": to_call,
                "min_raise": min_raise,
                "max_raise": max_raise,
                "action_history": history,
            },
        },
        your_seat=seat,
        dealer_seat=dealer,
    )


def test_v5_folds_second_pair_vs_three_street_overbets():
    bot = SleightOfHandBot(seed=7, engine_v5=True)
    hist = [
        {"phase": "preflop", "seat": 0, "action": "post_small_blind", "amount": 50},
        {"phase": "preflop", "seat": 1, "action": "post_big_blind", "amount": 100},
        {"phase": "preflop", "seat": 0, "action": "raise", "amount": 250},
        {"phase": "preflop", "seat": 1, "action": "call", "amount": 150},
        {"phase": "flop", "seat": 1, "action": "check", "amount": 0},
        {"phase": "flop", "seat": 0, "action": "raise", "amount": 500},
        {"phase": "flop", "seat": 1, "action": "call", "amount": 500},
        {"phase": "turn", "seat": 1, "action": "check", "amount": 0},
        {"phase": "turn", "seat": 0, "action": "raise", "amount": 1800},
        {"phase": "turn", "seat": 1, "action": "call", "amount": 1800},
        {"phase": "river", "seat": 1, "action": "check", "amount": 0},
        {"phase": "river", "seat": 0, "action": "raise", "amount": 6000},
    ]
    gs = _make_gs(
        phase="river",
        hole=["Kc", "Td"],
        board=["As", "Ts", "6s", "4h", "2d"],
        pot=11100,
        stack=7450,
        opp_stack=1450,
        to_call=6000,
        valid=["fold", "call", "raise"],
        history=hist,
        min_raise=7450,
        max_raise=7450,
    )
    act = bot.decide(gs)
    assert act.action == "fold"


def test_v5_latency_within_budget():
    bot = SleightOfHandBot(seed=11, engine_v5=True)
    hist = [
        {"phase": "preflop", "seat": 0, "action": "post_small_blind", "amount": 50},
        {"phase": "preflop", "seat": 1, "action": "post_big_blind", "amount": 100},
        {"phase": "preflop", "seat": 0, "action": "raise", "amount": 250},
        {"phase": "preflop", "seat": 1, "action": "call", "amount": 150},
        {"phase": "flop", "seat": 1, "action": "check", "amount": 0},
    ]
    gs = _make_gs(
        phase="flop",
        hole=["As", "Qd"],
        board=["Kh", "7c", "2d"],
        pot=500,
        stack=9750,
        opp_stack=9750,
        to_call=0,
        valid=["check", "raise"],
        history=hist,
        seat=0,
        dealer=0,
        min_raise=100,
        max_raise=9750,
    )
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        bot.decide(gs)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert sum(times) / len(times) < 80.0


def test_archetype_posterior_identifies_station_maniac_and_gto():
    station_counts = {
        "fold_flop": Counts(1, 10),
        "fold_turn": Counts(1, 8),
        "flop_bet": Counts(2, 10),
        "pf_raise": Counts(0, 10),
        "btn_limp": Counts(4, 10),
    }
    w_st = compute_archetype_posterior(station_counts)
    assert ARCHETYPE_NAMES[w_st.index(max(w_st))] == "station"

    maniac_counts = {
        "btn_open": Counts(9, 10),
        "flop_bet": Counts(9, 10),
        "turn_bet": Counts(7, 9),
        "pf_raise": Counts(5, 12),
        "bet_overbet": Counts(5, 10),
    }
    w_mn = compute_archetype_posterior(maniac_counts)
    assert ARCHETYPE_NAMES[w_mn.index(max(w_mn))] == "maniac"

    gto_counts = {
        "btn_open": Counts(8, 10),
        "flop_bet": Counts(6, 10),
        "fold_flop": Counts(4, 10),
        "pf_raise": Counts(1, 8),
    }
    w_gto = compute_archetype_posterior(gto_counts)
    assert ARCHETYPE_NAMES[w_gto.index(max(w_gto))] == "gto"


def test_ror_gamma_zero_vs_gto_and_short_stack():
    gto_opp = OpponentProfile(
        btn_open=0.75,
        btn_limp=0.10,
        bb_iso=0.35,
        bb_3bet=0.16,
        bb_fold_open=0.32,
        btn_fold_3bet=0.45,
        flop_bet=0.56,
        turn_bet=0.48,
        river_bet=0.38,
        fold_any=0.41,
        fold_flop=0.40,
        fold_turn=0.42,
        fold_river=0.43,
        pf_raise=0.13,
        pf_donk=0.06,
        bet_small=0.30,
        bet_overbet=0.16,
        hands_observed=30,
        archetype_weights=(0.85, 0.03, 0.03, 0.03, 0.03, 0.03),
    )
    assert _ror_gamma(gto_opp, 2000, 2000, 2000, 20) == 0.0

    weak_opp = OpponentProfile(
        btn_open=0.60,
        btn_limp=0.28,
        bb_iso=0.20,
        bb_3bet=0.06,
        bb_fold_open=0.14,
        btn_fold_3bet=0.30,
        flop_bet=0.30,
        turn_bet=0.24,
        river_bet=0.20,
        fold_any=0.15,
        fold_flop=0.14,
        fold_turn=0.16,
        fold_river=0.20,
        pf_raise=0.05,
        pf_donk=0.06,
        bet_small=0.40,
        bet_overbet=0.06,
        hands_observed=20,
        archetype_weights=(0.05, 0.85, 0.02, 0.02, 0.03, 0.03),
    )
    assert _ror_gamma(weak_opp, 2000, 2000, 2000, 20) == 0.0
    assert _ror_gamma(weak_opp, 2600, 1400, 1400, 20) > 0.10
    assert _ror_gamma(weak_opp, 600, 300, 300, 20) == 0.0
