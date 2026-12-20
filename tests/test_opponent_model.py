"""Unit and lifecycle tests for the continuous Bayesian OpponentModel."""

from __future__ import annotations

import random

import pytest
from chipzen import GameState

from bots.chipzen.bot import SleightOfHandBot
from sleight_of_hand.experiments.platforms.local import build_soh
from sleight_of_hand.experiments.platforms.local_table import Hand, full_deck
from sleight_of_hand.holdem.agent import HoldemAgent
from sleight_of_hand.holdem.opponent_model import (
    ALL_TENDENCIES,
    DEFAULT_PRIORS,
    POSTFLOP_TENDENCIES,
    BetaPosterior,
    OpponentModel,
    TendencyPrior,
    adjust_deep_shove_width,
    adjust_postflop_params,
    compute_strategy,
    extract_postflop_actions,
    is_oop_donk,
    is_oop_flop_donk,
    postflop_raise_amount,
)
from sleight_of_hand.holdem.profiles import Counts
from sleight_of_hand.holdem.ranges import RangeConfig, diagnose_range, equity_vs_range
from sleight_of_hand.policy.heuristic import PolicyParams

LOCAL_CONFIG = {
    "small_blind": 50,
    "big_blind": 100,
    "starting_stack": 10000,
    "stack_mode": "reset",
    "pot_convention": "committed",
    "to_call_convention": "owed",
    "cap_bets_to_effective": False,
    "accounting_observer": False,
}


def _hand_result(history: list[dict], *, showdown: list | None = None) -> dict:
    return {
        "hand_number": 1,
        "action_history": history,
        "showdown": [] if showdown is None else showdown,
        "board": ["Ah", "Kd", "7c"],
    }


def _start(stacks=(10000, 10000), **extra) -> dict:
    return {"stacks": list(stacks), **extra}


def _posteriors(**overrides: Counts) -> dict[str, BetaPosterior]:
    return {
        name: BetaPosterior(DEFAULT_PRIORS[name], overrides.get(name, Counts()))
        for name in ALL_TENDENCIES
    }


def test_extract_postflop_actions_counts_bets_checks_and_facing_responses():
    history = [
        {"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
        {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"},
        {"seat": 0, "action": "call", "amount": 50, "phase": "preflop"},
        {"seat": 1, "action": "check", "amount": 0, "phase": "preflop"},
        # Flop: villain (seat 1) checks, hero (seat 0) bets, villain calls
        {"seat": 1, "action": "check", "amount": 0, "phase": "flop"},
        {"seat": 0, "action": "raise", "amount": 200, "phase": "flop"},
        {"seat": 1, "action": "call", "amount": 200, "phase": "flop"},
        # Turn: villain bets, hero raises, villain folds
        {"seat": 1, "action": "raise", "amount": 300, "phase": "turn"},
        {"seat": 0, "action": "raise", "amount": 900, "phase": "turn"},
        {"seat": 1, "action": "fold", "amount": 0, "phase": "turn"},
    ]
    counts = dict(extract_postflop_actions(_start(), _hand_result(history), hero=0))
    assert counts["pf_bet"] == Counts(1, 2)
    assert counts["pf_check"] == Counts(1, 2)
    assert counts["pf_call_bet"] == Counts(1, 2)
    assert counts["pf_fold_to_bet"] == Counts(1, 2)
    assert counts["pf_raise_bet"] == Counts(0, 2)


def test_extract_postflop_actions_ignores_showdown_cards():
    history = [
        {"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
        {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"},
        {"seat": 0, "action": "call", "amount": 50, "phase": "preflop"},
        {"seat": 1, "action": "check", "amount": 0, "phase": "preflop"},
        {"seat": 1, "action": "raise", "amount": 200, "phase": "flop"},
        {"seat": 0, "action": "call", "amount": 200, "phase": "flop"},
    ]
    without_sd = extract_postflop_actions(_start(), _hand_result(history), hero=0)
    with_sd = extract_postflop_actions(
        _start(),
        _hand_result(
            history,
            showdown=[{"seat": 1, "hole_cards": ["As", "Ad"], "rank": [1, 14]}],
        ),
        hero=0,
    )
    assert without_sd == with_sd


@pytest.mark.parametrize(
    "start, result, hero",
    [
        (_start(is_timeout=True), _hand_result([]), 0),
        (_start(stacks=[10000, 10000, 10000]), _hand_result([]), 0),
        (_start(), _hand_result([]), 2),
        (
            _start(),
            _hand_result(
                [
                    {
                        "seat": 0,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "flop",
                    },
                    {
                        "seat": 1,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                ]
            ),
            0,
        ),
    ],
)
def test_extract_postflop_actions_fails_closed(start, result, hero):
    assert extract_postflop_actions(start, result, hero) is None


def test_beta_posterior_shrinkage_and_bounds():
    prior = TendencyPrior(0.45, 10.0)
    empty = BetaPosterior(prior, Counts(0, 0))
    assert empty.mean == pytest.approx(0.45)
    assert empty.confidence == 0.0

    small = BetaPosterior(prior, Counts(10, 10))
    large = BetaPosterior(prior, Counts(100, 100))
    assert empty.mean < small.mean < large.mean < 1.0
    assert small.confidence == pytest.approx(0.5)
    assert large.confidence > 0.9


def test_strategy_adapts_monotonically_to_unseen_archetypes():
    baseline = compute_strategy(_posteriors())

    # Postflop nit: folds heavily to bets, rarely bets first
    nit = compute_strategy(
        _posteriors(
            pf_bet=Counts(5, 40),
            pf_check=Counts(35, 40),
            pf_fold_to_bet=Counts(34, 40),
            pf_call_bet=Counts(5, 40),
            pf_raise_bet=Counts(1, 40),
        )
    )
    assert nit.params.bluff_freq > baseline.params.bluff_freq
    assert nit.params.call_threshold > baseline.params.call_threshold
    assert nit.range_config.bet_top < baseline.range_config.bet_top
    assert nit.range_config.bluff_floor <= baseline.range_config.bluff_floor

    # Postflop maniac: bets and raises relentlessly
    maniac = compute_strategy(
        _posteriors(
            pf_bet=Counts(36, 40),
            pf_check=Counts(4, 40),
            pf_fold_to_bet=Counts(4, 40),
            pf_call_bet=Counts(16, 40),
            pf_raise_bet=Counts(20, 40),
        )
    )
    assert maniac.range_config.bet_top > baseline.range_config.bet_top
    assert maniac.range_config.raise_top > baseline.range_config.raise_top
    assert maniac.range_config.bluff_floor > baseline.range_config.bluff_floor
    assert maniac.params.call_threshold < baseline.params.call_threshold

    # Postflop calling station: never folds, rarely raises
    station = compute_strategy(
        _posteriors(
            pf_fold_to_bet=Counts(1, 40),
            pf_call_bet=Counts(38, 40),
            pf_raise_bet=Counts(1, 40),
        )
    )
    assert station.params.bluff_freq == pytest.approx(0.0)
    assert station.params.value_bet_threshold < baseline.params.value_bet_threshold
    assert station.params.aggression > baseline.params.aggression

    for strat in (baseline, nit, maniac, station):
        assert strat.params.value_bet_threshold >= strat.params.call_threshold + 0.05


def test_opponent_model_lifecycle_isolation_and_deduplication():
    model = OpponentModel()
    model.notify("match_start", {"match_id": "m1"}, hero=0)
    history = [
        {"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
        {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"},
        {"seat": 0, "action": "call", "amount": 50, "phase": "preflop"},
        {"seat": 1, "action": "check", "amount": 0, "phase": "preflop"},
        {"seat": 1, "action": "raise", "amount": 200, "phase": "flop"},
        {"seat": 0, "action": "fold", "amount": 0, "phase": "flop"},
    ]
    model.notify(
        "round_start",
        {"match_id": "m1", "round_id": "r1", "state": _start()},
        hero=0,
    )
    model.notify(
        "round_result",
        {"match_id": "m1", "round_id": "r1", "result": _hand_result(history)},
        hero=0,
    )
    # Duplicate round_result must not double-count
    model.notify(
        "round_result",
        {"match_id": "m1", "round_id": "r1", "result": _hand_result(history)},
        hero=0,
    )
    assert model.accepted_hands == 1
    assert model.postflop_counts["pf_bet"] == Counts(1, 1)

    # New match resets counts completely
    model.notify("match_start", {"match_id": "m2"}, hero=0)
    assert model.accepted_hands == 0
    assert model.postflop_counts == {}
    assert all(
        name in model.snapshot()["strategy"]["posteriors"]
        for name in POSTFLOP_TENDENCIES
    )


def test_holdem_agent_flag_validation_and_bot_integration():
    with pytest.raises(ValueError, match="cannot be combined"):
        HoldemAgent(random.Random(1), opponent_model=True, specialist_selector=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        HoldemAgent(random.Random(1), opponent_model=True, range_equity=True)

    bot = build_soh({"opponent_model": True}, seed=7)
    assert isinstance(bot, SleightOfHandBot)
    assert bot.opponent_model is True
    assert bot.opponent_model_state is not None

    bot.on_match_start(
        {
            "match_id": "m-int",
            "seats": [
                {"seat": 0, "participant_id": "p0", "is_self": True},
                {"seat": 1, "participant_id": "p1", "is_self": False},
            ],
        }
    )
    cards = full_deck()
    random.Random(9).shuffle(cards)
    hand = Hand(1, 0, [10000, 10000], cards, LOCAL_CONFIG, "r1")
    bot.on_round_start(
        {
            "match_id": "m-int",
            "round_id": "r1",
            "state": {"hand_number": 1, "dealer_seat": 0, "stacks": [10000, 10000]},
        }
    )
    legal = hand.legal(0)
    gs = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m-int",
            "round_id": "r1",
            "request_id": "r1-a0",
            "seat": 0,
            "valid_actions": list(legal["valid_actions"]),
            "state": {
                "hand_number": 1,
                "phase": hand.phase,
                "board": [],
                "your_hole_cards": list(hand.holes[0]),
                "pot": hand.pot(),
                "your_stack": hand.stack[0],
                "opponent_stacks": [hand.stack[1]],
                "your_seat": 0,
                "dealer_seat": 0,
                "to_call": legal["to_call"],
                "min_raise": legal["min_raise"],
                "max_raise": legal["max_raise"],
                "action_history": [dict(e) for e in hand.history],
            },
        },
        your_seat=0,
        dealer_seat=0,
    )
    decision = bot.decide(gs)
    assert decision.action in legal["valid_actions"]


def test_oop_flop_donk_restraint_only_triggers_for_preflop_caller():
    base = PolicyParams(0.52, 0.34, 0.12, 0.85, 16.0)
    donk_state = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a4",
            "seat": 1,
            "valid_actions": ["check", "raise"],
            "state": {
                "hand_number": 1,
                "phase": "flop",
                "board": ["Ah", "7d", "2c"],
                "your_hole_cards": ["Kd", "7s"],
                "pot": 500,
                "your_stack": 9750,
                "opponent_stacks": [9750],
                "your_seat": 1,
                "dealer_seat": 0,
                "to_call": 0,
                "min_raise": 100,
                "max_raise": 9750,
                "action_history": [
                    {
                        "seat": 0,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "preflop",
                    },
                    {
                        "seat": 1,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                    {"seat": 0, "action": "raise", "amount": 250, "phase": "preflop"},
                    {"seat": 1, "action": "call", "amount": 150, "phase": "preflop"},
                ],
            },
        },
        your_seat=1,
        dealer_seat=0,
    )
    assert is_oop_flop_donk(donk_state) is True
    restrained = adjust_postflop_params(donk_state, base)
    assert restrained.value_bet_threshold == pytest.approx(0.70)
    assert restrained.bluff_freq == pytest.approx(0.03)

    # Not a donk when hero was the preflop aggressor
    aggressor_state = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r2",
            "request_id": "r2-a5",
            "seat": 1,
            "valid_actions": ["check", "raise"],
            "state": {
                "hand_number": 2,
                "phase": "flop",
                "board": ["Ah", "7d", "2c"],
                "your_hole_cards": ["Kd", "7s"],
                "pot": 1500,
                "your_stack": 9250,
                "opponent_stacks": [9250],
                "your_seat": 1,
                "dealer_seat": 0,
                "to_call": 0,
                "min_raise": 100,
                "max_raise": 9250,
                "action_history": [
                    {
                        "seat": 0,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "preflop",
                    },
                    {
                        "seat": 1,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                    {"seat": 0, "action": "raise", "amount": 250, "phase": "preflop"},
                    {"seat": 1, "action": "raise", "amount": 750, "phase": "preflop"},
                    {"seat": 0, "action": "call", "amount": 500, "phase": "preflop"},
                ],
            },
        },
        your_seat=1,
        dealer_seat=0,
    )
    assert is_oop_flop_donk(aggressor_state) is False
    assert adjust_postflop_params(aggressor_state, base) == base


def test_barrel_floor_boost_softens_second_barrel_narrowing():
    turn_state = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a8",
            "seat": 1,
            "valid_actions": ["fold", "call", "raise"],
            "state": {
                "hand_number": 1,
                "phase": "turn",
                "board": ["Ah", "9d", "4c", "2s"],
                "your_hole_cards": ["Kh", "9s"],
                "pot": 1700,
                "your_stack": 8500,
                "opponent_stacks": [7900],
                "your_seat": 1,
                "dealer_seat": 0,
                "to_call": 600,
                "min_raise": 1200,
                "max_raise": 8500,
                "action_history": [
                    {
                        "seat": 0,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "preflop",
                    },
                    {
                        "seat": 1,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                    {"seat": 0, "action": "raise", "amount": 250, "phase": "preflop"},
                    {"seat": 1, "action": "call", "amount": 150, "phase": "preflop"},
                    {"seat": 1, "action": "check", "amount": 0, "phase": "flop"},
                    {"seat": 0, "action": "raise", "amount": 300, "phase": "flop"},
                    {"seat": 1, "action": "call", "amount": 300, "phase": "flop"},
                    {"seat": 1, "action": "check", "amount": 0, "phase": "turn"},
                    {"seat": 0, "action": "raise", "amount": 600, "phase": "turn"},
                ],
            },
        },
        your_seat=1,
        dealer_seat=0,
    )
    strict, _ = diagnose_range(turn_state, config=RangeConfig(barrel_floor_boost=0.0))
    boosted, _ = diagnose_range(turn_state, config=RangeConfig(barrel_floor_boost=0.18))
    assert strict is not None and boosted is not None
    # Boosted second barrel keeps strictly more mass on weaker bluff combos
    assert min(boosted.weights) > min(strict.weights)
    assert len(boosted.tempered) == 1
    assert boosted.tempered[0][0] == "turn"
    assert boosted.tempered[0][1] == pytest.approx(0.33)


def test_call_narrowing_reduces_weak_flush_equity_after_two_calls():
    river_state = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a10",
            "seat": 0,
            "valid_actions": ["check", "raise"],
            "state": {
                "hand_number": 1,
                "phase": "river",
                "board": ["9c", "6c", "4c", "2c", "3d"],
                "your_hole_cards": ["As", "3c"],
                "pot": 6572,
                "your_stack": 6714,
                "opponent_stacks": [6714],
                "your_seat": 0,
                "dealer_seat": 1,
                "to_call": 0,
                "min_raise": 100,
                "max_raise": 6714,
                "action_history": [
                    {
                        "seat": 1,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "preflop",
                    },
                    {
                        "seat": 0,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                    {"seat": 1, "action": "call", "amount": 50, "phase": "preflop"},
                    {"seat": 0, "action": "raise", "amount": 400, "phase": "preflop"},
                    {"seat": 1, "action": "call", "amount": 300, "phase": "preflop"},
                    {"seat": 0, "action": "raise", "amount": 780, "phase": "flop"},
                    {"seat": 1, "action": "call", "amount": 780, "phase": "flop"},
                    {"seat": 0, "action": "raise", "amount": 2106, "phase": "turn"},
                    {"seat": 1, "action": "call", "amount": 2106, "phase": "turn"},
                ],
            },
        },
        your_seat=0,
        dealer_seat=1,
    )
    unfiltered, _ = diagnose_range(river_state, config=RangeConfig(call_top=100.0))
    filtered, _ = diagnose_range(
        river_state, config=RangeConfig(call_top=70.0, call_floor=0.20)
    )
    assert unfiltered is not None and filtered is not None
    eq_unfiltered = equity_vs_range(
        ["As", "3c"],
        ["9c", "6c", "4c", "2c", "3d"],
        unfiltered,
        random.Random(7),
        samples=256,
    )
    eq_filtered = equity_vs_range(
        ["As", "3c"],
        ["9c", "6c", "4c", "2c", "3d"],
        filtered,
        random.Random(7),
        samples=256,
    )
    # Two calls on a 4-club board concentrate villain on higher clubs
    assert eq_filtered < eq_unfiltered - 0.10


def test_postflop_raise_amount_avoids_overbet_leads_and_oversized_raises():
    params = PolicyParams(0.55, 0.35, 0.15, 0.85, 16.0)
    flop_lead = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a4",
            "seat": 0,
            "valid_actions": ["check", "raise"],
            "state": {
                "hand_number": 1,
                "phase": "flop",
                "board": ["Ah", "Qs", "7s"],
                "your_hole_cards": ["Qd", "Js"],
                "pot": 600,
                "your_stack": 9700,
                "opponent_stacks": [9700],
                "your_seat": 0,
                "dealer_seat": 1,
                "to_call": 0,
                "min_raise": 100,
                "max_raise": 9700,
                "action_history": [],
            },
        },
        your_seat=0,
        dealer_seat=1,
    )
    medium_bet = postflop_raise_amount(flop_lead, 0.65, params)
    nutted_bet = postflop_raise_amount(flop_lead, 0.90, params)
    bluff_bet = postflop_raise_amount(flop_lead, 0.25, params)
    assert bluff_bet < medium_bet < nutted_bet <= 500
    assert medium_bet == round(600 * 0.55 * (0.85 + 0.30 * 0.85))

    facing_bet = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a5",
            "seat": 0,
            "valid_actions": ["fold", "call", "raise"],
            "state": {
                "hand_number": 1,
                "phase": "flop",
                "board": ["7h", "9c", "5s"],
                "your_hole_cards": ["7c", "5d"],
                "pot": 300,
                "your_stack": 9900,
                "opponent_stacks": [9800],
                "your_seat": 0,
                "dealer_seat": 1,
                "to_call": 100,
                "min_raise": 200,
                "max_raise": 9900,
                "action_history": [],
            },
        },
        your_seat=0,
        dealer_seat=1,
    )
    std_raise = postflop_raise_amount(facing_bet, 0.72, params)
    nut_raise = postflop_raise_amount(facing_bet, 0.92, params)
    assert std_raise == 360
    assert nut_raise == 460


def test_oop_donk_restraint_covers_turn_and_river_into_prior_aggressor():
    base = PolicyParams(0.52, 0.34, 0.12, 0.85, 16.0)
    turn_donk = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a8",
            "seat": 0,
            "valid_actions": ["check", "raise"],
            "state": {
                "hand_number": 2,
                "phase": "turn",
                "board": ["8s", "Qc", "6d", "3d"],
                "your_hole_cards": ["8h", "3h"],
                "pot": 1456,
                "your_stack": 9772,
                "opponent_stacks": [8772],
                "your_seat": 0,
                "dealer_seat": 1,
                "to_call": 0,
                "min_raise": 100,
                "max_raise": 9772,
                "action_history": [
                    {
                        "seat": 1,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "preflop",
                    },
                    {
                        "seat": 0,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                    {"seat": 1, "action": "call", "amount": 50, "phase": "preflop"},
                    {"seat": 0, "action": "check", "amount": 0, "phase": "preflop"},
                    {"seat": 0, "action": "raise", "amount": 264, "phase": "flop"},
                    {"seat": 1, "action": "raise", "amount": 628, "phase": "flop"},
                    {"seat": 0, "action": "call", "amount": 364, "phase": "flop"},
                ],
            },
        },
        your_seat=0,
        dealer_seat=1,
    )
    assert is_oop_donk(turn_donk) is True
    assert is_oop_flop_donk(turn_donk) is False
    restrained = adjust_postflop_params(turn_donk, base)
    assert restrained.value_bet_threshold >= 0.86
    assert restrained.bluff_freq == pytest.approx(0.0)


def test_facing_postflop_raise_requires_near_nutted_equity_to_3bet():
    base = PolicyParams(0.55, 0.35, 0.15, 0.85, 16.0)
    facing_raise = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a10",
            "seat": 0,
            "valid_actions": ["fold", "call", "raise"],
            "state": {
                "hand_number": 2,
                "phase": "turn",
                "board": ["8s", "Qc", "6d", "3d"],
                "your_hole_cards": ["8h", "3h"],
                "pot": 6075,
                "your_stack": 8475,
                "opponent_stacks": [5450],
                "your_seat": 0,
                "dealer_seat": 1,
                "to_call": 2025,
                "min_raise": 5347,
                "max_raise": 9772,
                "action_history": [
                    {"seat": 0, "action": "raise", "amount": 1297, "phase": "turn"},
                    {"seat": 1, "action": "raise", "amount": 3322, "phase": "turn"},
                ],
            },
        },
        your_seat=0,
        dealer_seat=1,
    )
    adjusted = adjust_postflop_params(facing_raise, base)
    assert adjusted.value_bet_threshold >= 0.86
    assert adjusted.aggression <= 0.65
    assert adjusted.call_threshold > base.call_threshold


def test_facing_single_postflop_bet_restrains_raise_without_tightening_call():
    base = PolicyParams(0.52, 0.34, 0.12, 0.85, 16.0)
    flop_bet = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a5",
            "seat": 1,
            "valid_actions": ["fold", "call", "raise"],
            "state": {
                "hand_number": 30,
                "phase": "flop",
                "board": ["2h", "Kc", "Qd"],
                "your_hole_cards": ["6c", "Qc"],
                "pot": 1335,
                "your_stack": 8900,
                "opponent_stacks": [8315],
                "your_seat": 1,
                "dealer_seat": 1,
                "to_call": 585,
                "min_raise": 1170,
                "max_raise": 8900,
                "action_history": [
                    {"seat": 0, "action": "raise", "amount": 585, "phase": "flop"},
                ],
            },
        },
        your_seat=1,
        dealer_seat=1,
    )
    adjusted = adjust_postflop_params(flop_bet, base)
    assert adjusted.value_bet_threshold >= 0.74
    assert adjusted.call_threshold == pytest.approx(base.call_threshold)

    river_bet = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-a9",
            "seat": 1,
            "valid_actions": ["fold", "call", "raise"],
            "state": {
                "hand_number": 14,
                "phase": "river",
                "board": ["Kh", "Th", "2s", "Jh", "Ah"],
                "your_hole_cards": ["Tc", "5h"],
                "pot": 742,
                "your_stack": 3200,
                "opponent_stacks": [6000],
                "your_seat": 1,
                "dealer_seat": 1,
                "to_call": 292,
                "min_raise": 584,
                "max_raise": 3200,
                "action_history": [
                    {"seat": 0, "action": "raise", "amount": 292, "phase": "river"},
                ],
            },
        },
        your_seat=1,
        dealer_seat=1,
    )
    river_adj = adjust_postflop_params(river_bet, base)
    assert river_adj.value_bet_threshold >= 0.80
    assert river_adj.call_threshold == pytest.approx(base.call_threshold)


def test_raise_floor_tightens_villain_river_raise_range():
    river_raise = GameState.from_turn_request(
        {
            "type": "turn_request",
            "match_id": "m1",
            "round_id": "r1",
            "request_id": "r1-r9",
            "seat": 0,
            "valid_actions": ["fold", "call"],
            "state": {
                "hand_number": 15,
                "phase": "river",
                "board": ["6s", "4c", "Th", "2c", "4h"],
                "your_hole_cards": ["9h", "Ts"],
                "pot": 12000,
                "your_stack": 5023,
                "opponent_stacks": [0],
                "your_seat": 0,
                "dealer_seat": 1,
                "to_call": 5023,
                "min_raise": 0,
                "max_raise": 0,
                "action_history": [
                    {
                        "seat": 1,
                        "action": "post_small_blind",
                        "amount": 50,
                        "phase": "preflop",
                    },
                    {
                        "seat": 0,
                        "action": "post_big_blind",
                        "amount": 100,
                        "phase": "preflop",
                    },
                    {"seat": 1, "action": "raise", "amount": 210, "phase": "preflop"},
                    {"seat": 0, "action": "call", "amount": 110, "phase": "preflop"},
                    {"seat": 0, "action": "raise", "amount": 318, "phase": "flop"},
                    {"seat": 1, "action": "call", "amount": 318, "phase": "flop"},
                    {"seat": 0, "action": "raise", "amount": 874, "phase": "turn"},
                    {"seat": 1, "action": "call", "amount": 874, "phase": "turn"},
                    {"seat": 0, "action": "raise", "amount": 2744, "phase": "river"},
                    {"seat": 1, "action": "raise", "amount": 9329, "phase": "river"},
                ],
            },
        },
        your_seat=0,
        dealer_seat=1,
    )
    loose, _ = diagnose_range(river_raise, config=RangeConfig(bluff_floor=0.40))
    tight, _ = diagnose_range(
        river_raise, config=RangeConfig(bluff_floor=0.40, raise_floor=0.10)
    )
    board = [str(c) for c in river_raise.board]
    eq_loose = equity_vs_range(["9h", "Ts"], board, loose, random.Random(7), 200)
    eq_tight = equity_vs_range(["9h", "Ts"], board, tight, random.Random(7), 200)
    assert eq_tight < eq_loose


def test_deep_reshove_width_caps_4bet_jam_unless_shove_maniac():
    from types import SimpleNamespace

    from sleight_of_hand.holdem.preflop import Facing

    deep = SimpleNamespace(
        facing=Facing.SHOVE, hero_acted=True, effective_stack_bb=65.8
    )
    assert (
        adjust_deep_shove_width(deep, 15.0, {"shoves": 0, "adaptive_width": 15.0})
        == 7.5
    )
    assert (
        adjust_deep_shove_width(deep, 25.0, {"shoves": 4, "adaptive_width": 25.0})
        == 25.0
    )
    mid = SimpleNamespace(facing=Facing.SHOVE, hero_acted=True, effective_stack_bb=42.0)
    assert adjust_deep_shove_width(mid, 15.0, None) == 10.0
    short = SimpleNamespace(
        facing=Facing.SHOVE, hero_acted=True, effective_stack_bb=14.0
    )
    assert adjust_deep_shove_width(short, 28.0, None) == 28.0
    open_shove = SimpleNamespace(
        facing=Facing.SHOVE, hero_acted=False, effective_stack_bb=65.8
    )
    assert adjust_deep_shove_width(open_shove, 25.0, None) == 25.0
