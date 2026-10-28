"""Range-aware postflop equity: default-off, bounded villain-range narrowing."""

import ast
import random
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from sleight_of_hand.experiments.platforms import local
from sleight_of_hand.holdem import agent as agent_module
from sleight_of_hand.holdem import ranges
from sleight_of_hand.holdem.agent import HoldemAgent
from sleight_of_hand.holdem.equity import encode, rank_hand
from sleight_of_hand.holdem.preflop import DEFAULT_PREFLOP
from sleight_of_hand.holdem.ranges import (
    BET,
    RAISE,
    RangeConfig,
    RangeEstimator,
    diagnose_range,
    equity_vs_range,
    narrow,
    preflop_width,
    street_aggression,
)
from tests.test_experiment_local_platform import play
from tests.test_experiment_spec import make
from sleight_of_hand.experiments.model import OpponentRef
from sleight_of_hand.experiments.spec import StoppingRule

ROOT = Path(__file__).resolve().parents[1]
HERO, VILLAIN = 1, 0  # villain is the button and posts the small blind


def entry(seat, action, amount=0, phase="preflop"):
    return {"seat": seat, "action": action, "amount": amount, "phase": phase}


BLINDS = [entry(VILLAIN, "post_small_blind", 50), entry(HERO, "post_big_blind", 100)]
OPEN_CALLED = BLINDS + [entry(VILLAIN, "raise", 250), entry(HERO, "call", 150)]
LIMP_CHECKED = BLINDS + [entry(VILLAIN, "call", 50), entry(HERO, "check")]


def state(hole, board, history, **changes):
    phase = {3: "flop", 4: "turn", 5: "river"}.get(len(board), "preflop")
    values = {
        "phase": phase,
        "hole_cards": list(hole),
        "board": list(board),
        "pot": 500,
        "your_stack": 9750,
        "opponent_stacks": [9750],
        "your_seat": HERO,
        "to_call": 0,
        "min_raise": 100,
        "max_raise": 9750,
        "valid_actions": ["check", "raise"],
        "action_history": list(history),
        "hand_number": 1,
        "round_id": "r1",
    }
    values.update(changes)
    return SimpleNamespace(**values)


def facing(hole, board, history, bet=300):
    return state(
        hole, board, history, to_call=bet, valid_actions=["fold", "call", "raise"]
    )


FLOP = ["Kd", "9s", "4h"]
TURN = FLOP + ["2c"]
RIVER = TURN + ["7d"]
FLOP_BET = OPEN_CALLED + [
    entry(HERO, "check", 0, "flop"),
    entry(VILLAIN, "raise", 300, "flop"),
]


def exact_equity(hole, board, villain):
    """River equity against the weighted range, without sampling."""
    ours = rank_hand([encode(c) for c in hole + board])
    public = [encode(c) for c in board]
    total = share = 0.0
    for combo, weight in zip(villain.combos, villain.weights):
        theirs = rank_hand([*combo, *public])
        total += weight
        share += weight * (1.0 if ours > theirs else 0.5 if ours == theirs else 0.0)
    return share / total


def built(s):
    villain, reason = diagnose_range(s)
    assert reason == "ok"
    return villain


# --- preflop width from the villain's line ------------------------------------


@pytest.mark.parametrize(
    "history, width",
    [
        (OPEN_CALLED, DEFAULT_PREFLOP.open_width),
        (LIMP_CHECKED, 100.0),
        (
            [entry(HERO, "post_small_blind", 50), entry(VILLAIN, "post_big_blind", 100)]
            + [
                entry(HERO, "call", 50),
                entry(VILLAIN, "raise", 400),
                entry(HERO, "call"),
            ],
            DEFAULT_PREFLOP.iso_width,
        ),
        (
            [entry(HERO, "post_small_blind", 50), entry(VILLAIN, "post_big_blind", 100)]
            + [
                entry(HERO, "raise", 250),
                entry(VILLAIN, "raise", 1000),
                entry(HERO, "call"),
            ],
            DEFAULT_PREFLOP.three_bet_width,
        ),
        (
            BLINDS
            + [entry(VILLAIN, "raise", 250), entry(HERO, "raise", 1000)]
            + [entry(VILLAIN, "raise", 2300), entry(HERO, "call")],
            DEFAULT_PREFLOP.four_bet_width,
        ),
        (
            BLINDS
            + [entry(VILLAIN, "raise", 250), entry(HERO, "raise", 1000)]
            + [entry(VILLAIN, "call", 750)],
            DEFAULT_PREFLOP.open_width,
        ),
    ],
    ids=["open", "limp", "iso", "three-bet", "four-bet", "open-then-call"],
)
def test_preflop_width_follows_the_villains_last_raise(history, width):
    assert preflop_width(history, VILLAIN, DEFAULT_PREFLOP) == width


def test_street_aggression_separates_bets_raises_and_passive_streets():
    history = (
        OPEN_CALLED
        + [entry(HERO, "check", 0, "flop"), entry(VILLAIN, "raise", 300, "flop")]
        + [entry(HERO, "call", 300, "flop")]
        + [entry(HERO, "raise", 600, "turn"), entry(VILLAIN, "raise", 1800, "turn")]
        + [entry(HERO, "call", 1200, "turn")]
        + [entry(HERO, "raise", 900, "river"), entry(VILLAIN, "call", 900, "river")]
    )
    assert street_aggression(history, VILLAIN) == (("flop", BET), ("turn", RAISE))


# --- range construction --------------------------------------------------------


def test_full_range_is_every_live_combo_without_card_conflicts():
    villain = built(state(["As", "Ah"], FLOP, LIMP_CHECKED))
    assert len(villain.combos) == 1081  # C(47, 2)
    assert len(set(villain.combos)) == len(villain.combos)
    dead = {encode(c) for c in ["As", "Ah", *FLOP]}
    assert not any(card in dead for combo in villain.combos for card in combo)
    assert set(villain.weights) == {1.0}


@pytest.mark.parametrize("width", [10.0, 30.0, 80.0, 100.0])
def test_preflop_width_keeps_exactly_its_share_of_all_combos(width):
    combos, weights = ranges._preflop_weights(width, set())
    assert len(combos) <= 1326
    assert sum(weights) == pytest.approx(width / 100 * 1326)


def test_card_removal_drops_only_conflicting_combos():
    villain = built(state(["2c", "3d"], FLOP, OPEN_CALLED))
    dead = {encode(c) for c in ["2c", "3d", *FLOP]}
    combos, _ = ranges._preflop_weights(DEFAULT_PREFLOP.open_width, set())
    live = [c for c in combos if not set(c) & dead]
    assert list(villain.combos) == live


@pytest.mark.parametrize("keep", [10.0, 30.0, 50.0, 90.0])
@pytest.mark.parametrize("floor", [0.05, 0.15, 0.5])
def test_narrow_keeps_exactly_the_stated_share_and_never_empties(keep, floor):
    villain = built(state(["As", "Ah"], FLOP, LIMP_CHECKED))
    board = [encode(c) for c in FLOP]
    out = narrow(villain.combos, villain.weights, board, keep, floor)
    total = sum(villain.weights)
    assert sum(out) == pytest.approx(total * (floor + (1 - floor) * keep / 100))
    assert min(out) >= floor * min(villain.weights) > 0


def test_narrow_never_splits_tied_hands():
    villain = built(state(["As", "Ah"], FLOP, LIMP_CHECKED))
    board = [encode(c) for c in FLOP]
    out = narrow(villain.combos, villain.weights, board, 37.0, 0.15)
    factors: dict[tuple, set] = {}
    for combo, before, after in zip(villain.combos, villain.weights, out):
        factors.setdefault(rank_hand([*combo, *board]), set()).add(
            round(after / before, 12)
        )
    assert all(len(f) == 1 for f in factors.values())


def test_narrow_favours_stronger_made_hands():
    villain = built(state(["As", "Ah"], FLOP, LIMP_CHECKED))
    board = [encode(c) for c in FLOP]
    out = narrow(villain.combos, villain.weights, board, 50.0, 0.15)
    by_strength = sorted(
        zip((rank_hand([*c, *board]) for c in villain.combos), out), reverse=True
    )
    weights = [w for _, w in by_strength]
    assert weights == sorted(weights, reverse=True)


# --- equity --------------------------------------------------------------------

RIVER_HISTORIES = {
    "passive": OPEN_CALLED,
    "river bet": OPEN_CALLED
    + [entry(HERO, "check", 0, "river"), entry(VILLAIN, "raise", 400, "river")],
    "bet, bet": OPEN_CALLED
    + [
        entry(HERO, "check", 0, "turn"),
        entry(VILLAIN, "raise", 300, "turn"),
        entry(HERO, "call", 300, "turn"),
    ]
    + [entry(HERO, "check", 0, "river"), entry(VILLAIN, "raise", 400, "river")],
    "bet, raise": OPEN_CALLED
    + [
        entry(HERO, "check", 0, "turn"),
        entry(VILLAIN, "raise", 300, "turn"),
        entry(HERO, "call", 300, "turn"),
    ]
    + [entry(HERO, "raise", 400, "river"), entry(VILLAIN, "raise", 1200, "river")],
}


RIVER_RAISE = OPEN_CALLED + [
    entry(HERO, "raise", 400, "river"),
    entry(VILLAIN, "raise", 1200, "river"),
]
HOLES = [
    ["Ah", "9c"],
    ["Qs", "Qc"],
    ["Kh", "Ts"],
    ["8h", "8c"],
    ["7h", "6h"],
    ["Ac", "Kc"],
]


@pytest.mark.parametrize("hole", HOLES)
@pytest.mark.parametrize("aggressive", [RIVER_HISTORIES["river bet"], RIVER_RAISE])
def test_one_aggressive_action_never_raises_our_equity(hole, aggressive):
    # The reweighting factor never increases with villain strength, so the
    # narrowed range stochastically dominates the passive one.
    passive = exact_equity(hole, RIVER, built(state(hole, RIVER, OPEN_CALLED)))
    narrowed = exact_equity(hole, RIVER, built(state(hole, RIVER, aggressive)))
    assert narrowed <= passive + 1e-12


def test_aggression_lowers_a_marginal_hand_materially():
    hole = ["Ah", "9c"]  # second pair on the river
    values = [
        exact_equity(hole, RIVER, built(state(hole, RIVER, h)))
        for h in RIVER_HISTORIES.values()
    ]
    assert values == sorted(values, reverse=True)
    assert values[0] - values[-1] > 0.2


def test_sampled_equity_matches_exact_on_the_river():
    hole = ["Ah", "9c"]
    villain = built(state(hole, RIVER, RIVER_HISTORIES["bet, bet"]))
    sampled = equity_vs_range(hole, RIVER, villain, random.Random(5), 512)
    assert sampled == pytest.approx(exact_equity(hole, RIVER, villain), abs=0.06)


def test_equity_is_deterministic_for_a_seed():
    villain = built(state(["Ah", "9c"], FLOP, FLOP_BET))
    first = equity_vs_range(["Ah", "9c"], FLOP, villain, random.Random(9), 128)
    second = equity_vs_range(["Ah", "9c"], FLOP, villain, random.Random(9), 128)
    assert first == second


# --- declines ------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"phase": "preflop", "board": []}, "not_postflop"),
        ({"board": ["Kd", "9s"]}, "not_postflop"),
        ({"opponent_stacks": [9750, 9750]}, "not_heads_up"),
        ({"hole_cards": ["Kd", "2c"]}, "bad_cards"),
        ({"hole_cards": ["Zz", "2c"]}, "unreadable_history"),
        ({"action_history": [{"action": "check"}]}, "unreadable_history"),
        ({"your_seat": 5}, "bad_seats"),
    ],
)
def test_unsupported_states_decline_with_a_named_reason(changes, reason):
    s = state(["Ah", "9c"], FLOP, OPEN_CALLED)
    for key, value in changes.items():
        setattr(s, key, value)
    assert diagnose_range(s) == (None, reason)


def test_range_config_rejects_out_of_bounds_constants():
    for bad in ({"bet_top": 0.0}, {"raise_top": 101.0}, {"bluff_floor": 0.0}):
        with pytest.raises(ValueError):
            RangeConfig(**bad)


# --- the agent -----------------------------------------------------------------

POSTFLOP_STATES = [
    state(["Ah", "9c"], FLOP, OPEN_CALLED),
    facing(["Ah", "9c"], FLOP, FLOP_BET),
    facing(["Qs", "Qc"], RIVER, RIVER_HISTORIES["bet, raise"], bet=800),
    state(["7c", "2d"], TURN, LIMP_CHECKED),
]


def test_flag_must_be_a_strict_bool():
    for bad in (1, "true", None):
        with pytest.raises(ValueError):
            HoldemAgent(random.Random(1), range_equity=bad)


def test_disabled_never_calls_the_range_module(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("range module called while disabled")

    monkeypatch.setattr(agent_module, "equity_vs_range", forbidden)
    monkeypatch.setattr(RangeEstimator, "villain_range", forbidden)
    default = HoldemAgent(random.Random(3), samples=16)
    explicit = HoldemAgent(random.Random(3), samples=16, range_equity=False)
    assert [default.decide(s) for s in POSTFLOP_STATES * 3] == [
        explicit.decide(s) for s in POSTFLOP_STATES * 3
    ]
    assert default.rng.getstate() == explicit.rng.getstate()


def test_enabled_uses_the_range_only_postflop(monkeypatch):
    calls = []
    real = agent_module.equity_vs_range

    def spy(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(agent_module, "equity_vs_range", spy)
    bot = HoldemAgent(random.Random(3), samples=16, range_equity=True)
    for s in POSTFLOP_STATES:
        bot.decide(s)
    assert len(calls) == len(POSTFLOP_STATES)


def test_enabled_declined_state_uses_the_season6_estimate():
    multiway = state(["Ah", "9c"], FLOP, OPEN_CALLED, opponent_stacks=[9750, 9750])
    on = HoldemAgent(random.Random(4), samples=16, range_equity=True)
    off = HoldemAgent(random.Random(4), samples=16)
    assert on.decide(multiway) == off.decide(multiway)
    assert on.rng.getstate() == off.rng.getstate()


@pytest.mark.parametrize("s", POSTFLOP_STATES)
def test_enabled_emits_only_legal_actions(s):
    bot = HoldemAgent(random.Random(8), samples=16, range_equity=True)
    for _ in range(20):
        decision = bot.decide(s)
        assert decision.action in s.valid_actions
        if decision.action == "raise":
            assert s.min_raise <= decision.amount <= s.max_raise


def test_range_folds_more_against_aggression_than_season6():
    s = facing(["Ah", "9c"], RIVER, RIVER_HISTORIES["bet, raise"], bet=800)
    folds = {}
    for enabled in (False, True):
        bot = HoldemAgent(random.Random(11), samples=64, range_equity=enabled)
        folds[enabled] = sum(bot.decide(s).action == "fold" for _ in range(200))
    assert folds[True] > folds[False]


def test_estimator_caches_one_hand_and_stays_bounded():
    estimator = RangeEstimator()
    s = facing(["Ah", "9c"], FLOP, FLOP_BET)
    assert estimator.villain_range(s) is estimator.villain_range(s)
    for i in range(100):
        estimator.villain_range(state(["Ah", "9c"], FLOP, OPEN_CALLED, round_id=str(i)))
        estimator.villain_range(
            facing(["Ah", f"{'23456789T'[i % 9]}c"], FLOP, FLOP_BET)
        )
    assert len(estimator._cache) <= 65


def test_worst_case_river_decision_stays_fast():
    s = facing(["Ah", "9c"], RIVER, RIVER_HISTORIES["bet, raise"], bet=800)
    s.action_history = (
        OPEN_CALLED
        + [entry(HERO, "check", 0, "flop"), entry(VILLAIN, "raise", 300, "flop")]
        + [entry(HERO, "call", 300, "flop")]
        + RIVER_HISTORIES["bet, raise"][len(OPEN_CALLED) :]
    )
    bot = HoldemAgent(random.Random(2), samples=128, range_equity=True)
    started = time.perf_counter()
    bot.decide(s)
    assert time.perf_counter() - started < 1.0  # ~0.07 s locally; CI headroom


# --- research surfaces -----------------------------------------------------------


def test_spec_accepts_only_a_bool_and_absent_means_off():
    assert make(policy_config={"opponent_memory": True, "range_equity": True})
    with pytest.raises(ValueError):
        make(policy_config={"opponent_memory": True, "range_equity": 1})
    base = make()
    assert make(policy_config={"opponent_memory": True}).spec_hash == base.spec_hash


def test_local_adapter_forwards_the_flag():
    bot = local.build_soh({"range_equity": True}, seed=1)
    assert bot.range_equity is True
    assert local.build_soh({}, seed=1).range_equity is False


def test_uploaded_runtime_never_enables_range_equity():
    source = (ROOT / "bots/chipzen/bot.py").read_text()
    main = next(
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    assert "range_equity" not in ast.unparse(main)


def test_range_module_imports_only_pure_dependencies():
    found = set()
    for node in ast.walk(
        ast.parse((ROOT / "sleight_of_hand/holdem/ranges.py").read_text())
    ):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add("." * node.level + (node.module or ""))
    assert found == {
        "__future__",
        "random",
        "bisect",
        "dataclasses",
        "itertools",
        ".equity",
        ".hands",
        ".preflop",
    }


def test_wide_value_bettor_bets_made_hands_and_folds_air():
    rng = random.Random(1)
    seat = local.SCRIPTED["wide_value_bettor"](rng)
    paired = facing(["Kh", "Qc"], FLOP, FLOP_BET)
    air = facing(["7c", "2d"], FLOP, FLOP_BET)
    assert seat.decide(paired).action == "call"
    assert seat.decide(air).action == "fold"
    checked_to = state(["Kh", "Qc"], FLOP, OPEN_CALLED)
    assert seat.decide(checked_to).action == "raise"


def test_wide_value_bettor_plays_reproducible_matches():
    spec = make(
        opponent_cohort=(OpponentRef("local", "script", "wide_value_bettor"),),
        stopping=StoppingRule(1, 1, 1, 30, 30, 1, 1),
    )
    assert play(spec)[1] == play(spec)[1]
