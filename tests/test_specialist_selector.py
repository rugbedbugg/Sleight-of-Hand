"""Public-count routing, lifecycle isolation and default-off policy parity."""

import ast
import copy
import json
import random
import subprocess
import sys
import tarfile
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from bots.chipzen.bot import SleightOfHandBot
from sleight_of_hand.engine.actions import ActionType
from sleight_of_hand.experiments import spec as spec_module
from sleight_of_hand.experiments.platforms.local import build_soh
from sleight_of_hand.experiments.spec import StoppingRule
from sleight_of_hand.holdem import agent as agent_module
from sleight_of_hand.holdem import specialist
from sleight_of_hand.holdem.agent import HoldemAgent
from sleight_of_hand.holdem.memory import OpponentMemory
from sleight_of_hand.holdem.profiles import Counts
from sleight_of_hand.holdem.specialist import (
    CANONICAL,
    FEATURES,
    MAX_BOUNDARIES,
    RANGE_SHARP,
    RANGE_VALUE,
    UNIFORM_VALUE,
    PublicEvidence,
    SpecialistSelector,
    choose,
)
from sleight_of_hand.policy.heuristic import DEFAULT_PARAMS
from tests.test_experiment_local_platform import play
from tests.test_experiment_spec import make
from tests.test_opponent_memory import hand
from tests.test_range_equity import FLOP, OPEN_CALLED, state

ROOT = Path(__file__).resolve().parents[1]
BASE = "754444d3f3af80d94215cfd896f5b6342a352af1"
PATTERNS = {
    "uniform-value": ((5, 6, 5), (5, 6, 5)),
    "range-value": ((12, 0, 4), (2, 9, 5)),
    "range-sharp": ((4, 4, 8), (1, 1, 14)),
    "passive": ((0, 16, 0), (0, 16, 0)),
}


def evidence(button=(5, 6, 5), big=(5, 6, 5), completed=32, eligible=True):
    cells = [Counts(s, sum(button)) for s in button]
    cells += [Counts(s, sum(big)) for s in big]
    return PublicEvidence.from_counts(dict(zip(FEATURES, cells)), completed, eligible)


def controller(kind="range-value", diagnostics=True):
    selector = SpecialistSelector(diagnostics)
    selector.enter("match_start", "m", 0, eligible=True, fresh=True, valid_hu=True)
    selector.start("h33", 33, evidence(*PATTERNS[kind]), accepted=True, processed=False)
    return selector


def policy(selector, **changes):
    args = {"key": "h33", "hand": 33, "hero": 0, "scope": "m", "eligible": True}
    args.update(changes)
    return selector.policy(**args)


def match(scope="m", name="opponent", participant="p-1"):
    return {
        "match_id": scope,
        "seats": [
            {"seat": 0, "is_self": True, "participant_id": "p-0"},
            {
                "seat": 1,
                "is_self": False,
                "participant_id": participant,
                "display_name": name,
            },
        ],
    }


def messages(
    number, position="button", action="open", scope="m", prefix="h", cards=None
):
    if position == "button":
        actions, later = {
            "open": ([(1, "raise", 250), (0, "call", 150)], True),
            "limp": ([(1, "call", 50), (0, "check", 0)], True),
            "fold": ([(1, "fold", 0)], False),
        }[action]
        button = 1
    else:
        actions, later = {
            "raise": ([(0, "raise", 250), (1, "raise", 750), (0, "call", 500)], True),
            "call": ([(0, "raise", 250), (1, "call", 150)], True),
            "fold": ([(0, "raise", 250), (1, "fold", 0)], False),
        }[action]
        button = 0
    start, result = hand(actions, button=button, number=number, postflop=later)
    key = f"{prefix}{number}"
    return (
        {
            "match_id": scope,
            "round_id": key,
            "state": {
                **start,
                "hand_number": number,
                "your_hole_cards": cards or ["As", "Kd"],
            },
        },
        {"match_id": scope, "round_id": key, "result": result},
    )


def prime(
    kind="range-value",
    *,
    diagnostics=True,
    scope="m",
    prefix="h",
    cards=None,
    name="name",
    participant="p-1",
    payoff=False,
):
    bot = SleightOfHandBot(seed=17, samples=8, specialist_selector=True)
    bot.specialist_selector.collect_diagnostics = diagnostics
    bot.on_match_start(match(scope, name, participant))
    number = 0
    for position, counts, labels in (
        ("button", PATTERNS[kind][0], ("open", "limp", "fold")),
        ("big", PATTERNS[kind][1], ("raise", "call", "fold")),
    ):
        for count, action in zip(counts, labels):
            for _ in range(count):
                number += 1
                start, result = messages(number, position, action, scope, prefix, cards)
                if payoff:
                    result["result"].update(
                        stacks=[200, 19800],
                        showdown=[{"seat": 1, "hole_cards": ["2c", "3d"]}],
                    )
                bot.on_round_start(start)
                bot.on_round_result(result)
    assert number == 32 and len(bot.opponent_memory.processed) == 32
    start, _ = messages(33, scope=scope, prefix=prefix, cards=cards)
    bot.on_round_start(start)
    return bot


def postflop(prefix="h", number=33):
    history = [{**e, "seat": 1 - e["seat"]} for e in OPEN_CALLED]
    return state(
        ["Ah", "9c"],
        FLOP,
        history,
        your_seat=0,
        round_id=f"{prefix}{number}",
        hand_number=number,
    )


@pytest.mark.parametrize(
    "button,big,profile",
    [
        ((12, 0, 4), (2, 9, 5), RANGE_VALUE),
        ((10, 2, 4), (4, 4, 8), RANGE_VALUE),
        ((4, 4, 8), (1, 1, 14), RANGE_SHARP),
        ((8, 0, 8), (4, 2, 10), RANGE_SHARP),
        ((0, 16, 0), (0, 16, 0), UNIFORM_VALUE),
        ((0, 14, 2), (2, 14, 0), UNIFORM_VALUE),
        ((0, 14, 2), (0, 14, 2), UNIFORM_VALUE),
        ((2, 2, 12), (2, 12, 2), UNIFORM_VALUE),
        ((8, 8, 0), (8, 0, 8), UNIFORM_VALUE),
        ((9, 0, 7), (4, 4, 8), CANONICAL),
        ((8, 0, 8), (4, 3, 9), CANONICAL),
        ((10, 2, 4), (5, 3, 8), CANONICAL),
        ((8, 0, 8), (5, 1, 10), CANONICAL),
        ((0, 13, 3), (0, 16, 0), CANONICAL),
        ((1, 7, 8), (5, 6, 5), CANONICAL),
    ],
)
def test_inclusive_thresholds_and_abstention_gaps(button, big, profile):
    assert choose(evidence(button, big)).profile is profile


@pytest.mark.parametrize(
    "value,reason",
    [
        (evidence((5, 5, 5), (5, 6, 5), completed=31), "insufficient_hands"),
        (evidence((4, 4, 3), (5, 6, 5)), "insufficient_opportunities"),
        (evidence((5, 6, 5), (4, 4, 3)), "insufficient_opportunities"),
        (evidence(eligible=False), "ineligible"),
    ],
)
def test_minimum_hands_and_each_opportunity_denominator(value, reason):
    assert choose(value).profile is CANONICAL
    assert choose(value).reason == reason


@pytest.mark.parametrize(
    "fault",
    ["mapping", "cell", "family_n", "family_sum", "hands", "eligible", "too_many"],
)
def test_malformed_or_inconsistent_evidence_abstains_without_copying_fields(fault):
    current = dict(zip(FEATURES, evidence().counts))
    hands, eligible = 32, True
    if fault == "mapping":
        current = ["SECRET"]
    elif fault == "cell":
        current["btn_open"] = {"secret": "SECRET"}
    elif fault == "family_n":
        current["btn_open"] = Counts(5, 15)
    elif fault == "family_sum":
        current["btn_open"] = Counts(6, 16)
    elif fault == "hands":
        hands = True
    elif fault == "eligible":
        eligible = 1
    else:
        hands = 10
    value = PublicEvidence.from_counts(current, hands, eligible)
    assert not value.valid and choose(value).profile is CANONICAL
    assert "SECRET" not in json.dumps(value.to_dict())


def test_immutable_whitelist_ignores_names_cards_priors_and_payoffs():
    current = dict(zip(FEATURES, evidence(*PATTERNS["range-value"]).counts))
    expected = PublicEvidence.from_counts(current, 32, True)
    current.update(
        display_name="SECRET", hole_cards=["SECRET"], payoff="SECRET", prior="SECRET"
    )
    actual = PublicEvidence.from_counts(current, 32, True)
    assert actual == expected and choose(actual) == choose(expected)
    assert "SECRET" not in json.dumps(actual.to_dict())
    with pytest.raises(AttributeError):
        actual.completed_hands = 100


def test_multiple_qualifying_modes_fail_closed():
    with patch.object(
        specialist,
        "_qualifying",
        return_value={
            "range-value": specialist.Choice(RANGE_VALUE, "wide_open"),
            "range-sharp": specialist.Choice(RANGE_SHARP, "fold_heavy"),
        },
    ):
        choice = choose(evidence())
    assert choice.profile is CANONICAL and choice.reason == "ambiguous"


def test_library_exactly_matches_the_three_locked_configurations():
    lock = json.loads(
        (
            ROOT / "experiments/specialist-benchmark-v1-confirmation/winner-lock.json"
        ).read_text()
    )
    for profile, opponent in (
        (UNIFORM_VALUE, "random_legal"),
        (RANGE_VALUE, "wide_value_bettor"),
        (RANGE_SHARP, "tag_simple"),
    ):
        expected = lock["complete_selected_policy_configs"][opponent]
        assert asdict(profile.params) == expected["params"]
        assert profile.range_equity == expected["range_equity"]
    source = (ROOT / "sleight_of_hand/holdem/specialist.py").read_text()
    assert all(
        name not in source
        for name in (
            "random_legal",
            "calling_station",
            "tag_simple",
            "wide_value_bettor",
        )
    )


@pytest.mark.parametrize("profile", [UNIFORM_VALUE, RANGE_VALUE, RANGE_SHARP])
def test_selected_parameters_sizing_and_equity_backend_reach_real_decisions(profile):
    bot = prime(profile.name)
    s = postflop()
    with (
        patch.object(agent_module, "sample_action", return_value=ActionType.RAISE),
        patch.object(agent_module, "equity_vs_range", return_value=0.75) as ranged,
        patch("bots.chipzen.bot.estimate_equity", return_value=0.75) as uniform,
        patch.object(
            agent_module,
            "action_probs_from_strength",
            wraps=agent_module.action_probs_from_strength,
        ) as probabilities,
    ):
        action = bot.decide(s)
    assert probabilities.call_args.args[-1] == profile.params
    assert action.amount == agent_module.raise_amount(s, profile.params.aggression)
    assert ranged.call_count == int(profile.range_equity)
    assert uniform.call_count == int(not profile.range_equity)
    assert bot.params == DEFAULT_PARAMS and bot.range_equity is False
    snapshot = bot.specialist_selector.snapshot()
    assert snapshot["history"][-1]["assigned_profile"] == profile.name
    assert snapshot["effective_decisions"] == {profile.name: 1}
    backend = "range" if profile.range_equity else "uniform"
    assert snapshot["successful_equity_evaluations"] == {f"{profile.name}/{backend}": 1}


@pytest.mark.parametrize("kind", ["uniform-value", "range-value", "range-sharp"])
def test_instrumentation_never_changes_actions_amounts_or_rng(kind):
    a, b = prime(kind), prime(kind, diagnostics=False)
    for _ in range(12):
        assert a.decide(postflop()) == b.decide(postflop())
        assert a.rng.getstate() == b.rng.getstate()
    assert a.specialist_selector.snapshot()["history"]
    assert not b.specialist_selector.snapshot()["history"]


def test_boundary_selection_does_not_advance_rng_or_reroute_mid_hand():
    bot = prime()
    before = bot.rng.getstate()
    choice = bot.specialist_selector.snapshot()["history"][-1]
    bot.on_round_start(messages(33)[0])
    assert bot.rng.getstate() == before
    assert bot.specialist_selector.snapshot()["history"][-1] == choice
    bot.opponent_memory.current = dict(
        zip(FEATURES, evidence(*PATTERNS["range-sharp"]).counts)
    )
    with (
        patch("bots.chipzen.bot.estimate_equity", return_value=0.5),
        patch.object(agent_module, "equity_vs_range", return_value=0.5),
    ):
        bot.decide(postflop())
    assert bot.specialist_selector.snapshot()["effective_decisions"] == {
        "range-value": 1
    }


def test_same_scope_reconnect_and_duplicate_callbacks_preserve_assignments():
    bot = prime()
    before = bot.specialist_selector.snapshot()
    bot.on_reconnected(match())
    bot.on_match_start(match())
    with patch.object(
        PublicEvidence,
        "from_counts",
        side_effect=AssertionError("duplicate projection"),
    ):
        bot.on_round_start(messages(33)[0])
    assert bot.specialist_selector.snapshot() == before
    result = messages(33)[1]
    bot.on_round_result(result)
    after = bot.specialist_selector.snapshot()
    bot.on_round_result(result)
    bot.on_round_start(messages(33)[0])
    assert bot.specialist_selector.snapshot() == after


def test_unaccepted_boundaries_never_project_counts():
    bot = prime()
    with patch.object(
        PublicEvidence, "from_counts", side_effect=AssertionError("invalid projection")
    ):
        bot.on_round_start(messages(34)[0])
    assert bot.specialist_selector.snapshot()["quarantined"]


@pytest.mark.parametrize("event", ["match_start", "reconnected"])
def test_cross_scope_lifecycle_cannot_reset_or_clear_quarantine(event):
    bot = prime()
    getattr(bot, "on_" + event)(match("other"))
    assert bot.specialist_selector.snapshot()["quarantined"]
    bot.on_reconnected(match())
    with patch("bots.chipzen.bot.estimate_equity", return_value=0.5):
        bot.decide(postflop())
    assert bot.specialist_selector.snapshot()["effective_decisions"] == {"canonical": 1}
    assert bot.specialist_selector.snapshot()["quarantined"]


@pytest.mark.parametrize("event", ["match_start", "reconnected"])
def test_selector_rejects_a_truthy_seat_that_disagrees_with_the_literal_self(event):
    message = match()
    message["seats"][0]["is_self"] = 1
    message["seats"][1]["is_self"] = True
    bot = SleightOfHandBot(specialist_selector=True)
    getattr(bot, "on_" + event)(message)
    assert bot._seat == 0
    assert bot.specialist_selector.snapshot()["quarantined"]
    assert not bot.specialist_selector.snapshot()["history"]


def test_explicit_new_match_after_end_resets_selector_but_not_rng_or_shove_model():
    bot = prime()
    bot.specialist_selector.invalidate("fixture")
    before_rng, before_shove = bot.rng.getstate(), bot.shove_model
    bot.on_match_end({"match_id": "m"})
    bot.on_match_start(match("new"))
    snapshot = bot.specialist_selector.snapshot()
    assert not snapshot["quarantined"] and not snapshot["history"]
    assert bot.rng.getstate() == before_rng and bot.shove_model is before_shove
    bot.on_round_start(messages(1, scope="new")[0])
    assert (
        bot.specialist_selector.snapshot()["history"][-1]["assigned_profile"]
        == "canonical"
    )


def test_fresh_reconnect_starts_canonical_until_a_real_boundary():
    bot = SleightOfHandBot(seed=17, samples=8, specialist_selector=True)
    bot.on_reconnected(match())
    assert not bot.specialist_selector.snapshot()["quarantined"]
    bot.on_round_start(messages(100)[0])
    snapshot = bot.specialist_selector.snapshot()
    assert not snapshot["quarantined"]
    assert snapshot["history"][-1]["assigned_profile"] == "canonical"


def test_missing_start_is_canonical_without_reconstructing_an_inflight_hand():
    a = SleightOfHandBot(seed=17, samples=8, specialist_selector=True)
    b = SleightOfHandBot(seed=17, samples=8)
    a.on_reconnected(match())
    b.on_reconnected(match())
    with patch("bots.chipzen.bot.estimate_equity", return_value=0.5):
        assert a.decide(postflop()) == b.decide(postflop())
    assert a.rng.getstate() == b.rng.getstate()
    assert a.specialist_selector.snapshot()["quarantined"]
    a.on_round_start(messages(34)[0])
    assert a.specialist_selector.snapshot()["quarantined"]


def test_memory_callback_failure_is_private_and_quarantines_selection(capsys):
    bot = prime()
    with patch.object(
        bot.opponent_memory, "notify", side_effect=RuntimeError("SECRET_FAILURE")
    ):
        bot.on_turn_result({"details": {}})
    assert bot.opponent_memory is None
    assert bot.specialist_selector.snapshot()["quarantined"]
    with patch("bots.chipzen.bot.estimate_equity", return_value=0.5):
        bot.decide(postflop())
    captured = capsys.readouterr()
    assert "SECRET_FAILURE" not in captured.out + captured.err
    assert "SECRET_FAILURE" not in json.dumps(bot.specialist_selector.snapshot())


@pytest.mark.parametrize(
    "fault", ["conflicting_start", "overlap", "gap", "result_number", "unknown_result"]
)
def test_invalid_boundaries_or_accepted_results_quarantine_the_match(fault):
    bot = prime()
    if fault == "conflicting_start":
        message = messages(33)[0]
        message["state"]["stacks"] = [9000, 10000]
        bot.on_round_start(message)
    elif fault == "overlap":
        bot.on_round_start(messages(34)[0])
    elif fault == "gap":
        bot.on_round_result(messages(33)[1])
        bot.on_round_start(messages(35)[0])
    elif fault == "result_number":
        message = messages(33)[1]
        message["result"]["hand_number"] = 34
        bot.on_round_result(message)
    else:
        start, result = messages(34)
        bot.opponent_memory.record_start("h34", start["state"])
        bot.on_round_result(result)
    assert bot.specialist_selector.snapshot()["quarantined"]


def test_unaccepted_result_cannot_authorize_a_new_boundary():
    bot = prime()
    result = messages(33)[1]
    result["result"]["action_history"][-1]["action"] = "unknown"
    bot.on_round_result(result)
    assert "h33" not in bot.opponent_memory.processed
    bot.on_round_start(messages(34)[0])
    assert bot.specialist_selector.snapshot()["quarantined"]


def test_overlapping_start_redeliveries_cannot_change_the_frozen_hand_or_exposures():
    bot = prime()
    selector = bot.specialist_selector
    before = selector.snapshot()
    for number in (34, 33, 34, 33, 35, 34):
        bot.on_round_start(messages(number)[0])
    after = selector.snapshot()
    assert after["quarantined"] and after["emergency_fallbacks"] == 1
    assert (selector._key, selector._hand) == ("h33", 33)
    for field in (
        "boundaries",
        "history",
        "assigned_hands",
        "assignment_reasons",
        "boundary_assignment_switches",
    ):
        assert after[field] == before[field]


@pytest.mark.parametrize("fault", ["missing", "ended", "conflict", "prior", "scope"])
def test_live_memory_invalidity_forces_one_way_emergency_fallback(fault):
    bot = prime()
    memory = bot.opponent_memory
    if fault == "missing":
        bot.opponent_memory = None
    elif fault == "ended":
        memory.ended = True
    elif fault == "conflict":
        memory.identity_conflict = True
    elif fault == "prior":
        memory.prior = object()
    else:
        memory.match_key = "other"
    with patch("bots.chipzen.bot.estimate_equity", return_value=0.5):
        bot.decide(postflop())
        bot.opponent_memory = memory
        memory.ended = memory.identity_conflict = False
        memory.prior, memory.match_key = None, "m"
        bot.decide(postflop())
    snapshot = bot.specialist_selector.snapshot()
    assert snapshot["quarantined"] and snapshot["emergency_fallbacks"] == 1
    assert snapshot["effective_decisions"] == {"canonical": 2}


@pytest.mark.parametrize(
    "change",
    [
        {"key": "wrong"},
        {"hand": 34},
        {"hero": 1},
        {"hero": None},
        {"scope": "other"},
        {"eligible": False},
    ],
)
def test_decision_identity_and_expected_seat_are_checked_live(change):
    selector = controller()
    assert policy(selector, **change) is CANONICAL
    assert policy(selector) is CANONICAL
    assert selector.snapshot()["quarantined"]


@pytest.mark.parametrize("field", ["round_id", "hand_number"])
def test_missing_decision_identity_falls_back_without_raising(field):
    bot = prime()
    canonical = SleightOfHandBot(seed=17, samples=8)
    decision = postflop()
    delattr(decision, field)
    with patch("bots.chipzen.bot.estimate_equity", return_value=0.5):
        assert bot.decide(decision) == canonical.decide(decision)
    assert bot.rng.getstate() == canonical.rng.getstate()
    assert bot.specialist_selector.snapshot()["quarantined"]
    assert bot.specialist_selector.snapshot()["effective_decisions"] == {"canonical": 1}


def test_routing_is_invariant_to_cards_reveals_and_payoffs():
    a = prime(cards=["As", "Kd"])
    b = prime(cards=["2c", "3d"], payoff=True)
    assert a.specialist_selector.snapshot() == b.specialist_selector.snapshot()


def test_consistent_id_and_name_renaming_preserves_actions_and_rng():
    a = prime(scope="match-a", prefix="a-", participant="player-a", name="SECRET_A")
    b = prime(scope="match-b", prefix="b-", participant="player-b", name="SECRET_B")
    for _ in range(8):
        assert a.decide(postflop("a-")) == b.decide(postflop("b-"))
        assert a.rng.getstate() == b.rng.getstate()
    assert a.specialist_selector.snapshot() == b.specialist_selector.snapshot()
    encoded = json.dumps(a.specialist_selector.snapshot())
    assert all(x not in encoded for x in ("SECRET_A", "player-a", "match-a", "a-33"))


def test_mimics_and_cumulative_behavior_switches_are_not_identified_as_card_models():
    public = evidence(*PATTERNS["range-value"])
    assert choose(public) == choose(copy.deepcopy(public))
    changed = evidence((12, 4, 4), (3, 10, 7), completed=40)
    assert choose(changed).profile is CANONICAL
    assert public.completed_hands < changed.completed_hands
    assert not hasattr(choose(public), "opponent_type")


def test_long_matches_bound_diagnostics_without_changing_routing():
    selector = controller()
    counts = dict(zip(FEATURES, evidence(*PATTERNS["range-value"]).counts))
    for number in range(34, MAX_BOUNDARIES + 100):
        selector.result(f"h{number - 1}", number - 1, accepted_new=True)
        selector.start(
            f"h{number}",
            number,
            PublicEvidence.from_counts(counts, number - 1, True),
            accepted=True,
            processed=False,
        )
        assert policy(selector, key=f"h{number}", hand=number) is RANGE_VALUE
    snapshot = selector.snapshot()
    assert len(snapshot["history"]) == MAX_BOUNDARIES
    assert snapshot["dropped_boundaries"] > 0 and not snapshot["quarantined"]
    assert snapshot["assignment_reasons"] == {"wide_open": snapshot["boundaries"]}
    assert snapshot["boundary_assignment_switches"] == 1


@pytest.mark.parametrize("bad", [None, 0, 1, "true"])
def test_selector_flag_is_strict_on_every_configuration_surface(bad):
    with pytest.raises(ValueError, match="specialist_selector"):
        HoldemAgent(random.Random(0), specialist_selector=bad)
    with pytest.raises(ValueError, match="specialist_selector"):
        SleightOfHandBot(specialist_selector=bad)
    with pytest.raises(ValueError, match="specialist_selector"):
        make(policy_config={"specialist_selector": bad})
    with pytest.raises(ValueError, match="specialist_selector"):
        build_soh({"specialist_selector": bad}, 0)


@pytest.mark.parametrize(
    "option",
    [
        {"opponent_memory": False},
        {"historical_prior": {}},
        {"safe_exploit": True},
        {"range_equity": True},
        {"adaptive_range_equity": True, "range_equity": True},
        {"skip_first_bet_narrowing": True, "range_equity": True},
        {"params": {"aggression": 1.0}},
    ],
)
def test_conflicting_research_configurations_are_rejected(option):
    config = {"specialist_selector": True, **option}
    with pytest.raises(ValueError):
        make(policy_config=config)
    with pytest.raises(ValueError):
        build_soh(config, 1)


@pytest.mark.parametrize(
    "field",
    [
        "match_key",
        "current",
        "processed",
        "starts",
        "prior",
        "ended",
        "identity_conflict",
    ],
)
def test_constructor_supplied_memory_must_be_genuinely_fresh(field):
    memory = OpponentMemory()
    setattr(
        memory,
        field,
        {
            "match_key": "old",
            "current": {"btn_open": Counts(1, 1)},
            "processed": {"old"},
            "starts": {"old": {}},
            "prior": object(),
            "ended": True,
            "identity_conflict": True,
        }[field],
    )
    with pytest.raises(ValueError, match="fresh opponent memory"):
        SleightOfHandBot(opponent_memory=memory, specialist_selector=True)


def test_default_parameters_are_checked_before_clipping():
    params = replace(DEFAULT_PARAMS, aggression=2.0)
    with pytest.raises(ValueError, match="before clipping"):
        SleightOfHandBot(params=params, specialist_selector=True)
    assert SleightOfHandBot(params=params).params.aggression == 1.0


def test_disabled_or_absent_flag_keeps_historical_bytes_and_uploaded_defaults():
    old = make(policy_config={"range_equity": True})
    assert "specialist_selector" not in old.policy_config
    assert not SleightOfHandBot().specialist_selector
    tree = ast.parse((ROOT / "bots/chipzen/bot.py").read_text())
    main = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    assert "specialist_selector" not in ast.unparse(main)
    assert "specialist_selector" in spec_module.POLICY_KEYS
    a = SleightOfHandBot(seed=17, range_equity=True)
    b = SleightOfHandBot(seed=17, range_equity=True, specialist_selector=False)
    for _ in range(8):
        assert a.decide(postflop()) == b.decide(postflop())
        assert a.rng.getstate() == b.rng.getstate()


def test_local_summary_is_opt_in_and_cold_start_cost_is_retained():
    stopping = StoppingRule(1, 1, 40, 40, 40, 1, 1)
    base = make(policy_config={"samples": 8}, stopping=stopping)
    enabled = base.derive_arm(
        "selector",
        base.created_at,
        policy_config={
            "samples": 8,
            "opponent_memory": True,
            "specialist_selector": True,
        },
    )
    events = play(enabled)[1]
    summary = [e for e in events if e["kind"] == "specialist_selector_summary"]
    assert len(summary) == 1 and summary[0]["seat"] == 0
    telemetry = summary[0]["selector"]
    assert telemetry["boundaries"] == 40 and telemetry["finished"]
    assert not telemetry["quarantined"]
    assert all(r["assigned_profile"] == "canonical" for r in telemetry["history"][:32])
    assert sum(telemetry["effective_decisions"].values()) == sum(
        e["kind"] == "action" and e["seat"] == 0 for e in events
    )
    assert not [e for e in play(base)[1] if e["kind"] == "specialist_selector_summary"]
    assert events == play(enabled)[1]


@pytest.mark.parametrize(
    "mode", ["canonical", "fixed", "adaptive", "knockout", "custom"]
)
def test_disabled_feature_matches_archived_actions_amounts_and_rng(tmp_path, mode):
    directory = tmp_path / "baseline"
    directory.mkdir()
    archive = tmp_path / "baseline.tar"
    with archive.open("wb") as stream:
        subprocess.run(["git", "archive", BASE], cwd=ROOT, stdout=stream, check=True)
    with tarfile.open(archive) as stream:
        stream.extractall(directory, filter="data")
    code = """
import json
from dataclasses import asdict
from bots.chipzen.bot import SleightOfHandBot
from sleight_of_hand.policy.heuristic import PolicyParams
from tests.test_range_equity import POSTFLOP_STATES
mode = MODE
config = {
    'range_equity': mode in ('fixed', 'adaptive', 'knockout'),
    'adaptive_range_equity': mode == 'adaptive',
    'skip_first_bet_narrowing': mode == 'knockout',
}
if mode == 'custom':
    config['params'] = PolicyParams(.6, .4, .05, .75, 12)
bot = SleightOfHandBot(seed=17, samples=8, **config)
actions = [asdict(bot.decide(state)) for state in POSTFLOP_STATES * 3]
print(json.dumps([actions, bot.rng.getstate()], sort_keys=True))
""".replace("MODE", repr(mode))
    outputs = [
        subprocess.check_output([sys.executable, "-c", code], cwd=path)
        for path in (directory, ROOT)
    ]
    assert outputs[0] == outputs[1]
