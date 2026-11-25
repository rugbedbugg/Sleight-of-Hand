"""Reveal-conditioned evidence, bounded tempering and manual research authority."""

import ast
import copy
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from bots.chipzen.bot import SleightOfHandBot
from scripts import prepare_adaptive_range as prepare
from sleight_of_hand.experiments import programme
from sleight_of_hand.experiments.platforms.local import Hand, build_soh, full_deck
from sleight_of_hand.experiments.spec import StoppingRule
from sleight_of_hand.holdem.memory import OpponentMemory
from sleight_of_hand.holdem.postflop import PostflopEvidence, observations
from sleight_of_hand.holdem.profiles import Counts
from sleight_of_hand.holdem.ranges import (
    BET,
    RangeEstimator,
    checked_overrides,
    diagnose_range,
)
from tests.test_experiment_local_platform import play
from tests.test_experiment_spec import LOCAL, make
from tests.test_opponent_memory import begin
from tests.test_range_equity import FLOP, FLOP_BET, RIVER, RIVER_RAISE, facing

BASE = "54cbb12a361d166e99aa3b352dec0b30342bc051"
ROOT = Path(__file__).resolve().parents[1]
BOARD = ["Kd", "9s", "4h", "2c", "7d"]


def completed(
    cards=("Qh", "Jc"),
    bets=(True, False, False),
    board=BOARD,
    fold=False,
    button=1,
    first_bets=False,
):
    selected = ["As", "Ad", *cards, *board]
    deck = selected + [card for card in full_deck() if card not in selected]
    hand = Hand(1, button, [10000, 10000], deck, LOCAL, "h1")
    hand.apply(button, "raise", 250)
    hand.apply(1 - button, "call", 0)
    for bet in bets:
        assert hand.next_street()
        if bet and first_bets:
            hand.apply(1 - button, "raise", 200)
            hand.apply(button, "fold" if fold else "call", 0)
        else:
            hand.apply(1 - button, "check", 0)
            hand.apply(button, "raise" if bet else "check", 200 if bet else 0)
            if bet:
                hand.apply(1 - button, "fold" if fold else "call", 0)
        if fold:
            break
    return {"stacks": [10000, 10000]}, hand.settle()


def learned(high=(16, 32), made=(16, 32), street="flop"):
    evidence = PostflopEvidence()
    evidence.revealed = {
        (street, False): Counts(*high),
        (street, True): Counts(*made),
    }
    return evidence


def test_ordinary_bet_call_showdown_is_informative_and_uses_street_prefix():
    start, result = completed(board=["Kd", "9s", "4h", "2c", "Jh"])
    frozen = copy.deepcopy((start, result))
    rows = observations(start, result, 0)
    assert [(row.street, row.aggressive, row.made) for row in rows] == [
        ("flop", True, False),
        ("turn", False, False),
        ("river", False, True),
    ]
    assert (start, result) == frozen
    other = observations(start, result, 1)
    assert all(row.made and not row.aggressive for row in other)


def test_paired_street_boards_are_not_learned():
    start, result = completed(board=["Kd", "9s", "4h", "9c", "7d"])
    assert [row.street for row in observations(start, result, 0)] == ["flop"]


def test_button_zero_and_an_out_of_position_first_bet_are_supported():
    start, result = completed(button=0, first_bets=True)
    rows = observations(start, result, 0)
    assert [(row.street, row.aggressive, row.made) for row in rows] == [
        ("flop", True, False),
        ("turn", False, False),
        ("river", False, False),
    ]


def test_absent_opponent_reveal_counts_eligibility_without_strength_labels():
    start, result = completed()
    result["showdown"] = [entry for entry in result["showdown"] if entry["seat"] == 0]
    evidence = PostflopEvidence()
    evidence.observe(start, result, 0)
    assert evidence.accepted_hands == 1
    assert evidence.eligible["flop"] == Counts(1, 1)
    assert evidence.revealed == {}


def test_hidden_cards_and_folded_hands_never_supply_strength_labels():
    start, result = completed(fold=True)
    result.update(hole_cards=["Qh", "Jc"], opponent_hole_cards=["Qh", "Jc"])
    rows = observations(start, result, 0)
    assert len(rows) == 1 and rows[0].made is None and rows[0].aggressive
    result["showdown"] = [{"seat": 1, "hole_cards": ["Qh", "Jc"]}]
    assert observations(start, result, 0) is None


@pytest.mark.parametrize("call_amount", [0, 200, 250])
def test_calls_are_derived_from_commitments_not_payload_conventions(call_amount):
    start, result = completed()
    for entry in result["action_history"]:
        if entry["action"] == "call":
            entry["amount"] = call_amount
    assert observations(start, result, 0) is not None


@pytest.mark.parametrize(
    "fault",
    [
        "timeout",
        "actor",
        "check_facing_bet",
        "incomplete",
        "skipped_street",
        "extra_action",
        "all_in_label",
        "all_in_raise",
        "covering_raise",
        "under_raise",
        "duplicate_board",
        "duplicate_reveal",
        "bad_showdown_seat",
        "bool_seat",
        "short_board",
        "missing_blind",
        "bad_amount",
        "non_dict_showdown",
        "result_timeout",
        "ante",
        "exhausted_call",
    ],
)
def test_invalid_postflop_history_is_rejected_transactionally(fault):
    start, result = completed()
    history = result["action_history"]
    if fault == "timeout":
        history[5]["is_timeout"] = True
    elif fault == "actor":
        history[5]["seat"] = 0
    elif fault == "check_facing_bet":
        history[6].update(action="check", amount=0)
    elif fault == "incomplete":
        history.pop()
    elif fault == "skipped_street":
        result["action_history"] = [
            entry for entry in history if entry["phase"] != "turn"
        ]
    elif fault == "extra_action":
        history.append({"seat": 0, "action": "check", "amount": 0, "phase": "river"})
    elif fault == "all_in_label":
        history[5]["action"] = "all_in"
    elif fault == "all_in_raise":
        history[5]["amount"] = 9750
    elif fault == "covering_raise":
        start["stacks"][0] = 400
    elif fault == "under_raise":
        history[5]["amount"] = 50
    elif fault == "duplicate_board":
        result["board"][-1] = result["board"][0]
    elif fault == "duplicate_reveal":
        result["showdown"].append(result["showdown"][0])
    elif fault == "bad_showdown_seat":
        result["showdown"][0]["seat"] = 2
    elif fault == "bool_seat":
        history[5]["seat"] = True
    elif fault == "short_board":
        result["board"] = result["board"][:2]
    elif fault == "missing_blind":
        history.pop(0)
    elif fault == "bad_amount":
        history[5]["amount"] = "200"
    elif fault == "non_dict_showdown":
        result["showdown"] = [None]
    elif fault == "result_timeout":
        result["is_timeout"] = True
    elif fault == "ante":
        history.insert(
            2, {"seat": 1, "action": "post_ante", "amount": 5, "phase": "preflop"}
        )
    elif fault == "exhausted_call":
        start["stacks"][0] = 450
    evidence = learned()
    before = copy.deepcopy((evidence.eligible, evidence.revealed))
    assert observations(start, result, 0) is None
    evidence.observe(start, result, 0)
    assert (evidence.eligible, evidence.revealed) == before
    assert evidence.rejected_hands == 1


def test_first_check_is_not_relabelled_by_a_later_raise():
    start, result = completed(bets=(False, False, False))
    result["action_history"][4:6] = [
        {"seat": 0, "action": "check", "amount": 0, "phase": "flop"},
        {"seat": 1, "action": "raise", "amount": 200, "phase": "flop"},
        {"seat": 0, "action": "raise", "amount": 600, "phase": "flop"},
        {"seat": 1, "action": "call", "amount": 400, "phase": "flop"},
    ]
    assert observations(start, result, 1)[0].aggressive is False


def test_match_memory_dedup_reconnect_reset_and_private_data_exclusion():
    memory = OpponentMemory(collect_postflop=True)
    begin(memory)
    start, result = completed()
    memory.record_start("h1", start)
    memory.notify("turn_result", {"result": result}, 0)
    assert not memory.postflop.revealed
    assert memory.observe_result("h1", result, 0)
    before = memory.snapshot()
    assert not memory.observe_result("h1", result, 0)
    memory.notify("reconnected", {"match_id": "m"}, 0)
    assert memory.snapshot() == before
    assert memory.postflop.revealed[("flop", False)] == Counts(1, 1)
    serialized = json.dumps(before)
    assert (
        "Qh" not in serialized
        and "Jc" not in serialized
        and "hole_cards" not in serialized
    )
    begin(memory, match="new")
    assert not memory.postflop.revealed
    memory.record_start("h1", start)
    assert memory.observe_result("h1", result, 0)
    begin(memory, match="new", key="changed")
    assert memory.identity_conflict and not memory.postflop.revealed


def test_bad_postflop_does_not_reject_preflop_or_learn_on_redelivery():
    memory = OpponentMemory(collect_postflop=True)
    begin(memory)
    start, result = completed()
    malformed = copy.deepcopy(result)
    malformed["showdown"][0]["hole_cards"] = ["bad", "bad"]
    memory.record_start("h1", start)
    assert memory.observe_result("h1", malformed, 0)
    assert memory.current and memory.postflop.rejected_hands == 1
    assert not memory.observe_result("h1", result, 0)
    assert not memory.postflop.revealed


def test_timeout_round_start_is_preserved_without_private_payload_fields():
    memory = OpponentMemory(collect_postflop=True)
    begin(memory)
    start, result = completed()
    start.update(is_timeout=True, secret="PRIVATE_SENTINEL")
    memory.record_start("h1", start)
    assert memory.starts["h1"] == {"stacks": [10000, 10000]}
    assert memory.observe_result("h1", result, 0)
    assert memory.postflop.rejected_hands == 1
    assert not memory.postflop.revealed


@pytest.mark.parametrize("deliveries", [(True, False), (False, True)])
def test_timeout_redelivery_does_not_change_legacy_preflop_acceptance(deliveries):
    memory = OpponentMemory(collect_postflop=True)
    begin(memory)
    start, result = completed()
    for timeout in deliveries:
        memory.record_start("h1", {**start, "is_timeout": timeout})
    assert memory.starts == {"h1": {"stacks": [10000, 10000]}}
    assert not memory.rejected
    assert memory.observe_result("h1", result, 0)
    assert memory.current and memory.processed == {"h1"}
    assert not memory.postflop.revealed
    assert memory.postflop.rejected_hands == 1
    assert not memory._postflop_timeouts


def test_postflop_collection_preserves_real_stack_conflict_rejection():
    memory = OpponentMemory(collect_postflop=True)
    begin(memory)
    start, result = completed()
    memory.record_start("h1", {**start, "is_timeout": True})
    memory.record_start("h1", {"stacks": [9999, 10000]})
    assert memory.rejected == {"h1"} and not memory.starts
    assert not memory.observe_result("h1", result, 0)
    assert not memory.current and not memory.postflop.revealed
    assert not memory._postflop_timeouts


@pytest.mark.parametrize(
    "samples,weight", [(0, 0), (8, 0), (9, 1 / 24), (20, 0.5), (32, 1), (100, 1)]
)
def test_exact_activation_boundaries_and_interpolation(samples, weight):
    evidence = learned((samples // 2, samples), (samples // 2, samples))
    adjustment = evidence.adjustments()[0]
    assert adjustment.evidence_weight == weight
    assert adjustment.floor == pytest.approx(0.15 + weight * 0.85)
    assert adjustment.reason == ("tempered" if weight else "insufficient_evidence")


def test_both_categories_are_required_and_value_conditioning_keeps_fixed_floor():
    assert learned((100, 100), (0, 8)).overrides() == ()
    assert learned((0, 32), (32, 32)).overrides() == ()
    assert learned().overrides() == (("flop", BET, 1.0),)
    assert learned((32, 32), (0, 32)).overrides() == (("flop", BET, 1.0),)


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        (("flop", "raise", 0.5),),
        (("flop", BET, float("nan")),),
        (("flop", BET, float("inf")),),
        (("flop", BET, True),),
        (("flop", BET, 0.14),),
        (("flop", BET, 1.1),),
        (("flop", BET, 0.5), ("flop", BET, 0.8)),
    ],
)
def test_bad_floor_overrides_are_rejected_before_caching(overrides):
    estimator = RangeEstimator()
    with pytest.raises(ValueError):
        estimator.villain_range(facing(["Ah", "9c"], FLOP, FLOP_BET), overrides)
    assert not estimator._cache


def test_cache_includes_evidence_and_paired_boards_and_raises_stay_fixed():
    estimator = RangeEstimator()
    state = facing(["Ah", "9c"], FLOP, FLOP_BET)
    fixed, _ = estimator.villain_range(state)
    tempered, _ = estimator.villain_range(state, learned().overrides())
    assert fixed.weights != tempered.weights
    assert tempered.tempered == (("flop", 1.0),)
    assert estimator.villain_range(state)[0] is fixed
    state.board = ["Kd", "Ks", "4h"]
    assert (
        diagnose_range(state)[0]
        == diagnose_range(state, overrides=learned().overrides())[0]
    )
    raised = facing(["Ah", "9c"], RIVER, RIVER_RAISE)
    assert (
        diagnose_range(raised)[0]
        == diagnose_range(raised, overrides=(("river", BET, 1.0),))[0]
    )
    assert checked_overrides((("turn", BET, 1), ("flop", BET, 0.5))) == (
        ("flop", BET, 0.5),
        ("turn", BET, 1.0),
    )


@pytest.mark.parametrize("value", [1, "true", None])
def test_new_flags_require_strict_bools(value):
    with pytest.raises(ValueError):
        SleightOfHandBot(range_equity=True, adaptive_range_equity=value)
    with pytest.raises(ValueError):
        OpponentMemory(collect_postflop=value)
    with pytest.raises(ValueError):
        make(policy_config={"range_equity": True, "adaptive_range_equity": value})


def test_contradictory_configs_fail_and_injected_memory_is_not_reconfigured():
    with pytest.raises(ValueError):
        SleightOfHandBot(adaptive_range_equity=True)
    for flags in (
        {"adaptive_range_equity": True},
        {"adaptive_range_equity": True, "range_equity": True, "opponent_memory": False},
    ):
        with pytest.raises(ValueError):
            make(policy_config=flags)
        with pytest.raises(ValueError):
            build_soh(flags, 1)
    memory = OpponentMemory()
    bot = SleightOfHandBot(
        seed=3,
        samples=8,
        range_equity=True,
        adaptive_range_equity=True,
        opponent_memory=memory,
    )
    fixed = SleightOfHandBot(seed=3, samples=8, range_equity=True)
    state = facing(["Ah", "9c"], FLOP, FLOP_BET)
    assert bot.decide(state) == fixed.decide(state)
    assert bot.rng.getstate() == fixed.rng.getstate()
    assert memory.postflop is None
    assert bot.range_diagnostics.reasons == {"postflop_memory_unavailable": 1}


def test_disabled_never_reads_postflop_evidence_and_sparse_matches_equal_fixed_v4():
    with patch.object(
        PostflopEvidence, "overrides", side_effect=AssertionError("read")
    ):
        plain = SleightOfHandBot(range_equity=True, seed=3, samples=8)
        explicit = SleightOfHandBot(
            range_equity=True, adaptive_range_equity=False, seed=3, samples=8
        )
        assert plain.decide(facing(["Ah", "9c"], FLOP, FLOP_BET)) == explicit.decide(
            facing(["Ah", "9c"], FLOP, FLOP_BET)
        )
    adaptive = SleightOfHandBot(
        range_equity=True, adaptive_range_equity=True, seed=3, samples=8
    )
    fixed = SleightOfHandBot(range_equity=True, seed=3, samples=8)
    for _ in range(10):
        state = facing(["Ah", "9c"], FLOP, FLOP_BET)
        assert adaptive.decide(state) == fixed.decide(state)
    assert adaptive.rng.getstate() == fixed.rng.getstate()
    assert not adaptive.opponent_memory.postflop.revealed


def test_tempered_decisions_report_application_without_creating_evidence():
    bot = SleightOfHandBot(range_equity=True, adaptive_range_equity=True, samples=8)
    bot.opponent_memory.postflop = learned()
    before = copy.deepcopy(bot.opponent_memory.postflop.revealed)
    decision = bot.decide(facing(["Ah", "9c"], FLOP, FLOP_BET))
    assert decision.action in {"fold", "call", "raise"}
    assert bot.opponent_memory.postflop.revealed == before
    assert bot.range_diagnostics.tempered_decisions == 1
    assert bot.range_diagnostics.last_floors == (("flop", 1.0),)
    assert bot.range_diagnostics.reasons == {"tempered": 1}


def test_delivered_round_callbacks_activate_only_completed_public_evidence():
    bot = SleightOfHandBot(
        range_equity=True, adaptive_range_equity=True, samples=8, seed=7
    )
    bot.on_match_start(
        {
            "match_id": "m",
            "seats": [
                {"seat": 0, "is_self": True},
                {"seat": 1, "participant_id": "p-1"},
            ],
        }
    )
    for number in range(64):
        cards = ("Qh", "Jc") if number < 32 else ("Kh", "Qc")
        start, result = completed(cards=cards, bets=(number % 2 == 0, False, False))
        key = f"h{number}"
        bot.on_round_start({"match_id": "m", "round_id": key, "state": start})
        before = copy.deepcopy(bot.opponent_memory.postflop.revealed)
        bot.decide(facing(["Ah", "9c"], FLOP, FLOP_BET))
        assert bot.opponent_memory.postflop.revealed == before
        bot.on_round_result({"match_id": "m", "round_id": key, "result": result})
    assert bot.opponent_memory.postflop.overrides() == (
        ("flop", BET, 1.0),
        ("river", BET, 1.0),
        ("turn", BET, 1.0),
    )
    bot.decide(facing(["Ah", "9c"], FLOP, FLOP_BET))
    assert bot.range_diagnostics.last_floors == (("flop", 1.0),)


@pytest.mark.parametrize("failure", ["missing", "raises", "invalid_floor"])
def test_unavailable_or_broken_evidence_falls_back_without_rng_changes(failure):
    bot = SleightOfHandBot(
        range_equity=True, adaptive_range_equity=True, seed=3, samples=8
    )
    fixed = SleightOfHandBot(range_equity=True, seed=3, samples=8)
    if failure == "missing":
        bot.opponent_memory = None
    elif failure == "raises":
        bot.opponent_memory.postflop.overrides = lambda: 1 / 0
    else:
        bot.opponent_memory.postflop.overrides = lambda: (("flop", BET, float("nan")),)
    state = facing(["Ah", "9c"], FLOP, FLOP_BET)
    assert bot.decide(state) == fixed.decide(state)
    assert bot.rng.getstate() == fixed.rng.getstate()
    assert bot.range_diagnostics.reasons == {"postflop_memory_unavailable": 1}


@pytest.mark.parametrize("fixed_range", [False, True])
def test_disabled_decisions_and_rng_equal_the_merged_baseline(tmp_path, fixed_range):
    source = tmp_path / "baseline"
    source.mkdir()
    archive = tmp_path / "baseline.tar"
    with archive.open("wb") as stream:
        subprocess.run(["git", "archive", BASE], cwd=ROOT, stdout=stream, check=True)
    with tarfile.open(archive) as stream:
        stream.extractall(source, filter="data")
    code = """
import json
from dataclasses import asdict
from bots.chipzen.bot import SleightOfHandBot
from tests.test_range_equity import POSTFLOP_STATES
bot = SleightOfHandBot(seed=17, samples=8, range_equity=FIXED)
actions = [asdict(bot.decide(state)) for state in POSTFLOP_STATES * 4]
print(json.dumps([actions, bot.rng.getstate()], sort_keys=True))
""".replace("FIXED", repr(fixed_range))
    results = [
        subprocess.check_output([sys.executable, "-c", code], cwd=path)
        for path in (source, ROOT)
    ]
    assert results[0] == results[1]


def test_local_adapter_diagnostics_are_opt_in_and_reproducible():
    flags = {
        "opponent_memory": True,
        "range_equity": True,
        "adaptive_range_equity": True,
    }
    assert build_soh(flags, 1).opponent_memory.postflop is not None
    spec = make(policy_config=flags, stopping=StoppingRule(1, 1, 3, 3, 3, 1, 1))
    events = play(spec)[1]
    assert events == play(spec)[1]
    summary = next(
        event for event in events if event["kind"] == "adaptive_range_summary"
    )
    assert summary["evidence"]["scope"] == "match_local_reveal_conditioned_first_bets"
    assert not [
        event
        for event in play(make(stopping=spec.stopping))[1]
        if event["kind"] == "adaptive_range_summary"
    ]
    fixed = make(policy_config={"range_equity": True}, stopping=spec.stopping)
    ignored = {"adaptive_range_summary", "match_meta"}
    assert [event for event in events if event["kind"] not in ignored] == [
        event for event in play(fixed)[1] if event["kind"] not in ignored
    ]


def test_uploaded_runtime_never_enables_adaptation_and_old_specs_are_unchanged():
    tree = ast.parse((ROOT / "bots/chipzen/bot.py").read_text())
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    assert "adaptive_range_equity" not in ast.unparse(main)
    for path in (ROOT / "experiments/range-equity-v1").rglob("*.json"):
        relative = path.relative_to(ROOT).as_posix()
        assert path.read_bytes() == subprocess.check_output(
            ["git", "show", f"{BASE}:{relative}"], cwd=ROOT
        )


def frozen_documents(approved=False, **kwargs):
    return prepare.documents(
        "a" * 40,
        "sha256:" + "b" * 64,
        "2026-11-25T00:00:00Z",
        approved=approved,
        **kwargs,
    )


def test_preparation_is_draft_by_default_and_never_starts_research(tmp_path):
    target = tmp_path / "proposal"
    with patch(
        "sleight_of_hand.experiments.scheduler.run", side_effect=AssertionError("run")
    ):
        prepare.publish(target, frozen_documents())
    proposal = programme.load(target / "programme.json")
    assert len(proposal.items) == 4
    assert all(item.governance == "REQUIRES_REVIEW" for item in proposal.items)
    study = json.loads((target / "study.json").read_text())
    assert study["budget"] == {"arms": 12, "matches": 3600, "hands": 1440000}
    assert study["primary"]["two_sided_interval_coverage"] == 0.9875
    assert study["primary"]["endpoint"] == "mean paired per-match bb/100 difference"
    assert study["primary"]["comparison_arms"] == ["fixed-range", "tempered-range"]
    assert (
        study["primary"]["corrected_interval"]
        == "mean_bb_per_100 +/- normal_critical_value * se"
    )
    assert study["primary"]["contrast"] == "tempered-range minus fixed-range"
    assert sorted(set(prepare.ARMS) - {"canonical"}) == [
        "fixed-range",
        "tempered-range",
    ]
    for item in proposal.items:
        assert {spec.arm for spec in item.specs} == set(prepare.ARMS)
        assert len({spec.seed_policy.base_seed for spec in item.specs}) == 1
        assert all(spec.seed_policy.base_seed >= 20261125 for spec in item.specs)
    assert [item.specs[0].seed_policy.base_seed for item in proposal.items] == [
        20261125,
        20261126,
        20261127,
        20261128,
    ]
    assert not (tmp_path / "runs").exists()


def test_explicit_approval_has_its_own_output_and_refuses_overwrites(tmp_path):
    proposal, approved = tmp_path / "proposal", tmp_path / "approved"
    prepare.publish(proposal, frozen_documents())
    approved_files = prepare.approve(proposal, "a" * 40, "sha256:" + "b" * 64)
    prepare.publish(approved, approved_files)
    assert all(
        item.governance == "LOCAL_APPROVED"
        for item in programme.load(approved / "programme.json").items
    )
    original = (proposal / "programme.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare.publish(proposal, frozen_documents(approved=True))
    assert (proposal / "programme.json").read_bytes() == original
    assert (proposal / "study.json").read_bytes() == (
        approved / "study.json"
    ).read_bytes()
    for path in (proposal / "specs").iterdir():
        assert path.read_bytes() == (approved / "specs" / path.name).read_bytes()


def test_approval_rejects_changed_source_or_edited_study(tmp_path):
    proposal = tmp_path / "proposal"
    prepare.publish(proposal, frozen_documents())
    with pytest.raises(ValueError, match="differs"):
        prepare.approve(proposal, "c" * 40, "sha256:" + "b" * 64)
    with pytest.raises(ValueError, match="differs"):
        prepare.approve(proposal, "a" * 40, "sha256:" + "c" * 64)
    (proposal / "study.json").write_text("{}")
    with pytest.raises(ValueError, match="differs"):
        prepare.approve(proposal, "a" * 40, "sha256:" + "b" * 64)


def test_generator_main_checks_real_git_state_without_touching_nix(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "source"
    subprocess.run(
        ["git", "clone", "--quiet", "--shared", str(ROOT), str(source)],
        check=True,
    )
    monkeypatch.setattr(prepare, "ROOT", source)
    monkeypatch.setattr(prepare, "REQUIRED_SOURCE", "scripts/build_chipzen.py")
    monkeypatch.setattr(prepare, "SOURCE_PATHS", ("scripts/build_chipzen.py",))
    (source / "flake.nix").write_text("local shell\n")
    subprocess.run(["git", "add", "-N", "--", "flake.nix"], cwd=source, check=True)
    output = tmp_path / "proposal"
    prepare.main(["--output", str(output), "--matches", "2", "--hands", "3"])
    printed = capsys.readouterr().out
    assert "uv run research plan " in printed
    assert "--approve-local --proposal " in printed
    assert "uv run research run " not in printed
    assert "uv run research analyze " not in printed
    assert all(
        item.governance == "REQUIRES_REVIEW"
        for item in programme.load(output / "programme.json").items
    )
    approved = tmp_path / "approved"
    prepare.main(
        [
            "--approve-local",
            "--proposal",
            str(output),
            "--output",
            str(approved),
        ]
    )
    printed = capsys.readouterr().out
    assert "uv run research run E0011 " in printed
    assert "uv run research analyze E0014 " in printed
    assert (approved / "study.json").read_bytes() == (
        output / "study.json"
    ).read_bytes()
    script = source / "scripts/build_chipzen.py"
    script.write_text(script.read_text() + "\n")
    with pytest.raises(SystemExit) as error:
        prepare.main(["--output", str(tmp_path / "dirty")])
    assert error.value.code == 1
    assert not (tmp_path / "dirty").exists()
    assert (source / "flake.nix").read_text() == "local shell\n"


def test_invalid_preparation_never_publishes_partial_files(tmp_path):
    files = frozen_documents()
    files["programme.json"] = b"{}"
    target = tmp_path / "invalid"
    with pytest.raises(ValueError):
        prepare.publish(target, files)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_freezing_requires_committed_sources_but_does_not_inspect_nix():
    with (
        patch.object(prepare.subprocess, "run"),
        patch.object(
            prepare.subprocess,
            "check_output",
            side_effect=[" M sleight_of_hand/holdem/postflop.py\n"],
        ),
        pytest.raises(ValueError, match="commit"),
    ):
        prepare.committed_source()
    with (
        patch.object(prepare.subprocess, "run"),
        patch.object(
            prepare.subprocess,
            "check_output",
            side_effect=["", "a" * 40 + "\n"],
        ) as calls,
    ):
        assert prepare.committed_source() == "a" * 40
        assert "flake.nix" not in calls.call_args_list[0].args[0]


def test_cli_cannot_freeze_another_budget_into_an_existing_evidence_root(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    (tmp_path / "runs-adaptive-range-v1").mkdir()
    output = tmp_path / "proposal"
    with pytest.raises(SystemExit) as error:
        prepare.main(["--output", str(output)])
    assert error.value.code == 1
    assert not output.exists()
