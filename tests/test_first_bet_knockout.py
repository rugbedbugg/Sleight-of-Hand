"""First-bet knockout isolation, default parity and research configuration."""

import ast
import json
import math
import random
import subprocess
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import pytest

from bots.chipzen.bot import SleightOfHandBot
from sleight_of_hand.experiments import programme, supervisor
from sleight_of_hand.experiments.platforms.local import build_soh
from sleight_of_hand.experiments.runner import match_seeds
from sleight_of_hand.experiments.spec import dump, load
from sleight_of_hand.holdem import ranges
from sleight_of_hand.holdem.agent import HoldemAgent
from sleight_of_hand.holdem.equity import encode
from sleight_of_hand.holdem.ranges import BET, DEFAULT_RANGE, RAISE, RangeConfig
from tests.test_experiment_spec import make
from tests.test_range_equity import (
    FLOP,
    LIMP_CHECKED,
    OPEN_CALLED,
    POSTFLOP_STATES,
    RIVER,
    RIVER_RAISE,
    TURN,
    entry,
    facing,
    state,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = "76ef3896a2d067549d96cafac3e8354799cf01e8"
KNOCKOUT = replace(DEFAULT_RANGE, skip_first_bet_narrowing=True)
STUDY = ROOT / "experiments/first-bet-knockout-v1"


def built(s, config=DEFAULT_RANGE):
    villain, reason = ranges.diagnose_range(s, config=config)
    assert reason == "ok"
    return villain


@pytest.mark.parametrize("hero", [0, 1])
@pytest.mark.parametrize(
    "board",
    [
        FLOP,
        TURN,
        RIVER,
        ["Kd", "Ks", "4h"],
        ["Kd", "Ks", "4h", "2c"],
        ["Kd", "Ks", "4h", "2c", "7d"],
    ],
)
def test_bet_only_history_keeps_preflop_weights_on_every_board(hero, board):
    original = (
        OPEN_CALLED
        + [
            entry(1, "check", 0, "flop"),
            entry(0, "raise", 300, "flop"),
            entry(1, "call", 300, "flop"),
        ]
        + [
            entry(1, "check", 0, "turn"),
            entry(0, "raise", 600, "turn"),
            entry(1, "call", 600, "turn"),
        ]
        + [entry(1, "check", 0, "river"), entry(0, "raise", 900, "river")]
    )
    streets = list(ranges.STREETS)[: {3: 1, 4: 2, 5: 3}[len(board)]]
    history = [
        {**e, "seat": e["seat"] if hero == 1 else 1 - e["seat"]}
        for e in original
        if e["phase"] == "preflop" or e["phase"] in streets
    ]
    s = facing(["Ah", "9c"], board, history)
    s.your_seat = hero
    passive = state(
        ["Ah", "9c"],
        board,
        [e for e in history if e["phase"] == "preflop"],
        your_seat=hero,
    )
    expected = built(passive)
    with patch.object(ranges, "narrow", side_effect=AssertionError("BET narrowed")):
        actual = built(s, KNOCKOUT)
    assert actual.combos == expected.combos
    assert actual.weights == expected.weights
    assert actual.preflop_width == expected.preflop_width
    assert actual.aggression == tuple((street, BET) for street in streets)
    assert actual.tempered == ()
    assert built(s).weights != actual.weights


@pytest.mark.parametrize("board", [RIVER, ["Kd", "Ks", "4h", "2c", "7d"]])
def test_mixed_streets_rebuild_raise_weights_without_first_bet_updates(board):
    history = (
        OPEN_CALLED
        + [
            entry(1, "check", 0, "flop"),
            entry(0, "raise", 300, "flop"),
            entry(1, "call", 300, "flop"),
        ]
        + [
            entry(1, "raise", 600, "turn"),
            entry(0, "raise", 1800, "turn"),
            entry(1, "call", 1200, "turn"),
        ]
        + [entry(1, "check", 0, "river"), entry(0, "raise", 900, "river")]
    )
    s = facing(["Ah", "9c"], board, history)
    baseline = built(state(["Ah", "9c"], board, OPEN_CALLED))
    expected = ranges.narrow(
        baseline.combos,
        baseline.weights,
        [encode(c) for c in board[:4]],
        DEFAULT_RANGE.raise_top,
        DEFAULT_RANGE.bluff_floor,
    )
    with patch.object(ranges, "narrow", wraps=ranges.narrow) as narrow:
        actual = built(s, KNOCKOUT)
    assert narrow.call_count == 1
    assert narrow.call_args.args[3:] == (
        DEFAULT_RANGE.raise_top,
        DEFAULT_RANGE.bluff_floor,
    )
    assert actual.combos == baseline.combos
    assert actual.weights == tuple(expected)
    assert actual.aggression == (("flop", BET), ("turn", RAISE), ("river", BET))
    assert actual.weights != built(s).weights


def test_first_bet_followed_by_reraise_keeps_the_raise_classification():
    history = OPEN_CALLED + [
        entry(1, "check", 0, "river"),
        entry(0, "raise", 300, "river"),
        entry(1, "raise", 900, "river"),
        entry(0, "raise", 2100, "river"),
    ]
    s = facing(["Ah", "9c"], RIVER, history)
    assert built(s).aggression == (("river", RAISE),)
    assert built(s, KNOCKOUT) == built(s)


@pytest.mark.parametrize("history", [OPEN_CALLED, RIVER_RAISE, LIMP_CHECKED])
def test_no_bet_signal_preserves_weights_actions_and_rng(history):
    s = facing(["Ah", "9c"], RIVER, history)
    assert built(s, KNOCKOUT) == built(s)
    control = SleightOfHandBot(seed=17, samples=8, range_equity=True)
    treatment = SleightOfHandBot(
        seed=17, samples=8, range_equity=True, skip_first_bet_narrowing=True
    )
    for _ in range(12):
        assert treatment.decide(s) == control.decide(s)
        assert treatment.rng.getstate() == control.rng.getstate()


def test_differently_configured_estimators_keep_separate_caches():
    s = facing(
        ["Ah", "9c"],
        FLOP,
        OPEN_CALLED + [entry(1, "check", 0, "flop"), entry(0, "raise", 300, "flop")],
    )
    control = ranges.RangeEstimator()
    treatment = ranges.RangeEstimator(config=KNOCKOUT)
    left, right = control.villain_range(s), treatment.villain_range(s)
    assert left is control.villain_range(s)
    assert right is treatment.villain_range(s)
    assert left[0].weights != right[0].weights
    assert control.config is DEFAULT_RANGE
    assert treatment.config is KNOCKOUT


def test_both_arms_use_the_same_equity_backend_sample_count_and_rng():
    control = SleightOfHandBot(seed=17, range_equity=True)
    treatment = SleightOfHandBot(
        seed=17, range_equity=True, skip_first_bet_narrowing=True
    )
    with patch(
        "sleight_of_hand.holdem.agent.equity_vs_range", return_value=0.5
    ) as equity:
        assert control.decide(POSTFLOP_STATES[1]) == treatment.decide(
            POSTFLOP_STATES[1]
        )
    assert equity.call_count == 2
    left, right = [call.args for call in equity.call_args_list]
    assert left[-1] == right[-1] == 128
    assert left[-2] is control.rng
    assert right[-2] is treatment.rng
    assert left[2].weights != right[2].weights
    assert control.rng.getstate() == treatment.rng.getstate()


@pytest.mark.parametrize("bad", [None, 0, 1, "false"])
def test_every_configuration_surface_requires_a_strict_bool(bad):
    with pytest.raises(ValueError, match="skip_first_bet_narrowing"):
        RangeConfig(skip_first_bet_narrowing=bad)
    with pytest.raises(ValueError, match="skip_first_bet_narrowing"):
        HoldemAgent(random.Random(1), skip_first_bet_narrowing=bad)
    with pytest.raises(ValueError, match="skip_first_bet_narrowing"):
        SleightOfHandBot(skip_first_bet_narrowing=bad)
    with pytest.raises(ValueError, match="skip_first_bet_narrowing"):
        make(policy_config={"range_equity": True, "skip_first_bet_narrowing": bad})


@pytest.mark.parametrize(
    "flags",
    [
        {"skip_first_bet_narrowing": True},
        {
            "range_equity": True,
            "adaptive_range_equity": True,
            "skip_first_bet_narrowing": True,
        },
    ],
)
def test_knockout_requires_fixed_nonadaptive_range_equity(flags):
    with pytest.raises(ValueError, match="non-adaptive range_equity"):
        HoldemAgent(random.Random(1), **flags)
    with pytest.raises(ValueError, match="non-adaptive range_equity"):
        SleightOfHandBot(**flags)
    with pytest.raises(ValueError, match="non-adaptive range_equity"):
        make(policy_config=flags)


@pytest.mark.parametrize(
    "overrides",
    [(("flop", BET, 1.0),), (("flop", BET, float("nan")),), []],
)
def test_knockout_rejects_overrides_before_the_bet_skip(overrides):
    with pytest.raises(ValueError):
        ranges.checked_overrides(overrides, KNOCKOUT)
    with pytest.raises(ValueError):
        ranges.diagnose_range(POSTFLOP_STATES[1], config=KNOCKOUT, overrides=overrides)
    with pytest.raises(ValueError):
        ranges.RangeEstimator(config=KNOCKOUT).villain_range(
            POSTFLOP_STATES[1], overrides
        )


def test_local_adapter_forwards_the_knockout_without_enabling_other_consumers():
    flags = {
        "opponent_memory": True,
        "range_equity": True,
        "skip_first_bet_narrowing": True,
    }
    bot = build_soh(flags, 11)
    assert bot.range_estimator.config == KNOCKOUT
    assert bot.skip_first_bet_narrowing
    assert bot.samples == 128
    assert not bot.safe_exploit
    assert not bot.adaptive_range_equity
    assert bot.range_diagnostics is None
    assert build_soh({"range_equity": True}, 11).range_estimator.config is DEFAULT_RANGE


def test_absent_option_keeps_old_spec_bytes_and_uploaded_defaults():
    base = make(policy_config={"opponent_memory": True, "range_equity": True})
    assert "skip_first_bet_narrowing" not in base.policy_config
    for directory in ("range-equity-v1", "adaptive-range-v1"):
        for path in (ROOT / "experiments" / directory).rglob("*.json"):
            relative = path.relative_to(ROOT).as_posix()
            assert path.read_bytes() == subprocess.check_output(
                ["git", "show", f"{BASE}:{relative}"], cwd=ROOT
            )
    tree = ast.parse((ROOT / "bots/chipzen/bot.py").read_text())
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    assert "skip_first_bet_narrowing" not in ast.unparse(main)
    assert not SleightOfHandBot().skip_first_bet_narrowing


@pytest.mark.parametrize("mode", ["canonical", "fixed", "adaptive"])
def test_default_actions_amounts_and_rng_match_the_immutable_baseline(tmp_path, mode):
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
from tests.test_adaptive_range_equity import learned
from tests.test_range_equity import POSTFLOP_STATES
mode = MODE
bot = SleightOfHandBot(
    seed=17, samples=8, range_equity=mode != "canonical",
    adaptive_range_equity=mode == "adaptive",
)
if mode == "adaptive":
    bot.opponent_memory.postflop = learned()
actions = [asdict(bot.decide(state)) for state in POSTFLOP_STATES * 4]
print(json.dumps([actions, bot.rng.getstate()], sort_keys=True))
""".replace("MODE", repr(mode))
    outputs = [
        subprocess.check_output([sys.executable, "-c", code], cwd=path)
        for path in (source, ROOT)
    ]
    assert outputs[0] == outputs[1]


def test_frozen_programme_changes_only_the_knockout_and_keeps_the_fixed_budget():
    frozen = programme.load(STUDY / "programme.json")
    study = json.loads((STUDY / "study.json").read_text())
    opponents = ("wide_value_bettor", "tag_simple", "random_legal", "calling_station")
    assert frozen.workers == 2 and frozen.min_free_mib == 1024
    assert [item.experiment_id for item in frozen.items] == [
        "E0015",
        "E0016",
        "E0017",
        "E0018",
    ]
    platform = load(
        ROOT / "experiments/adaptive-range-v1/specs/E0013-fixed-range.json"
    ).platform_config
    matches = hands = shards = 0
    for index, item in enumerate(frozen.items):
        assert item.governance == "LOCAL_APPROVED"
        assert not item.depends_on
        control, treatment = sorted(item.specs, key=lambda spec: spec.arm)
        assert (control.arm, treatment.arm) == ("fixed-range", "no-first-bet")
        left, right = control.to_dict(), treatment.to_dict()
        assert {key for key in left if left[key] != right[key]} == {
            "arm",
            "policy_config",
        }
        a, b = control.policy_config, treatment.policy_config
        assert a.pop("skip_first_bet_narrowing") is False
        assert b.pop("skip_first_bet_narrowing") is True
        assert (
            a
            == b
            == {
                "opponent_memory": True,
                "range_equity": True,
                "adaptive_range_equity": False,
                "safe_exploit": False,
                "samples": 128,
            }
        )
        for spec in item.specs:
            assert spec.source_sha == study["source_sha"]
            assert spec.policy_revision == study["policy_revision"]
            assert spec.created_at == study["created_at"]
            assert spec.platform_config == platform
            assert spec.provenance.value == "LOCAL_SELFPLAY"
            assert spec.metrics == ("behavior", "outcome")
            assert len(spec.opponent_cohort) == 1
            assert spec.opponent_cohort[0].key == opponents[index]
            assert study["assignment"][item.experiment_id] == opponents[index]
            assert spec.seed_policy.base_seed == study["seeds"]["base_seeds"][index]
            assert spec.seed_policy.common_random_numbers
            assert spec.stopping.min_matches == spec.stopping.max_matches == 300
            assert spec.stopping.min_hands == spec.stopping.max_hands == 120000
            assert spec.stopping.hands_per_match == 400
            assert spec.stopping.matches_per_shard == 10
            assert spec.stopping.early_stopping == "none"
            path = STUDY / "specs" / f"{item.experiment_id}-{spec.arm}.json"
            assert path.read_bytes() == dump(spec)
            matches += spec.stopping.max_matches
            hands += spec.stopping.max_hands
            shards += len(spec.stopping.shards())
    assert matches == study["budget"]["matches"] == 2400
    assert hands == study["budget"]["hands"] == 960000
    assert shards == study["budget"]["shards"] == 240
    assert study["budget"]["arms"] == 8


def test_frozen_study_keeps_the_declared_family_and_nominal_power_assumptions():
    study = json.loads((STUDY / "study.json").read_text())
    primary, planning = study["primary"], study["planning"]
    assert primary["comparison_arms"] == ["fixed-range", "no-first-bet"]
    assert primary["contrast"] == "no-first-bet minus fixed-range"
    assert primary["main_question_experiment"] == "E0017"
    assert primary["family"] == ["E0015", "E0016", "E0017", "E0018"]
    assert primary["family_size"] == 4
    assert primary["family_alpha"] == 0.05
    normal = NormalDist()
    z = normal.inv_cdf(1 - primary["family_alpha"] / (2 * primary["family_size"]))
    assert primary["normal_critical_value"] == pytest.approx(z)
    assert primary["two_sided_interval_coverage"] == 0.9875
    assert "DEGENERATE_VARIANCE" in primary["degenerate_variance"]
    assert "uncorrected 95%" in primary["interpretation"]
    assert planning["alternative_bb_per_100"] == 40
    assert planning["paired_match_sd_assumption_bb_per_100"] == 200
    assert planning["target_power"] == 0.8
    required = math.ceil(
        (
            (z + normal.inv_cdf(planning["target_power"]))
            * planning["paired_match_sd_assumption_bb_per_100"]
            / planning["alternative_bb_per_100"]
        )
        ** 2
    )
    assert planning["required_matches_approx"] == required == 279
    n = planning["rounded_fixed_matches"]
    assert n == 300 and n >= required
    se = planning["paired_match_sd_assumption_bb_per_100"] / math.sqrt(n)
    assert planning["nominal_half_width_if_assumption_holds"] == pytest.approx(z * se)
    effect = planning["alternative_bb_per_100"] / se
    power = normal.cdf(effect - z) + normal.cdf(-effect - z)
    assert planning[
        "nominal_power_at_alternative_if_assumption_holds"
    ] == pytest.approx(power)


def test_frozen_match_streams_pair_within_opponents_and_are_fresh():
    frozen = programme.load(STUDY / "programme.json")
    current = set()
    for item in frozen.items:
        control, treatment = item.specs
        for match in range(control.stopping.max_matches):
            streams = match_seeds(control, match)
            assert streams == match_seeds(treatment, match)
            assert not current.intersection(streams.values())
            current.update(streams.values())
    assert len(current) == 4 * 300 * 3
    for path in (ROOT / "experiments").rglob("*.json"):
        if path.parent.name != "specs" or STUDY in path.parents:
            continue
        previous = load(path)
        for match in range(previous.stopping.max_matches):
            assert not current.intersection(match_seeds(previous, match).values())


def test_frozen_programme_plans_without_creating_evidence_or_starting_work(
    tmp_path, monkeypatch
):
    study = json.loads((STUDY / "study.json").read_text())
    source = supervisor.source_state()
    source["git_head"] = study["source_sha"]
    source["policy_revision"] = study["policy_revision"]
    monkeypatch.setattr(supervisor, "source_state", lambda: source)
    monkeypatch.setattr(supervisor.scheduler, "available_mib", lambda: 4096)
    root = tmp_path / "untouched"
    with (
        patch.object(supervisor.scheduler, "run", side_effect=AssertionError("run")),
        patch.object(
            supervisor.analysis, "analyze", side_effect=AssertionError("analyze")
        ),
    ):
        planned = supervisor.plan(programme.load(STUDY / "programme.json"), root)
    assert not root.exists()
    for item in planned["items"]:
        assert item["status"] == "PENDING"
        assert item["intended_action"] == "RUN"
        assert item["completed_shards"] == item["running_runs"] == 0
        assert item["pending_shards"] == 60
