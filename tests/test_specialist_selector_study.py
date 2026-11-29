"""Freeze selector development authority and the prospective macro objective."""

import fnmatch
import json
import math
import subprocess
import sys
import tarfile
from dataclasses import asdict
from statistics import NormalDist
from unittest.mock import patch

import pytest

from sleight_of_hand.experiments import campaign, programme, runner, supervisor
from sleight_of_hand.experiments.model import canonical, sha256
from sleight_of_hand.experiments.platforms.local import build_soh
from sleight_of_hand.experiments.spec import SeedPolicy, dump, load
from sleight_of_hand.holdem import specialist
from sleight_of_hand.holdem.preflop import DEFAULT_PREFLOP
from tests.test_specialist_benchmark import (
    OPPONENTS,
    ROOT,
    registered_specs,
    registry_files,
    streams,
)
from tests.test_specialist_benchmark import (
    reserved_streams as historical_reserved_streams,
)

STUDY = ROOT / "experiments/specialist-selector-v1"
CONFIRMATION = ROOT / "experiments/specialist-selector-v1-confirmation"
EVIDENCE_LOCK = (
    "sha256:aa7fde4cd065dcb6fbd1e7d0675a9255e1b385ad4a92c6e98847258690a15032"
)
CONFIRMATION_PROGRAMME = (
    "sha256:88ec8c5aff5ed9b565495518f2053005b41c62810855edf03fe44bb56ca5ba3f"
)
ARMS = ("canonical", "uniform-value", "range-value", "range-sharp", "selector")
PATTERNS = [
    "bots/chipzen/*.py",
    "bots/chipzen/requirements.txt",
    "sleight_of_hand/**/*.py",
    "sleight_of_hand/*.py",
    "pyproject.toml",
    "uv.lock",
]


def metadata():
    return json.loads((STUDY / "study.json").read_text())


def approved_spec_hashes(confirmation=CONFIRMATION):
    study = metadata()
    development = programme.load(STUDY / "programme.json")
    assert development.digest == study["development"]["programme_digest"]
    result = {s.spec_hash for item in development.items for s in item.specs}
    if not confirmation.exists():
        return result
    lock_path = confirmation / "evidence-lock.json"
    lock = json.loads(lock_path.read_text())
    handoff = json.loads((confirmation / "handoff.json").read_text())
    assert "sha256:" + sha256(canonical(lock)) == EVIDENCE_LOCK
    assert handoff["evidence_lock_hash"] == EVIDENCE_LOCK
    assert sha256(lock_path.read_bytes()) == handoff["evidence_lock_file_sha256"]
    assert lock["audit"] == "PASS"
    assert handoff["authority"] == "CONFIRMATION_ONLY"
    assert (
        lock["study_hash"]
        == handoff["development_study_hash"]
        == ("sha256:" + sha256(canonical(study)))
    )
    assert (
        lock["programme_digest"]
        == handoff["development_programme_digest"]
        == development.digest
    )
    for key in ("rule_hash", "library_hash", "source_sha", "policy_revision"):
        assert lock[key] == handoff[key] == study[key]
    assert (
        lock["evaluation_revision"]
        == handoff["evaluation_revision"]
        == study["evaluation_integrity"]["evaluation_revision"]
    )
    for key in ("root", "assignment", "development_experiments", "arms", "budget"):
        assert handoff[key] == study["confirmation"][key]
    for key in ("resources", "primary", "planning", "total_budget"):
        assert handoff[key] == study[key]
    approved = programme.load(confirmation / "programme.json")
    assert approved.digest == handoff["programme_digest"] == CONFIRMATION_PROGRAMME
    result.update(s.spec_hash for item in approved.items for s in item.specs)
    return result


def reserved_streams():
    result = set()
    study = metadata()
    for stage in ("development", "confirmation"):
        phase = study[stage]
        count = phase["budget"]["matches_per_arm_per_opponent"]
        for base in phase["base_seeds"].values():
            values = [
                SeedPolicy(base).derive(role, match)
                for match in range(count)
                for role in ("soh", "opponent", "deck")
            ]
            assert len(set(values)) == count * 3
            assert not result.intersection(values)
            result.update(values)
    return result


def assert_evaluation_pin(directory, study):
    source = study["source_sha"]
    integrity = study["evaluation_integrity"]
    listed = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", source], cwd=ROOT, text=True
    ).splitlines()
    paths = {
        name
        for name in listed
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in PATTERNS)
    }
    assert integrity["source_patterns"] == PATTERNS
    assert len(paths) == integrity["file_count"] == 80
    contents = {
        name: subprocess.check_output(["git", "show", f"{source}:{name}"], cwd=ROOT)
        for name in paths
    }
    material = b"".join(
        name.encode() + b"\0" + contents[name].replace(b"\r\n", b"\n") + b"\0"
        for name in sorted(paths)
    )
    assert "sha256:" + sha256(material) == integrity["evaluation_revision"]
    if runner.policy_revision(directory) == study["policy_revision"]:
        present = {
            p.relative_to(directory).as_posix()
            for pattern in PATTERNS
            for p in directory.glob(pattern)
            if p.is_file()
        }
        assert present == paths
        for name in paths:
            assert (directory / name).read_bytes() == contents[name], name


def test_rule_and_library_match_the_committed_runtime_without_name_dispatch():
    study = metadata()
    rule = json.loads((STUDY / "rule.json").read_text())
    library = json.loads((STUDY / "library.json").read_text())
    assert study["rule_hash"] == "sha256:" + sha256(canonical(rule))
    assert study["library_hash"] == "sha256:" + sha256(canonical(library))
    assert rule["routing"] == specialist.rule_contract()
    assert rule["schema_version"] == library["schema_version"] == 1
    assert rule["scope"] == "heuristic closed-catalogue policy routing"
    assert rule["count_invariants"] == {
        "same_denominator_within_each_family": True,
        "family_successes_sum_to_denominator": True,
        "total_opportunities_at_most_completed_hands": True,
        "completed_hands": "validated match-local completed hands only",
    }
    assert rule["fallback"] == "canonical"
    assert rule["qualifying_profile_count_required"] == 1
    assert rule["cumulative_counts"] is True
    assert (
        rule["confidence_bounds"] is rule["hysteresis"] is rule["forgetting"] is False
    )
    assert rule["change_detector"] is False
    assert rule["telemetry"]["history_limit"] == specialist.MAX_BOUNDARIES == 1024
    assert rule["telemetry"]["aggregate_assignment_reasons"] is True
    assert rule["telemetry"]["switch_counter"] == "boundary_assignment_switches"
    assert "one-way canonical quarantine" in rule["lifecycle"]["emergency_fallback"]
    assert "explicit different-scope match_start" in rule["lifecycle"]["reset"]
    assert "not opponent classification" in rule["interpretation"]
    assert tuple(library["policy_configs"]) == ARMS
    common = {
        "opponent_memory": True,
        "samples": 128,
        "historical_prior": None,
        "safe_exploit": False,
        "adaptive_range_equity": False,
        "skip_first_bet_narrowing": False,
    }
    for profile in specialist.PROFILES:
        assert library["policy_configs"][profile.name] == {
            **common,
            **profile.to_dict(),
            "specialist_selector": False,
        }
    assert library["policy_configs"]["selector"] == {
        **library["policy_configs"]["canonical"],
        "specialist_selector": True,
    }
    assert "not card independence" in library["interpretation"]


def test_all_twenty_native_specs_use_the_same_five_arms_and_fixed_horizons():
    study = metadata()
    library = json.loads((STUDY / "library.json").read_text())
    approved = programme.load(STUDY / "programme.json")
    assert approved.digest == study["development"]["programme_digest"]
    assert (approved.workers, approved.min_free_mib) == (2, 1024)
    assert not approved.campaigns
    assert [item.experiment_id for item in approved.items] == [
        "E0027",
        "E0028",
        "E0029",
        "E0030",
    ]
    platform = load(
        ROOT / "experiments/first-bet-knockout-v1/specs/E0015-fixed-range.json"
    ).platform_config
    totals = {"arms": 0, "matches": 0, "hands": 0, "shards": 0}
    paths = set()
    for item, opponent in zip(approved.items, OPPONENTS):
        assert item.governance == "LOCAL_APPROVED" and not item.depends_on
        assert study["development"]["assignment"][item.experiment_id] == opponent
        assert tuple(spec.arm for spec in item.specs) == ARMS
        control = item.specs[0].to_dict()
        for spec in item.specs:
            assert spec.policy_config == library["policy_configs"][spec.arm]
            assert {
                key for key, value in spec.to_dict().items() if value != control[key]
            } <= {"arm", "policy_config"}
            assert spec.source_sha == study["source_sha"]
            assert spec.policy_revision == study["policy_revision"]
            assert spec.created_at == study["created_at"]
            assert spec.platform == "local" and spec.platform_config == platform
            assert spec.provenance.value == "LOCAL_SELFPLAY"
            assert spec.metrics == ("behavior", "outcome")
            assert len(spec.opponent_cohort) == 1
            assert spec.opponent_cohort[0].key == opponent
            assert spec.opponent_cohort[0].kind == "script"
            assert spec.seed_policy.common_random_numbers
            assert (
                spec.seed_policy.base_seed
                == study["development"]["base_seeds"][item.experiment_id]
            )
            assert spec.stopping.min_matches == spec.stopping.max_matches == 40
            assert spec.stopping.min_hands == spec.stopping.max_hands == 16000
            assert spec.stopping.hands_per_match == 400
            assert spec.stopping.matches_per_shard == 10
            assert spec.stopping.evaluation_interval_matches == 40
            assert spec.stopping.early_stopping == "none"
            path = STUDY / "specs" / f"{spec.experiment_id}-{spec.arm}.json"
            paths.add(path)
            assert path.read_bytes() == dump(spec)
            bot = build_soh(spec.policy_config, 17)
            assert asdict(bot.params) == spec.policy_config["params"]
            assert bot.range_equity == spec.policy_config["range_equity"]
            assert (bot.specialist_selector is not None) == (spec.arm == "selector")
            assert bot.preflop_config == DEFAULT_PREFLOP and bot.samples == 128
            assert bot.range_diagnostics is None and bot.opponent_memory is not None
            totals["arms"] += 1
            totals["matches"] += spec.stopping.max_matches
            totals["hands"] += spec.stopping.max_hands
            totals["shards"] += len(spec.stopping.shards())
    assert paths == set((STUDY / "specs").glob("*.json"))
    assert totals == {"arms": 20, "matches": 800, "hands": 320000, "shards": 80}


def test_confirmation_objective_and_budgets_are_frozen_without_execution_authority():
    study = metadata()
    development, confirmation = study["development"], study["confirmation"]
    assert development["authority"] == "DEVELOPMENT_ONLY"
    assert confirmation["authority"] == "RESERVED_ONLY"
    assert confirmation["assignment"] == dict(
        zip(("E0031", "E0032", "E0033", "E0034"), OPPONENTS)
    )
    assert confirmation["development_experiments"] == dict(
        zip(confirmation["assignment"], development["assignment"])
    )
    assert confirmation["arms"] == list(ARMS)
    assert confirmation["budget"] == {
        "experiments": 4,
        "arms": 20,
        "matches_per_arm_per_opponent": 220,
        "hands_per_match": 400,
        "matches_per_shard": 10,
        "matches": 4400,
        "hands": 1760000,
        "shards": 440,
    }
    for phase in (development, confirmation):
        budget = phase["budget"]
        assert (
            budget["matches"] == budget["arms"] * budget["matches_per_arm_per_opponent"]
        )
        assert budget["hands"] == budget["matches"] * budget["hands_per_match"]
        assert budget["shards"] == budget["matches"] // budget["matches_per_shard"]
    assert study["total_budget"] == {
        "arms": 40,
        "matches": 5200,
        "hands": 2080000,
        "shards": 520,
    }
    for key, total in study["total_budget"].items():
        assert total == development["budget"][key] + confirmation["budget"][key]
    assert "Do not retune v1" in development["revision_rule"]
    assert "separately reviewed version" in confirmation["decision_gate"]
    assert set(STUDY.iterdir()) == {
        STUDY / name
        for name in (
            "rule.json",
            "library.json",
            "study.json",
            "programme.json",
            "specs",
        )
    }
    assert len(list(STUDY.rglob("*.json"))) == 24
    assert not list((STUDY / "specs").glob("E003[1-4]-*.json"))
    primary, planning = study["primary"], study["planning"]
    assert primary["stage"] == "confirmation"
    assert primary["family"] == list(ARMS[:4])
    assert primary["contrast"] == "selector minus each baseline"
    assert primary["opponent_weights"] == dict.fromkeys(OPPONENTS, 0.25)
    assert primary["block_index"] == "match_index"
    assert primary["block_difference"] == (
        "D[b,j] = 0.25 * sum_o(Y[selector,o,b] - Y[j,o,b])"
    )
    assert primary["standard_error"] == "sample_sd(D[:,j], ddof=1) / sqrt(n)"
    assert primary["required_complete_blocks"] == 220
    assert primary["include_cold_start_and_quarantine_hands"] is True
    assert primary["missing_blocks"] == "Stop without an inferential verdict."
    assert primary["family_size"] == len(primary["family"]) == 4
    assert primary["family_alpha"] == 0.05
    assert primary["correction"] == "Bonferroni"
    assert primary["two_sided_interval_coverage"] == 0.9875
    assert "all four corrected lower bounds exceed zero" in primary["success"]
    assert "positive sample variance" in primary["success"]
    assert "DEGENERATE_VARIANCE" in primary["degenerate_variance"]
    assert "diagnostic only" in primary["statistical_authority"]
    assert primary["per_opponent_results"] == "descriptive"
    normal = NormalDist()
    z = normal.inv_cdf(1 - 0.05 / (2 * 4))
    assert primary["normal_critical_value"] == pytest.approx(z)
    assert planning["alternative_bb_per_100"] == 50
    assert planning["macro_block_sd_assumption_bb_per_100"] == 200
    assert planning["target_power_per_contrast"] == 0.8
    required = math.ceil(((z + normal.inv_cdf(0.8)) * 200 / 50) ** 2)
    assert planning["required_blocks_approx"] == required == 179
    assert planning["rounded_fixed_blocks"] == 220
    se = 200 / math.sqrt(220)
    assert planning["nominal_half_width_if_assumption_holds"] == pytest.approx(z * se)
    assert planning["nominal_power_per_contrast_if_assumption_holds"] == pytest.approx(
        normal.cdf(50 / se - z) + normal.cdf(-50 / se - z)
    )
    assert "unvalidated" in planning["assumption_note"]
    assert "not joint" in planning["power_note"]


def test_role_streams_pair_within_opponents_and_are_fresh_across_both_stages():
    study = metadata()
    approved = programme.load(STUDY / "programme.json")
    assert list(study["development"]["base_seeds"].values()) == list(
        range(2026112901, 2026112905)
    )
    assert list(study["confirmation"]["base_seeds"].values()) == list(
        range(2026112911, 2026112915)
    )
    for item in approved.items:
        for match in range(40):
            expected = runner.match_seeds(item.specs[0], match)
            assert all(
                runner.match_seeds(spec, match) == expected for spec in item.specs
            )
    current = reserved_streams()
    assert len(current) == 3120
    assert not current.intersection(historical_reserved_streams())
    identities = approved_spec_hashes()
    for path in (ROOT / "experiments").rglob("*.json"):
        if path.parent.name == "specs":
            spec = load(path)
            if spec.spec_hash not in identities:
                assert not current.intersection(streams(spec)), path
    for path in (ROOT / "experiments").glob("O*.json"):
        assert not current.intersection(campaign.streams(campaign.load(path))), path
    before = {str(p): registry_files(p) for p in ROOT.glob("runs*/index.sqlite")}
    for spec in registered_specs(ROOT):
        if spec.spec_hash not in identities:
            assert not current.intersection(streams(spec)), spec.spec_hash
    assert before == {
        str(p): registry_files(p) for p in ROOT.glob("runs*/index.sqlite")
    }


def test_full_evaluation_pin_reconstructs_immutable_blobs_and_guards_the_live_epoch():
    study = metadata()
    assert_evaluation_pin(ROOT, study)
    assert "only policy_revision" in study["evaluation_integrity"]["enforcement"]
    assert "not per-run" in study["evaluation_integrity"]["attestation"]


def test_same_epoch_measurement_drift_cannot_reuse_the_evaluation_pin(tmp_path):
    study = metadata()
    directory = tmp_path / "source"
    directory.mkdir()
    archive = tmp_path / "source.tar"
    with archive.open("wb") as stream:
        subprocess.run(
            ["git", "archive", study["source_sha"]], cwd=ROOT, stdout=stream, check=True
        )
    with tarfile.open(archive) as stream:
        stream.extractall(directory, filter="data")
    assert runner.policy_revision(directory) == study["policy_revision"]
    assert_evaluation_pin(directory, study)
    path = directory / "sleight_of_hand/experiments/normalization.py"
    path.write_bytes(path.read_bytes() + b"\n")
    assert runner.policy_revision(directory) == study["policy_revision"]
    with pytest.raises(AssertionError):
        assert_evaluation_pin(directory, study)


@pytest.mark.parametrize("stale", [False, True])
def test_planning_is_read_only_and_refuses_a_mismatched_policy_epoch(
    tmp_path, monkeypatch, stale
):
    study = metadata()
    approved = programme.load(STUDY / "programme.json")
    root = tmp_path / "not-created"
    source = supervisor.source_state()
    source["policy_revision"] = (
        "sha256:" + "f" * 64 if stale else study["policy_revision"]
    )
    monkeypatch.setattr(supervisor, "source_state", lambda: source)
    monkeypatch.setattr(supervisor.scheduler, "available_mib", lambda: 4096)
    with (
        patch.object(supervisor.scheduler, "run", side_effect=AssertionError("run")),
        patch.object(
            supervisor.analysis, "analyze", side_effect=AssertionError("analyze")
        ),
    ):
        planned = supervisor.plan(approved, root)
    assert not root.exists() and len(planned["items"]) == 4
    for item in planned["items"]:
        assert item["status"] == ("REQUIRES_REVIEW" if stale else "PENDING")
        assert item["intended_action"] == ("REVIEW" if stale else "RUN")
        assert item["pending_shards"] == 20
        assert item["completed_shards"] == item["running_runs"] == 0
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sleight_of_hand.experiments.cli",
            "status",
            "--programme",
            str(STUDY / "programme.json"),
            "--root",
            str(root),
            "--json",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert [i["experiment"] for i in json.loads(result.stdout)["items"]] == [
        i.experiment_id for i in approved.items
    ]
    assert not root.exists()
