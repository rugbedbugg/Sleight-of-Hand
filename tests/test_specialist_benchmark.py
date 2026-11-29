"""Fixed specialist catalogue, prospective selection and held-out contracts."""

import fnmatch
import json
import math
import sqlite3
import subprocess
import sys
import tarfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import pytest

from sleight_of_hand.experiments import campaign, programme, runner, supervisor
from sleight_of_hand.experiments.model import canonical, sha256
from sleight_of_hand.experiments.platforms.local import build_soh
from sleight_of_hand.experiments.spec import ExperimentSpec, SeedPolicy, dump, load
from sleight_of_hand.policy.heuristic import DEFAULT_PARAMS, PolicyParams

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/specialist-benchmark-v1"
CONFIRMATION = ROOT / "experiments/specialist-benchmark-v1-confirmation"
SOURCE = "290b26e5ea01a6360dee7071f82fb30de6475e9c"
FROZEN = "8cdd6d53decca79147b01db2bcc1f4c5469ccec4"
CONFIRMATION_FROZEN = "754444d3f3af80d94215cfd896f5b6342a352af1"
OPPONENTS = ("wide_value_bettor", "tag_simple", "random_legal", "calling_station")
PROFILES = {
    "profile-value": (0.5, 1 / 3, 0.0, 1.0, 16.0),
    "profile-pressure": (0.5, 0.35, 0.25, 0.95, 12.0),
    "profile-tight": (0.6, 0.4, 0.05, 0.75, 12.0),
    "profile-sharp": (0.55, 0.35, 0.15, 0.8, 16.0),
}


def metadata():
    return json.loads((STUDY / "study.json").read_text())


def approved_spec_hashes():
    study = metadata()
    authorities = [(STUDY / "programme.json", study["development"]["programme_digest"])]
    if (CONFIRMATION / "handoff.json").exists():
        handoff = json.loads((CONFIRMATION / "handoff.json").read_text())
        lock = json.loads((CONFIRMATION / "winner-lock.json").read_text())
        assert handoff["development_study_hash"] == "sha256:" + sha256(canonical(study))
        assert handoff["winner_lock_hash"] == "sha256:" + sha256(canonical(lock))
        authorities.append(
            (CONFIRMATION / "programme.json", handoff["programme_digest"])
        )
    result = set()
    for path, digest in authorities:
        approved = programme.load(path)
        assert approved.digest == digest
        result.update(s.spec_hash for item in approved.items for s in item.specs)
    return result


def historical_specs(root):
    approved = approved_spec_hashes()
    return [spec for spec in registered_specs(root) if spec.spec_hash not in approved]


def streams(spec):
    return {
        seed
        for match in range(spec.stopping.max_matches)
        for seed in runner.match_seeds(spec, match).values()
    }


def reserved_streams():
    study = metadata()
    result = set()
    for phase in ("development", "confirmation"):
        count = study[phase]["budget"]["matches_per_arm_per_opponent"]
        for base in study[phase]["base_seeds"].values():
            seeds = [
                SeedPolicy(base).derive(role, match)
                for match in range(count)
                for role in ("soh", "opponent", "deck")
            ]
            assert len(set(seeds)) == count * 3
            assert not result.intersection(seeds)
            result.update(seeds)
    return result


def registry_files(path):
    result = {}
    for suffix in ("", "-wal", "-shm", "-journal"):
        entry = path.with_name(path.name + suffix)
        if not entry.exists():
            continue
        before = entry.stat()
        content = entry.read_bytes()
        after = entry.stat()
        fields = (
            "st_dev",
            "st_ino",
            "st_mode",
            "st_nlink",
            "st_uid",
            "st_gid",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
        left, right = [
            tuple(getattr(stat, field) for field in fields) for stat in (before, after)
        ]
        if left != right:
            raise RuntimeError("historical registry changed during inspection")
        result[suffix] = {
            "metadata": right,
            "size": after.st_size,
            "sha256": sha256(content),
        }
    return result


def registered_specs(root):
    for path in sorted(root.glob("runs*/index.sqlite")):
        before = registry_files(path)
        if any(
            before.get(suffix, {}).get("size", 0) for suffix in ("-wal", "-journal")
        ):
            raise ValueError("historical registry needs checkpoint or recovery")
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("historical registry is corrupt or needs recovery")
            if db.execute(
                "SELECT 1 FROM runs WHERE status = 'RUNNING' LIMIT 1"
            ).fetchone():
                raise ValueError("historical registry has unfinished work")
            specs = [
                ExperimentSpec.from_dict(json.loads(text))
                for (text,) in db.execute("SELECT spec_json FROM specs")
            ]
        if before != registry_files(path):
            raise RuntimeError("historical registry changed during immutable read")
        yield from specs


def test_catalogue_freezes_four_complete_unclipped_vectors_and_range_assignments():
    catalogue = json.loads((STUDY / "catalogue.json").read_text())
    assert metadata()["catalogue_hash"] == "sha256:" + sha256(canonical(catalogue))
    assert catalogue["catalogue"] == STUDY.name
    assert catalogue["schema_version"] == 1
    assert catalogue["common_policy"] == {
        "opponent_memory": True,
        "samples": 128,
        "historical_prior": None,
        "safe_exploit": False,
        "adaptive_range_equity": False,
    }
    assert catalogue["reference_params"] == asdict(DEFAULT_PARAMS)
    assert set(catalogue["profiles"]) == set(PROFILES)
    for arm, values in catalogue["profiles"].items():
        params = PolicyParams(**values)
        assert params.as_tuple() == PROFILES[arm]
        assert params.clipped() == params
    assert catalogue["canonical_range"] == {
        "range_equity": False,
        "skip_first_bet_narrowing": False,
    }
    assert tuple(catalogue["opponents"]) == OPPONENTS
    for opponent, config in catalogue["opponents"].items():
        assert config["candidate_range"] == {
            "range_equity": opponent in OPPONENTS[:2],
            "skip_first_bet_narrowing": False,
        }
        assert config["incumbent_range"] == {
            "range_equity": True,
            "skip_first_bet_narrowing": opponent == "random_legal",
        }
    assert "sigmoid tail" in catalogue["behavior_note"]
    assert "Do not dispatch runtime strategy" in catalogue["construction"]


def test_development_specs_bind_catalogue_native_hashes_and_full_fixed_horizons():
    study = metadata()
    catalogue = json.loads((STUDY / "catalogue.json").read_text())
    approved = programme.load(STUDY / "programme.json")
    assert approved.digest == study["development"]["programme_digest"]
    assert (approved.workers, approved.min_free_mib) == (2, 1024)
    assert not approved.campaigns
    assert (
        [i.experiment_id for i in approved.items]
        == list(study["development"]["assignment"])
        == ["E0019", "E0020", "E0021", "E0022"]
    )
    platform = load(
        ROOT / "experiments/first-bet-knockout-v1/specs/E0015-fixed-range.json"
    ).platform_config
    totals = {"matches": 0, "hands": 0, "shards": 0}
    paths = set()
    for opponent, item in zip(OPPONENTS, approved.items):
        assert study["development"]["assignment"][item.experiment_id] == opponent
        assert item.governance == "LOCAL_APPROVED"
        assert not item.depends_on
        assert {s.arm for s in item.specs} == {"canonical", "incumbent", *PROFILES}
        control = next(s for s in item.specs if s.arm == "canonical").to_dict()
        for spec in item.specs:
            expected_range = (
                catalogue["canonical_range"]
                if spec.arm == "canonical"
                else catalogue["opponents"][opponent][
                    "incumbent_range" if spec.arm == "incumbent" else "candidate_range"
                ]
            )
            assert spec.policy_config == {
                **catalogue["common_policy"],
                **expected_range,
                "params": catalogue["profiles"].get(
                    spec.arm, catalogue["reference_params"]
                ),
            }
            assert {k for k, v in spec.to_dict().items() if v != control[k]} <= {
                "arm",
                "policy_config",
            }
            assert spec.source_sha == study["source_sha"] == SOURCE
            assert spec.policy_revision == study["policy_revision"]
            assert spec.created_at == study["created_at"]
            assert spec.platform == "local"
            assert spec.platform_config == platform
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
            assert spec.policy_config_hash == "sha256:" + sha256(
                canonical(spec.policy_config)
            )
            totals["matches"] += spec.stopping.max_matches
            totals["hands"] += spec.stopping.max_hands
            totals["shards"] += len(spec.stopping.shards())
    assert paths == set((STUDY / "specs").glob("*.json"))
    assert len(paths) == study["development"]["budget"]["arms"] == 24
    assert totals == {"matches": 960, "hands": 384000, "shards": 96}
    assert all(study["development"]["budget"][k] == v for k, v in totals.items())


@pytest.mark.parametrize("identifier", ["E0019", "E0020", "E0021", "E0022"])
def test_local_adapter_receives_each_complete_profile_without_other_consumers(
    identifier,
):
    item = programme.load(STUDY / "programme.json").item(identifier)
    for spec in item.specs:
        config = spec.policy_config
        bot = build_soh(config, 17)
        assert asdict(bot.params) == config["params"]
        assert bot.samples == 128
        assert bot.opponent_memory is not None
        assert not bot.safe_exploit
        assert not bot.adaptive_range_equity
        assert bot.range_diagnostics is None
        assert bot.range_equity == config["range_equity"]
        assert bot.skip_first_bet_narrowing == config["skip_first_bet_narrowing"]
        assert (
            bot.range_estimator.config.skip_first_bet_narrowing
            == config["skip_first_bet_narrowing"]
        )


def test_selection_contract_requires_verified_complete_evidence_and_all_winner_locks():
    study = metadata()
    selection = study["development"]["selection"]
    assert selection["eligible_arms"] == sorted(PROFILES)
    assert selection["reference_arms"] == ["canonical", "incumbent"]
    assert selection["required_complete_arms_per_opponent"] == 6
    assert selection["required_matches_per_arm"] == 40
    assert selection["required_hands_per_match"] == 400
    assert selection["ranking"] == "highest unrounded mean per-match bb/100"
    assert selection["exact_tie_break"] == "lexicographically smallest arm"
    assert selection["reference_gate"] is False
    assert selection["inferential_claims"] is False
    assert selection["fail_closed"] == [
        "Require the full verified horizon for all six arms of every opponent.",
        "Reject missing, duplicate, corrupt or configuration-mismatched evidence.",
        "Verify raw and derived checksums, source provenance, actual role seeds, match IDs, hand counts and analysis receipts.",
        "Rank only the four declared candidates. Do not round means before ranking.",
        "Stop without selection if any required evidence or configuration check fails.",
    ]
    lock = selection["winner_lock"]
    assert lock["all_four_before_confirmation"] is True
    assert set(lock["record"]) == {
        "study_hash",
        "catalogue_hash",
        "programme_digest",
        "evaluation_revision",
        "development_root",
        "spec_hashes",
        "run_ids",
        "raw_and_derived_checksums",
        "analysis_receipt_identities",
        "unrounded_candidate_means",
        "selected_arm_per_opponent",
        "complete_selected_policy_configs",
        "selected_policy_config_hashes",
    }
    assert "unchanged into confirmation" in lock["requirement"]
    assert study["confirmation"]["authority"] == "RESERVED_ONLY"
    assert (
        "Do not create confirmation execution authority"
        in study["confirmation"]["preparation"]
    )
    assert not list((STUDY / "specs").glob("E002[3-6]-*.json"))
    assert set(STUDY.iterdir()) == {
        STUDY / name
        for name in ("catalogue.json", "study.json", "programme.json", "specs")
    }


def test_confirmation_family_power_and_combined_budget_are_prospective():
    study = metadata()
    development, confirmation = study["development"], study["confirmation"]
    assert confirmation["assignment"] == dict(
        zip(("E0023", "E0024", "E0025", "E0026"), OPPONENTS)
    )
    assert confirmation["development_experiments"] == dict(
        zip(confirmation["assignment"], development["assignment"])
    )
    assert confirmation["arms"] == ["canonical", "incumbent", "locked-candidate"]
    budget = confirmation["budget"]
    assert budget == {
        "experiments": 4,
        "arms": 12,
        "matches_per_arm_per_opponent": 220,
        "hands_per_match": 400,
        "matches_per_shard": 10,
        "matches": 2640,
        "hands": 1056000,
        "shards": 264,
    }
    for phase in (development, confirmation):
        b = phase["budget"]
        assert b["matches"] == b["arms"] * b["matches_per_arm_per_opponent"]
        assert b["hands"] == b["matches"] * b["hands_per_match"]
        assert b["shards"] == b["matches"] // b["matches_per_shard"]
    assert study["total_budget"] == {
        "arms": 36,
        "matches": 3600,
        "hands": 1440000,
        "shards": 360,
    }
    for key, total in study["total_budget"].items():
        assert total == development["budget"][key] + budget[key]
    primary, planning = study["primary"], study["planning"]
    assert primary["stage"] == "confirmation"
    assert primary["contrast"] == "locked candidate minus reference"
    assert primary["family"] == [
        [experiment, reference]
        for experiment in confirmation["assignment"]
        for reference in ("canonical", "incumbent")
    ]
    assert primary["family_size"] == len(primary["family"]) == 8
    assert primary["family_alpha"] == 0.05
    assert primary["correction"] == "Bonferroni"
    assert primary["two_sided_interval_coverage"] == 0.99375
    assert "DEGENERATE_VARIANCE" in primary["degenerate_variance"]
    assert "both corrected lower bounds exceed zero" in primary["validation_rule"]
    assert "diagnostic only" in primary["statistical_authority"]
    assert "global eight-contrast" in primary["statistical_authority"]
    normal = NormalDist()
    z = normal.inv_cdf(1 - primary["family_alpha"] / (2 * primary["family_size"]))
    assert primary["normal_critical_value"] == pytest.approx(z)
    assert planning["target_power_per_contrast"] == 0.8
    assert planning["normal_power_z"] == pytest.approx(normal.inv_cdf(0.8))
    assert planning["alternative_bb_per_100"] == 50
    assert planning["paired_match_sd_assumption_bb_per_100"] == 200
    required = math.ceil(((z + normal.inv_cdf(0.8)) * 200 / 50) ** 2)
    assert planning["required_matches_approx"] == required == 205
    assert planning["rounded_fixed_matches"] == 220 >= required
    se = 200 / math.sqrt(220)
    assert planning["nominal_half_width_if_assumption_holds"] == pytest.approx(z * se)
    power = normal.cdf(50 / se - z) + normal.cdf(-50 / se - z)
    assert planning["nominal_power_per_contrast_if_assumption_holds"] == pytest.approx(
        power
    )
    assert "unvalidated" in planning["assumption_note"]
    assert "not an economic acceptance threshold" in planning["threshold_note"]


def test_actual_role_match_streams_pair_and_reserve_disjoint_confirmation():
    study = metadata()
    approved = programme.load(STUDY / "programme.json")
    assert list(study["development"]["base_seeds"].values()) == list(
        range(2026112801, 2026112805)
    )
    assert list(study["confirmation"]["base_seeds"].values()) == list(
        range(2026112811, 2026112815)
    )
    for item in approved.items:
        control, *others = item.specs
        for match in range(40):
            expected = runner.match_seeds(control, match)
            assert all(runner.match_seeds(s, match) == expected for s in others)
    current = reserved_streams()
    approved = approved_spec_hashes()
    assert len(current) == 4 * (40 + 220) * 3 == 3120
    for path in (ROOT / "experiments").rglob("*.json"):
        if path.parent.name == "specs":
            spec = load(path)
            if spec.spec_hash not in approved:
                assert not current.intersection(streams(spec)), path
    for path in sorted((ROOT / "experiments").glob("O*.json")):
        assert not current.intersection(campaign.streams(campaign.load(path))), path


def test_available_historical_registries_have_no_reserved_stream_collisions():
    current = reserved_streams()
    for spec in historical_specs(ROOT):
        assert not current.intersection(streams(spec)), spec.spec_hash


@pytest.mark.parametrize(
    "directory",
    [
        "runs-specialist-benchmark-v1-development",
        "runs-specialist-benchmark-v1-developmen",
    ],
)
def test_registry_exemptions_use_exact_approved_identity_not_root_or_experiment(
    tmp_path, directory
):
    path = tmp_path / directory / "index.sqlite"
    path.parent.mkdir()
    original = load(STUDY / "specs/E0019-profile-value.json")
    value = original.to_dict()
    value["seed_policy"]["base_seed"] += 1
    modified = ExperimentSpec.from_dict(value)
    assert modified.experiment_id == original.experiment_id
    assert modified.arm == original.arm and modified.spec_hash != original.spec_hash
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE specs (spec_json TEXT NOT NULL)")
        db.execute("CREATE TABLE runs (status TEXT NOT NULL)")
        db.executemany(
            "INSERT INTO specs VALUES (?)",
            [(canonical(s.to_dict()).decode(),) for s in (original, modified)],
        )
        db.commit()
    assert list(registered_specs(tmp_path)) == [original, modified]
    assert historical_specs(tmp_path) == [modified]


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_registry_reader_preserves_checkpointed_indexes_and_existing_metadata(
    tmp_path, journal_mode
):
    assert list(registered_specs(tmp_path)) == []
    path = tmp_path / "runs-example/index.sqlite"
    path.parent.mkdir()
    spec = load(ROOT / "experiments/specs/E0003-canonical.json")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(f"PRAGMA journal_mode = {journal_mode}").fetchone() == (
            journal_mode,
        )
        db.execute("CREATE TABLE specs (spec_json TEXT NOT NULL)")
        db.execute("CREATE TABLE runs (status TEXT NOT NULL)")
        db.execute(
            "INSERT INTO specs VALUES (?)", (canonical(spec.to_dict()).decode(),)
        )
        db.commit()
        if journal_mode == "wal":
            assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
            assert path.with_name("index.sqlite-wal").stat().st_size == 0
            assert path.with_name("index.sqlite-shm").stat().st_size > 0
        before = registry_files(path)
        assert list(registered_specs(tmp_path)) == [spec]
        assert before == registry_files(path)
        if journal_mode == "delete":
            assert set(before) == {""}


def test_registry_reader_rejects_outstanding_wal_without_opening_sqlite(tmp_path):
    path = tmp_path / "runs-example/index.sqlite"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("PRAGMA wal_autocheckpoint = 0")
        db.execute("CREATE TABLE specs (spec_json TEXT NOT NULL)")
        db.execute("CREATE TABLE runs (status TEXT NOT NULL)")
        db.commit()
        assert db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone() == (0, 0, 0)
        spec = load(ROOT / "experiments/specs/E0003-canonical.json")
        db.execute(
            "INSERT INTO specs VALUES (?)", (canonical(spec.to_dict()).decode(),)
        )
        db.commit()
        before = registry_files(path)
        assert before["-wal"]["size"] > 0
        with (
            patch.object(sqlite3, "connect", side_effect=AssertionError("unsafe open")),
            pytest.raises(ValueError, match="checkpoint or recovery"),
        ):
            list(registered_specs(tmp_path))
        assert before == registry_files(path)


@pytest.mark.parametrize("unsafe", ["journal", "corrupt", "running"])
def test_registry_reader_fails_closed_on_recovery_corruption_or_active_work(
    tmp_path, unsafe
):
    path = tmp_path / "runs-example/index.sqlite"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE specs (spec_json TEXT NOT NULL)")
        db.execute("CREATE TABLE runs (status TEXT NOT NULL)")
        if unsafe == "running":
            db.execute("INSERT INTO runs VALUES ('RUNNING')")
        db.commit()
    if unsafe == "journal":
        path.with_name("index.sqlite-journal").write_bytes(b"pending recovery")
    if unsafe == "corrupt":
        path.write_bytes(b"corrupt index")
    before = registry_files(path)
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        list(registered_specs(tmp_path))
    assert before == registry_files(path)


@pytest.mark.parametrize("changed", ["database", "wal", "shm"])
def test_registry_reader_rejects_concurrent_changes_before_yielding_specs(
    tmp_path, monkeypatch, changed
):
    path = tmp_path / "runs-example/index.sqlite"
    path.parent.mkdir()
    spec = load(ROOT / "experiments/specs/E0003-canonical.json")
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE specs (spec_json TEXT NOT NULL)")
        db.execute("CREATE TABLE runs (status TEXT NOT NULL)")
        db.execute(
            "INSERT INTO specs VALUES (?)", (canonical(spec.to_dict()).decode(),)
        )
        db.commit()
    connect = sqlite3.connect

    def concurrent_writer(*args, **kwargs):
        db = connect(*args, **kwargs)
        if changed == "database":
            path.touch()
        else:
            path.with_name(f"index.sqlite-{changed}").write_bytes(b"concurrent writer")
        return db

    monkeypatch.setattr(sqlite3, "connect", concurrent_writer)
    with pytest.raises(RuntimeError, match="changed during immutable read"):
        next(registered_specs(tmp_path))


def assert_evaluation_pin(directory, study):
    integrity = study["evaluation_integrity"]
    patterns = integrity["source_patterns"]
    pinned = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", SOURCE], cwd=ROOT, text=True
    ).splitlines()
    expected = {
        path for path in pinned if any(fnmatch.fnmatchcase(path, g) for g in patterns)
    }
    assert len(expected) == integrity["file_count"] == 79
    contents = {
        path: subprocess.check_output(["git", "show", f"{SOURCE}:{path}"], cwd=ROOT)
        for path in expected
    }
    material = b"".join(
        path.encode() + b"\0" + contents[path].replace(b"\r\n", b"\n") + b"\0"
        for path in sorted(expected)
    )
    assert integrity["evaluation_revision"] == "sha256:" + sha256(material)
    if runner.policy_revision(directory) == study["policy_revision"]:
        actual = {
            p.relative_to(directory).as_posix()
            for pattern in patterns
            for p in directory.glob(pattern)
            if p.is_file()
        }
        assert actual == expected
        for path in expected:
            assert (directory / path).read_bytes() == contents[path], path
    return expected


def test_full_evaluation_source_pin_includes_dealer_opponents_and_measurement():
    study = metadata()
    assert study["evaluation_integrity"]["source_patterns"] == [
        "bots/chipzen/*.py",
        "bots/chipzen/requirements.txt",
        "sleight_of_hand/**/*.py",
        "sleight_of_hand/*.py",
        "pyproject.toml",
        "uv.lock",
    ]
    pinned = assert_evaluation_pin(ROOT, study)
    assert {
        "sleight_of_hand/experiments/platforms/local.py",
        "sleight_of_hand/experiments/normalization.py",
        "sleight_of_hand/experiments/metrics.py",
        "sleight_of_hand/experiments/analysis.py",
        "sleight_of_hand/experiments/runner.py",
        "bots/chipzen/bot.py",
        "uv.lock",
    } <= pinned
    assert "only policy_revision" in study["evaluation_integrity"]["enforcement"]


def test_same_policy_epoch_still_rejects_measurement_only_source_drift(tmp_path):
    archive = tmp_path / "source.tar"
    directory = tmp_path / "source"
    directory.mkdir()
    with archive.open("wb") as stream:
        subprocess.run(["git", "archive", SOURCE], cwd=ROOT, stdout=stream, check=True)
    with tarfile.open(archive) as stream:
        stream.extractall(directory, filter="data")
    study = metadata()
    assert runner.policy_revision(directory) == study["policy_revision"]
    assert_evaluation_pin(directory, study)
    path = directory / "sleight_of_hand/experiments/normalization.py"
    path.write_bytes(path.read_bytes() + b"\n")
    assert runner.policy_revision(directory) == study["policy_revision"]
    with pytest.raises(AssertionError):
        assert_evaluation_pin(directory, study)


def test_historical_study_inputs_remain_unchanged():
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            SOURCE,
            "--",
            "experiments",
            ":(exclude)experiments/specialist-benchmark-v1",
            ":(exclude)experiments/specialist-benchmark-v1-confirmation",
            ":(exclude)experiments/specialist-selector-v1",
            ":(exclude)experiments/specialist-selector-v1-confirmation",
        ],
        cwd=ROOT,
        check=True,
    )
    for directory, commit, count in (
        (STUDY, FROZEN, 27),
        (CONFIRMATION, CONFIRMATION_FROZEN, 15),
    ):
        paths = sorted(directory.rglob("*.json"))
        assert len(paths) == count
        for path in paths:
            relative = path.relative_to(ROOT).as_posix()
            assert path.read_bytes() == subprocess.check_output(
                ["git", "show", f"{commit}:{relative}"], cwd=ROOT
            )


def test_development_plan_and_absolute_path_status_do_not_create_or_run_evidence(
    tmp_path, monkeypatch
):
    approved = programme.load(STUDY / "programme.json")
    root = tmp_path / "untouched"
    source = supervisor.source_state()
    source["policy_revision"] = metadata()["policy_revision"]
    monkeypatch.setattr(supervisor, "source_state", lambda: source)
    monkeypatch.setattr(supervisor.scheduler, "available_mib", lambda: 4096)
    with (
        patch.object(supervisor.scheduler, "run", side_effect=AssertionError("run")),
        patch.object(
            supervisor.analysis, "analyze", side_effect=AssertionError("analyze")
        ),
    ):
        planned = supervisor.plan(approved, root)
    assert not root.exists()
    for item in planned["items"]:
        assert item["status"] == "PENDING"
        assert item["intended_action"] == "RUN"
        assert item["completed_shards"] == item["running_runs"] == 0
        assert item["pending_shards"] == 24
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


@pytest.mark.parametrize("directory", [STUDY, CONFIRMATION])
def test_historical_programmes_refuse_execution_under_a_new_policy_epoch(
    tmp_path, monkeypatch, directory
):
    source = supervisor.source_state()
    source["policy_revision"] = "sha256:" + "f" * 64
    monkeypatch.setattr(supervisor, "source_state", lambda: source)
    monkeypatch.setattr(supervisor.scheduler, "available_mib", lambda: 4096)
    root = tmp_path / "not-created"
    with patch.object(supervisor.scheduler, "run", side_effect=AssertionError("run")):
        planned = supervisor.plan(programme.load(directory / "programme.json"), root)
    assert not root.exists()
    for item in planned["items"]:
        assert item["status"] == "REQUIRES_REVIEW"
        assert item["intended_action"] == "REVIEW"
        assert item["policy_state"] == "STALE_REQUIRES_REVIEW"
