"""Locked development identities and prospective specialist confirmation."""

import copy
import json
import sqlite3
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from sleight_of_hand.experiments import programme, runner, supervisor
from sleight_of_hand.experiments.model import canonical, sha256
from sleight_of_hand.experiments.spec import ExperimentSpec, dump
from tests.test_specialist_benchmark import (
    CONFIRMATION,
    ROOT,
    STUDY,
    approved_spec_hashes,
    metadata,
    registry_files,
    reserved_streams,
)

WINNER_LOCK = "sha256:5449af59d4aef3530e4852f0a06a382818414019b7e30f8f22424aa2006a125f"
ENTRY_FIELDS = {"run_id", "spec_hash", "shard", "manifest_sha256", "checksums"}


def inputs():
    return [
        json.loads((CONFIRMATION / name).read_text())
        for name in ("winner-lock.json", "handoff.json")
    ]


def checksum_commitment(entries):
    assert len(entries) == len({e["run_id"] for e in entries}) == 96
    assert all(set(entry) == ENTRY_FIELDS for entry in entries)
    return sha256(canonical(sorted(entries, key=lambda entry: entry["run_id"])))


def sample_entries():
    return [
        {
            "run_id": f"run-{index:03d}",
            "spec_hash": "a" * 64,
            "shard": [index * 10, (index + 1) * 10],
            "manifest_sha256": "b" * 64,
            "checksums": {"raw_sha256": "c" * 64, "derived": {"hands": "d" * 64}},
        }
        for index in range(96)
    ]


def test_handoff_binds_the_unchanged_winner_lock_and_original_protocol():
    lock, handoff = inputs()
    study = metadata()
    assert (
        "sha256:" + sha256(canonical(lock))
        == handoff["winner_lock_hash"]
        == WINNER_LOCK
    )
    assert (
        sha256((CONFIRMATION / "winner-lock.json").read_bytes())
        == handoff["winner_lock_file_sha256"]
    )
    assert lock["lock_schema_version"] == handoff["schema_version"] == 1
    assert lock["audit"] == "PASS"
    assert (
        lock["study_hash"]
        == handoff["development_study_hash"]
        == ("sha256:" + sha256(canonical(study)))
    )
    assert (
        lock["programme_digest"]
        == handoff["development_programme_digest"]
        == study["development"]["programme_digest"]
    )
    assert (
        lock["catalogue_hash"] == handoff["catalogue_hash"] == study["catalogue_hash"]
    )
    assert (
        lock["evaluation_revision"]
        == handoff["evaluation_revision"]
        == study["evaluation_integrity"]["evaluation_revision"]
    )
    assert lock["source_sha"] == handoff["source_sha"] == study["source_sha"]
    assert (
        lock["policy_revision"]
        == handoff["policy_revision"]
        == study["policy_revision"]
    )
    assert lock["locked_at"] < handoff["created_at"]
    assert lock["declared_development_root"] == study["development"]["root"]
    assert lock["development_root"] == "runs-specialist-benchmark-v1-developmen"
    assert "storage-path deviation only" in lock["root_deviation"]
    assert (
        "Do not claim per-run full-evaluation-source attestation"
        in lock["source_provenance_note"]
    )
    assert handoff["primary"] == study["primary"]
    assert handoff["resources"] == study["resources"]
    assert handoff["budget"] == study["confirmation"]["budget"]
    assert handoff["root"] == study["confirmation"]["root"]
    assert handoff["assignment"] == study["confirmation"]["assignment"]
    assert (
        handoff["development_experiments"]
        == study["confirmation"]["development_experiments"]
    )


def test_all_four_choices_follow_independently_reconstructed_exact_scores():
    lock, _ = inputs()
    study = metadata()
    development = programme.load(STUDY / "programme.json")
    assert lock["selected_arm_per_opponent"] == {
        "wide_value_bettor": "profile-value",
        "tag_simple": "profile-sharp",
        "random_legal": "profile-value",
        "calling_station": "profile-value",
    }
    assert lock["totals"] == {"shards": 96, "matches": 960, "hands": 384000}
    assert lock["raw_normalized_outcomes"]["verified_hands"] == 384000
    assert lock["run_ids"] == sorted(set(lock["run_ids"]))
    assert len(lock["run_ids"]) == 96
    assert lock["raw_and_derived_checksums"]["runs"] == 96
    assert set(lock["raw_and_derived_checksums"]["entry_fields"]) == ENTRY_FIELDS
    for experiment, opponent in study["development"]["assignment"].items():
        candidates = lock["exact_candidate_means"][experiment]
        assert set(candidates) == set(
            study["development"]["selection"]["eligible_arms"]
        )
        exact = {
            arm: Fraction(value["numerator"], value["denominator"])
            for arm, value in candidates.items()
        }
        assert all(value["denominator"] > 0 for value in candidates.values())
        for arm, value in exact.items():
            assert float(value) == lock["unrounded_candidate_means"][experiment][arm]
        winner = min(exact, key=lambda arm: (-exact[arm], arm))
        assert winner == lock["selected_arm_per_opponent"][opponent]
        specs = {s.arm: s for s in development.item(experiment).specs}
        assert lock["spec_hashes"][experiment] == {
            arm: spec.spec_hash for arm, spec in specs.items()
        }
        assert (
            lock["selected_development_spec_hashes"][opponent]
            == specs[winner].spec_hash
        )
        assert (
            lock["complete_selected_policy_configs"][opponent]
            == specs[winner].policy_config
        )
        assert (
            lock["selected_policy_config_hashes"][opponent]
            == specs[winner].policy_config_hash
        )


def test_confirmation_preserves_complete_candidate_and_reference_configurations():
    lock, handoff = inputs()
    development = programme.load(STUDY / "programme.json")
    confirmation = programme.load(CONFIRMATION / "programme.json")
    study = metadata()
    assert confirmation.digest == handoff["programme_digest"]
    assert (confirmation.workers, confirmation.min_free_mib) == (2, 1024)
    assert not confirmation.campaigns
    totals = {"arms": 0, "matches": 0, "hands": 0, "shards": 0}
    paths = set()
    for item in confirmation.items:
        experiment = item.experiment_id
        opponent = handoff["assignment"][experiment]
        candidate = lock["selected_arm_per_opponent"][opponent]
        assert item.governance == "LOCAL_APPROVED" and not item.depends_on
        assert handoff["roles"][experiment] == {
            "canonical": "canonical",
            "incumbent": "incumbent",
            "locked-candidate": candidate,
        }
        assert {s.arm for s in item.specs} == {"canonical", "incumbent", candidate}
        old = {
            s.arm: s
            for s in development.item(
                handoff["development_experiments"][experiment]
            ).specs
        }
        for spec in item.specs:
            previous = old[spec.arm]
            assert {
                k
                for k, value in spec.to_dict().items()
                if value != previous.to_dict()[k]
            } == {
                "experiment_id",
                "description",
                "created_at",
                "seed_policy",
                "stopping",
            }
            assert spec.policy_config_json == previous.policy_config_json
            assert spec.policy_config_hash == previous.policy_config_hash
            assert spec.created_at == handoff["created_at"]
            assert spec.seed_policy.common_random_numbers
            assert (
                spec.seed_policy.base_seed
                == study["confirmation"]["base_seeds"][experiment]
            )
            assert spec.stopping.min_matches == spec.stopping.max_matches == 220
            assert spec.stopping.min_hands == spec.stopping.max_hands == 88000
            assert spec.stopping.hands_per_match == 400
            assert spec.stopping.matches_per_shard == 10
            assert spec.stopping.evaluation_interval_matches == 220
            assert spec.stopping.early_stopping == "none"
            if spec.arm == candidate:
                assert (
                    spec.policy_config
                    == lock["complete_selected_policy_configs"][opponent]
                )
            path = CONFIRMATION / "specs" / f"{experiment}-{spec.arm}.json"
            paths.add(path)
            assert path.read_bytes() == dump(spec)
            totals["arms"] += 1
            totals["matches"] += spec.stopping.max_matches
            totals["hands"] += spec.stopping.max_hands
            totals["shards"] += len(spec.stopping.shards())
    assert paths == set((CONFIRMATION / "specs").glob("*.json"))
    assert totals == {"arms": 12, "matches": 2640, "hands": 1056000, "shards": 264}
    assert set(CONFIRMATION.iterdir()) == {
        CONFIRMATION / name
        for name in ("winner-lock.json", "handoff.json", "programme.json", "specs")
    }


def test_confirmation_maps_exactly_the_eight_prespecified_contrasts():
    _, handoff = inputs()
    assert handoff["contrasts"] == [
        {
            "experiment": experiment,
            "arms": [reference, handoff["roles"][experiment]["locked-candidate"]],
        }
        for experiment, reference in handoff["primary"]["family"]
    ]
    assert handoff["contrast_direction"] == "second arm minus first arm"
    assert len(handoff["contrasts"]) == handoff["primary"]["family_size"] == 8
    assert handoff["primary"]["two_sided_interval_coverage"] == 0.99375
    assert "diagnostic only" in handoff["primary"]["statistical_authority"]
    assert "DEGENERATE_VARIANCE" in handoff["primary"]["degenerate_variance"]


def test_confirmation_uses_only_held_out_reserved_role_match_streams():
    confirmation = programme.load(CONFIRMATION / "programme.json")
    development = programme.load(STUDY / "programme.json")
    previous = {
        seed
        for item in development.items
        for match in range(40)
        for seed in runner.match_seeds(item.specs[0], match).values()
    }
    held_out = set()
    for item in confirmation.items:
        for match in range(220):
            expected = runner.match_seeds(item.specs[0], match)
            assert all(runner.match_seeds(s, match) == expected for s in item.specs)
            assert not held_out.intersection(expected.values())
            held_out.update(expected.values())
    assert len(previous) == 480 and len(held_out) == 2640
    assert not held_out.intersection(previous)
    assert previous | held_out == reserved_streams()
    assert len(approved_spec_hashes()) == 36


@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate"])
def test_checksum_commitment_rejects_an_incomplete_or_ambiguous_inventory(fault):
    entries = sample_entries()
    if fault == "missing":
        entries.pop()
    elif fault == "extra":
        entries.append({**entries[0], "run_id": "extra"})
    else:
        entries[-1] = copy.deepcopy(entries[0])
    with pytest.raises(AssertionError):
        checksum_commitment(entries)


@pytest.mark.parametrize("field", sorted(ENTRY_FIELDS))
def test_checksum_commitment_binds_every_identity_and_checksum_field(field):
    entries = sample_entries()
    original = checksum_commitment(entries)
    assert checksum_commitment(list(reversed(entries))) == original
    if field == "shard":
        entries[0][field] = [1, 11]
    elif field == "checksums":
        entries[0][field]["derived"]["hands"] = "e" * 64
    else:
        entries[0][field] += "changed"
    assert checksum_commitment(entries) != original


def test_retained_development_metadata_reconstructs_the_exact_evidence_lock():
    lock, _ = inputs()
    root = ROOT / lock["development_root"]
    if not root.exists():
        pytest.skip("retained local development evidence is unavailable")
    before = registry_files(root / "index.sqlite")
    assert all(
        before.get(suffix, {}).get("size", 0) == 0 for suffix in ("-wal", "-journal")
    )
    with closing(
        sqlite3.connect(
            (root / "index.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        registered = [
            ExperimentSpec.from_dict(json.loads(row[0]))
            for row in db.execute("SELECT spec_json FROM specs")
        ]
        db.row_factory = sqlite3.Row
        records = [dict(row) for row in db.execute("SELECT * FROM runs")]
    assert len(records) == 96 and all(r["status"] == "COMPLETED" for r in records)
    assert {r["run_id"] for r in records} == set(lock["run_ids"])
    assert {p.name for p in (root / "runs").iterdir()} == set(lock["run_ids"])
    approved = programme.load(STUDY / "programme.json")
    expected = {s.spec_hash: s for item in approved.items for s in item.specs}
    assert len(registered) == 24
    assert {s.spec_hash for s in registered} == set(expected)
    assert {(r["spec_hash"], r["shard_start"], r["shard_end"]) for r in records} == {
        (s.spec_hash, start, end)
        for s in expected.values()
        for start, end in s.stopping.shards()
    }
    entries, manifests = [], []
    for record in records:
        directory = root / "runs" / record["run_id"]
        assert directory.resolve() == Path(record["run_dir"]).resolve()
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        assert manifest["run_id"] == record["run_id"]
        assert manifest["status"] == "COMPLETED"
        assert manifest["spec_hash"] == record["spec_hash"]
        assert manifest["spec"] == expected[record["spec_hash"]].to_dict()
        assert manifest["shard"] == [record["shard_start"], record["shard_end"]]
        assert manifest["summary"]["matches"] == record["matches"] == 10
        assert manifest["summary"]["hands"] == record["hands"] == 4000
        assert manifest["checksums"]["raw_sha256"] == record["raw_sha256"]
        assert manifest["runtime"] == lock["runtime_versions"]
        assert manifest["source"]["git_head"] in lock["recorded_git_heads"]
        assert manifest["source"]["tracked_changes"] is True
        digest = sha256(path.read_bytes())
        entries.append(
            {
                "run_id": manifest["run_id"],
                "spec_hash": manifest["spec_hash"],
                "shard": manifest["shard"],
                "manifest_sha256": digest,
                "checksums": manifest["checksums"],
            }
        )
        manifests.append([manifest["run_id"], digest])
    assert checksum_commitment(entries) == lock["raw_and_derived_checksums"]["sha256"]
    assert sha256(canonical(sorted(manifests))) == lock["manifest_inventory"]["sha256"]
    for item in approved.items:
        expected_receipt = lock["analysis_receipt_identities"][item.experiment_id]
        report_path = root / "analysis" / f"{item.experiment_id}.json"
        receipt_path = root / "analysis" / f"{item.experiment_id}.supervisor.json"
        receipt = json.loads(receipt_path.read_text())
        runs = [
            r for r in records if r["spec_hash"] in {s.spec_hash for s in item.specs}
        ]
        key = supervisor._evidence_key(item, runs)
        assert key == receipt["evidence_key"] == expected_receipt["evidence_key"]
        assert sha256(report_path.read_bytes()) == expected_receipt["report_sha256"]
        assert sha256(receipt_path.read_bytes()) == expected_receipt["receipt_sha256"]
    assert runner.runtime_versions() == lock["runtime_versions"]
    assert before == registry_files(root / "index.sqlite")


def test_confirmation_planning_is_read_only_and_never_executes(tmp_path, monkeypatch):
    approved = programme.load(CONFIRMATION / "programme.json")
    root = tmp_path / "not-created"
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
    assert len(planned["items"]) == 4
    for item in planned["items"]:
        assert item["status"] == "PENDING" and item["intended_action"] == "RUN"
        assert item["pending_shards"] == 66
        assert item["completed_shards"] == item["running_runs"] == 0
