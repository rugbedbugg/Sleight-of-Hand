"""Bind unchanged selector confirmation to verified development evidence."""

import copy
import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

from sleight_of_hand.experiments import programme, runner, supervisor
from sleight_of_hand.experiments.model import canonical, sha256
from sleight_of_hand.experiments.spec import ExperimentSpec, dump
from tests.test_specialist_benchmark import (
    OPPONENTS,
    ROOT,
    registered_specs,
    registry_files,
    streams,
)
from tests.test_specialist_selector_study import (
    ARMS,
    CONFIRMATION,
    CONFIRMATION_PROGRAMME,
    EVIDENCE_LOCK,
    STUDY,
    approved_spec_hashes,
    metadata,
    reserved_streams,
)

FROZEN = "bf7f355635587f90cbd1210417b9284361617a98"
ENTRY_FIELDS = {"run_id", "spec_hash", "shard", "manifest_sha256", "checksums"}


def inputs():
    return [
        json.loads((CONFIRMATION / name).read_text())
        for name in ("evidence-lock.json", "handoff.json")
    ]


def checksum_commitment(entries):
    assert len(entries) == len({e["run_id"] for e in entries}) == 80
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
        for index in range(80)
    ]


def test_handoff_binds_the_evidence_lock_and_unchanged_prospective_protocol():
    lock, handoff = inputs()
    study = metadata()
    assert "sha256:" + sha256(canonical(lock)) == EVIDENCE_LOCK
    assert handoff["evidence_lock_hash"] == EVIDENCE_LOCK
    assert (
        sha256((CONFIRMATION / "evidence-lock.json").read_bytes())
        == handoff["evidence_lock_file_sha256"]
    )
    assert lock["lock_schema_version"] == handoff["schema_version"] == 1
    assert lock["audit"] == "PASS"
    assert lock["locked_at"] < handoff["created_at"]
    assert lock["development_input_commit"] == FROZEN
    assert lock["development_root"] == study["development"]["root"]
    assert lock["totals"] == {"shards": 80, "matches": 800, "hands": 320000}
    assert len(lock["run_ids"]) == len(set(lock["run_ids"])) == 80
    assert lock["run_ids"] == sorted(lock["run_ids"])
    assert lock["raw_and_derived_checksums"]["runs"] == 80
    assert set(lock["raw_and_derived_checksums"]["entry_fields"]) == ENTRY_FIELDS
    assert handoff["authority"] == "CONFIRMATION_ONLY"
    assert handoff["primary"] == study["primary"]
    assert handoff["planning"] == study["planning"]
    assert handoff["budget"] == study["confirmation"]["budget"]
    assert handoff["total_budget"] == study["total_budget"]
    assert handoff["resources"] == study["resources"]
    assert handoff["root"] == study["confirmation"]["root"]
    assert "400-hand local reset-stack" in handoff["scope"]
    assert "Do not launch automatically" in handoff["authority_note"]
    assert len(approved_spec_hashes()) == 40


def test_lock_preserves_the_complete_five_policy_configurations_and_audit_limits():
    lock, _ = inputs()
    library = json.loads((STUDY / "library.json").read_text())
    approved = programme.load(STUDY / "programme.json")
    assert lock["complete_policy_configs"] == library["policy_configs"]
    assert tuple(lock["complete_policy_configs"]) == ARMS
    assert lock["spec_hashes"] == {
        item.experiment_id: {s.arm: s.spec_hash for s in item.specs}
        for item in approved.items
    }
    for item in approved.items:
        for spec in item.specs:
            assert spec.policy_config == lock["complete_policy_configs"][spec.arm]
            assert spec.policy_config_hash == lock["policy_config_hashes"][spec.arm]
    assert set(lock["descriptive_macro_differences_bb_per_100"]) == set(ARMS[:4])
    assert "Do not select controls" in lock["outcome_use"]
    assert (
        "Do not claim per-run full-evaluation-source attestation"
        in lock["source_provenance_note"]
    )
    scope = lock["audit_scope"]
    assert "raw per-match net returns" in scope["outcomes"]
    assert "compare their complete stream hashes" in scope["raw_and_derived"]
    assert "upper bounds" in scope["equity_counters"]
    assert (
        "Do not claim independent verification of every equity invocation"
        in scope["equity_counters"]
    )
    assert "final clean audit after the status watcher stopped" in scope["preservation"]
    assert set(lock["audit_artifacts"]) == {
        "audit_json_sha256",
        "audit_script_sha256",
        "availability",
    }
    assert lock["routing_summary"] == {
        "selector_matches": 160,
        "validated_completed_hands": 64000,
        "quarantined_matches": 0,
        "emergency_fallbacks": 0,
        "dropped_boundaries": 0,
    }


def test_twenty_confirmation_specs_change_only_the_frozen_stage_fields():
    lock, handoff = inputs()
    study = metadata()
    development = programme.load(STUDY / "programme.json")
    confirmation = programme.load(CONFIRMATION / "programme.json")
    assert confirmation.digest == handoff["programme_digest"] == CONFIRMATION_PROGRAMME
    assert (confirmation.workers, confirmation.min_free_mib) == (2, 1024)
    assert not confirmation.campaigns
    assert [item.experiment_id for item in confirmation.items] == [
        "E0031",
        "E0032",
        "E0033",
        "E0034",
    ]
    assert handoff["assignment"] == dict(
        zip(("E0031", "E0032", "E0033", "E0034"), OPPONENTS)
    )
    totals = {"arms": 0, "matches": 0, "hands": 0, "shards": 0}
    paths = set()
    for item in confirmation.items:
        assert item.governance == "LOCAL_APPROVED" and not item.depends_on
        assert tuple(s.arm for s in item.specs) == ARMS
        previous = {
            s.arm: s
            for s in development.item(
                handoff["development_experiments"][item.experiment_id]
            ).specs
        }
        for spec in item.specs:
            old = previous[spec.arm]
            assert {
                key
                for key, value in spec.to_dict().items()
                if value != old.to_dict()[key]
            } == {
                "experiment_id",
                "description",
                "created_at",
                "seed_policy",
                "stopping",
            }
            assert spec.policy_config_json == old.policy_config_json
            assert spec.policy_config_hash == lock["policy_config_hashes"][spec.arm]
            assert spec.source_sha == handoff["source_sha"] == study["source_sha"]
            assert spec.policy_revision == handoff["policy_revision"]
            assert spec.created_at == handoff["created_at"]
            assert spec.seed_policy.common_random_numbers
            assert (
                spec.seed_policy.base_seed
                == study["confirmation"]["base_seeds"][item.experiment_id]
            )
            assert spec.stopping.min_matches == spec.stopping.max_matches == 220
            assert spec.stopping.min_hands == spec.stopping.max_hands == 88000
            assert spec.stopping.hands_per_match == 400
            assert spec.stopping.matches_per_shard == 10
            assert spec.stopping.evaluation_interval_matches == 220
            assert spec.stopping.early_stopping == "none"
            path = CONFIRMATION / "specs" / f"{spec.experiment_id}-{spec.arm}.json"
            paths.add(path)
            assert path.read_bytes() == dump(spec)
            totals["arms"] += 1
            totals["matches"] += spec.stopping.max_matches
            totals["hands"] += spec.stopping.max_hands
            totals["shards"] += len(spec.stopping.shards())
    assert totals == {"arms": 20, "matches": 4400, "hands": 1760000, "shards": 440}
    assert paths == set((CONFIRMATION / "specs").glob("*.json"))
    assert set(CONFIRMATION.iterdir()) == {
        CONFIRMATION / name
        for name in ("evidence-lock.json", "handoff.json", "programme.json", "specs")
    }
    assert len(list(CONFIRMATION.rglob("*.json"))) == 23


def test_held_out_role_streams_pair_and_use_the_complete_original_reservation():
    development = programme.load(STUDY / "programme.json")
    confirmation = programme.load(CONFIRMATION / "programme.json")
    before, after = set(), set()
    for item in development.items:
        before.update(streams(item.specs[0]))
    for item in confirmation.items:
        claimed = []
        for match in range(220):
            expected = runner.match_seeds(item.specs[0], match)
            assert all(runner.match_seeds(s, match) == expected for s in item.specs)
            claimed.extend(expected.values())
        assert len(set(claimed)) == 660
        assert not after.intersection(claimed)
        after.update(claimed)
    assert len(before) == 480 and len(after) == 2640
    assert not before.intersection(after)
    assert before | after == reserved_streams()


def test_all_original_selector_development_inputs_remain_byte_frozen():
    paths = sorted(STUDY.rglob("*.json"))
    assert len(paths) == 24
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        assert path.read_bytes() == subprocess.check_output(
            ["git", "show", f"{FROZEN}:{relative}"], cwd=ROOT
        ), relative


@pytest.mark.parametrize(
    "fault", ["lock", "lock_bytes", "study", "programme", "programme_digest", "library"]
)
def test_seed_exemptions_require_the_exact_bound_lock_and_programme(tmp_path, fault):
    fixture = tmp_path / "confirmation"
    shutil.copytree(CONFIRMATION, fixture)
    lock_path, handoff_path = fixture / "evidence-lock.json", fixture / "handoff.json"
    lock = json.loads(lock_path.read_text())
    handoff = json.loads(handoff_path.read_text())
    if fault == "lock":
        lock["audit"] = "FAIL"
        lock_path.write_text(json.dumps(lock))
    elif fault == "lock_bytes":
        lock_path.write_bytes(lock_path.read_bytes() + b"\n")
    elif fault == "study":
        handoff["development_study_hash"] = "sha256:" + "f" * 64
    elif fault == "programme":
        path = fixture / "programme.json"
        value = json.loads(path.read_text())
        value["experiments"][0]["reason"] += " Changed."
        path.write_text(json.dumps(value))
    elif fault == "programme_digest":
        handoff["programme_digest"] = "sha256:" + "f" * 64
    else:
        handoff["library_hash"] = "sha256:" + "f" * 64
    handoff_path.write_text(json.dumps(handoff))
    with pytest.raises(AssertionError):
        approved_spec_hashes(fixture)


@pytest.mark.parametrize(
    "name",
    [
        "runs-specialist-selector-v1-development",
        "runs-specialist-selector-v1-confirmation",
        "runs-alternate",
    ],
)
def test_same_id_or_root_names_cannot_exempt_an_unapproved_spec(tmp_path, name):
    original = programme.load(CONFIRMATION / "programme.json").items[0].specs[1]
    value = original.to_dict()
    value["policy_config"]["params"]["aggression"] = 0.9
    changed = ExperimentSpec.from_dict(value)
    assert (
        changed.experiment_id == original.experiment_id and changed.arm == original.arm
    )
    assert changed.spec_hash != original.spec_hash
    identities = approved_spec_hashes()
    assert original.spec_hash in identities and changed.spec_hash not in identities
    assert streams(changed).intersection(reserved_streams())
    path = tmp_path / name / "index.sqlite"
    path.parent.mkdir()
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE specs (spec_json TEXT NOT NULL)")
        db.execute("CREATE TABLE runs (status TEXT NOT NULL)")
        db.executemany(
            "INSERT INTO specs VALUES (?)",
            [(canonical(s.to_dict()).decode(),) for s in (original, changed)],
        )
        db.commit()
    before = registry_files(path)
    assert [s for s in registered_specs(tmp_path) if s.spec_hash not in identities] == [
        changed
    ]
    assert before == registry_files(path)


@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "fields"])
def test_checksum_commitment_rejects_ambiguous_or_incomplete_inventories(fault):
    entries = sample_entries()
    if fault == "missing":
        entries.pop()
    elif fault == "extra":
        entries.append({**entries[0], "run_id": "extra"})
    elif fault == "duplicate":
        entries[-1] = copy.deepcopy(entries[0])
    else:
        entries[0]["extra"] = "unbound"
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


def test_retained_development_metadata_reconstructs_the_frozen_evidence_lock():
    lock, _ = inputs()
    root = ROOT / lock["development_root"]
    if not root.exists():
        pytest.skip("retained local selector development evidence is unavailable")
    path = root / "index.sqlite"
    before = registry_files(path)
    assert all(before.get(s, {}).get("size", 0) == 0 for s in ("-wal", "-journal"))
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        registered = [
            ExperimentSpec.from_dict(json.loads(row[0]))
            for row in db.execute("SELECT spec_json FROM specs")
        ]
        db.row_factory = sqlite3.Row
        records = [dict(row) for row in db.execute("SELECT * FROM runs")]
    development = programme.load(STUDY / "programme.json")
    expected = {s.spec_hash: s for item in development.items for s in item.specs}
    assert len(registered) == 20 and {s.spec_hash for s in registered} == set(expected)
    assert len(records) == 80 and all(r["status"] == "COMPLETED" for r in records)
    assert {r["run_id"] for r in records} == set(lock["run_ids"])
    assert {p.name for p in (root / "runs").iterdir()} == set(lock["run_ids"])
    assert {(r["spec_hash"], r["shard_start"], r["shard_end"]) for r in records} == {
        (s.spec_hash, start, end)
        for s in expected.values()
        for start, end in s.stopping.shards()
    }
    entries, manifests = [], []
    for record in records:
        directory = root / "runs" / record["run_id"]
        assert Path(record["run_dir"]).resolve() == directory.resolve()
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["status"] == "COMPLETED"
        assert manifest["run_id"] == record["run_id"]
        assert manifest["spec_hash"] == record["spec_hash"]
        assert manifest["spec"] == expected[record["spec_hash"]].to_dict()
        assert manifest["shard"] == [record["shard_start"], record["shard_end"]]
        assert manifest["summary"]["matches"] == record["matches"] == 10
        assert manifest["summary"]["hands"] == record["hands"] == 4000
        assert manifest["checksums"]["raw_sha256"] == record["raw_sha256"]
        assert manifest["runtime"] == lock["runtime_versions"]
        assert manifest["source"]["git_head"] in lock["recorded_git_heads"]
        assert manifest["source"]["tracked_changes"] is True
        assert manifest["source"]["policy_revision"] == lock["policy_revision"]
        digest = sha256((directory / "manifest.json").read_bytes())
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
    for item in development.items:
        report_path = root / "analysis" / f"{item.experiment_id}.json"
        receipt_path = root / "analysis" / f"{item.experiment_id}.supervisor.json"
        receipt = json.loads(receipt_path.read_text())
        wanted = lock["analysis_receipt_identities"][item.experiment_id]
        records_for_item = [
            r for r in records if r["spec_hash"] in {s.spec_hash for s in item.specs}
        ]
        assert (
            supervisor._evidence_key(item, records_for_item)
            == receipt["evidence_key"]
            == wanted["evidence_key"]
        )
        assert sha256(report_path.read_bytes()) == wanted["report_sha256"]
        assert sha256(receipt_path.read_bytes()) == wanted["receipt_sha256"]
    assert before == registry_files(path)


@pytest.mark.parametrize("stale", [False, True])
def test_confirmation_plan_is_read_only_and_refuses_a_mismatched_epoch(
    tmp_path, monkeypatch, stale
):
    handoff = inputs()[1]
    approved = programme.load(CONFIRMATION / "programme.json")
    root = tmp_path / "not-created"
    source = supervisor.source_state()
    source["policy_revision"] = (
        "sha256:" + "f" * 64 if stale else handoff["policy_revision"]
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
        assert item["pending_shards"] == 110
        assert item["completed_shards"] == item["running_runs"] == 0
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sleight_of_hand.experiments.cli",
            "status",
            "--programme",
            str(CONFIRMATION / "programme.json"),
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
