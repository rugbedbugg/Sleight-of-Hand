"""Freeze a local v4.1 proposal without running a match.

Default budget: 12 arms, 3,600 matches and 1,440,000 hands. Compare canonical,
fixed v4 and reveal-conditioned v4.1 against four scripted opponents. Use
fresh common random numbers. Keep production flags off.

Generate a REQUIRES_REVIEW proposal by default. After reviewing its study
and budget, pass --approve-local to authorize that exact proposal in a
separate new directory. Neither command runs research. Use the printed
plan/run/analyze commands with the separate runs-adaptive-range-v1 root.
Never overwrite a proposal, approval or historical evidence.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sleight_of_hand.experiments import programme, runner
from sleight_of_hand.experiments.journal import utc_now
from sleight_of_hand.experiments.model import OpponentRef, Provenance
from sleight_of_hand.experiments.spec import (
    ExperimentSpec,
    SeedPolicy,
    StoppingRule,
    dump,
)

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SOURCE = "scripts/prepare_adaptive_range.py"
OPPONENTS = ("wide_value_bettor", "tag_simple", "random_legal", "calling_station")
ARMS = {
    "canonical": {"opponent_memory": True},
    "fixed-range": {"opponent_memory": True, "range_equity": True},
    "tempered-range": {
        "opponent_memory": True,
        "range_equity": True,
        "adaptive_range_equity": True,
    },
}
SOURCE_PATHS = (
    "sleight_of_hand",
    "bots/chipzen",
    "scripts/prepare_adaptive_range.py",
    "scripts/build_chipzen.py",
    "tests",
    "pyproject.toml",
    "uv.lock",
)


def committed_source(root=ROOT) -> str:
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", REQUIRED_SOURCE],
        cwd=root,
        check=True,
        capture_output=True,
    )
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *SOURCE_PATHS],
        cwd=root,
        text=True,
    )
    if dirty:
        raise ValueError("commit experimental source changes before freezing specs")
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def documents(source, policy, stamp, matches=300, hands=400, workers=2, approved=False):
    if type(approved) is not bool:
        raise ValueError("approval must be an explicit boolean")
    if type(workers) is not int or not 1 <= workers <= 2:
        raise ValueError("workers must be 1 or 2")
    stopping = StoppingRule(
        matches,
        matches,
        matches * hands,
        matches * hands,
        hands,
        min(10, matches),
        min(60, matches),
    )
    files, entries = {}, []
    config = {
        "small_blind": 50,
        "big_blind": 100,
        "starting_stack": 10000,
        "stack_mode": "reset",
        "pot_convention": "committed",
        "to_call_convention": "owed",
        "cap_bets_to_effective": False,
        "accounting_observer": False,
    }
    for index, opponent in enumerate(OPPONENTS):
        identifier = f"E{11 + index:04d}"
        references = []
        for arm, flags in ARMS.items():
            spec = ExperimentSpec.create(
                experiment_id=identifier,
                arm=arm,
                description=(
                    "Adaptive-range-v1, reveal-conditioned first-bet tempering. "
                    f"Opponent {opponent}. Primary comparison tempered-range minus "
                    "fixed-range, four-opponent Bonferroni family alpha 0.05. "
                    "Canonical comparison is descriptive. No retuning or promotion."
                ),
                source_sha=source,
                policy_revision=policy,
                policy_config=flags,
                platform="local",
                platform_config=config,
                game_variant="nlhe_hu",
                opponent_cohort=(OpponentRef("local", "script", opponent),),
                seed_policy=SeedPolicy(20261125 + index),
                stopping=stopping,
                metrics=("behavior", "outcome"),
                provenance=Provenance.LOCAL_SELFPLAY,
                created_at=stamp,
            )
            path = f"specs/{identifier}-{arm}.json"
            files[path] = dump(spec)
            references.append({"path": path, "spec_hash": spec.spec_hash})
        entries.append(
            {
                "id": identifier,
                "governance": "LOCAL_APPROVED" if approved else "REQUIRES_REVIEW",
                "reason": (
                    "Explicit local approval supplied through --approve-local. "
                    if approved
                    else "Proposal only. Review the study and budget before local approval. "
                )
                + "User launches every campaign. No online play, promotion or deployment.",
                "specs": references,
                "depends_on": [],
            }
        )
    files["programme.json"] = (
        json.dumps(
            {
                "schema_version": 1,
                "resources": {"workers": workers, "min_free_mib": 1024},
                "experiments": entries,
            },
            indent=2,
        )
        + "\n"
    ).encode()
    files["study.json"] = (
        json.dumps(
            {
                "study": "adaptive-range-v1",
                "source_sha": source,
                "policy_revision": policy,
                "created_at": stamp,
                "budget": {
                    "arms": 12,
                    "matches": 12 * matches,
                    "hands": 12 * matches * hands,
                },
                "seed_namespace": "adaptive-range-v1/20261125-20261128",
                "primary": {
                    "endpoint": "mean paired per-match bb/100 difference",
                    "comparison_arms": ["fixed-range", "tempered-range"],
                    "native_orientation": "second arm minus first arm",
                    "contrast": "tempered-range minus fixed-range",
                    "family_size": 4,
                    "family_alpha": 0.05,
                    "correction": "Bonferroni",
                    "two_sided_interval_coverage": 0.9875,
                    "normal_critical_value": NormalDist().inv_cdf(1 - 0.05 / 8),
                    "corrected_interval": "mean_bb_per_100 +/- normal_critical_value * se",
                    "interpretation": (
                        "Native research analyze verdicts are uncorrected 95% "
                        "pairwise verdicts. They do not implement this family "
                        "correction. Apply the declared interval to all four primary contrasts."
                    ),
                },
                "authority_note": (
                    "This study sidecar accompanies the hashed execution specs. "
                    "research analyze does not validate or apply this metadata."
                ),
                "hypothesis": (
                    "Tempering may reduce the random_legal loss relative to fixed v4. "
                    "Other differences remain empirical. No difference is not equivalence."
                ),
                "mechanism": {
                    "scope": "first check-or-bet opportunities on unpaired street boards",
                    "categories": "high-card versus pair-or-better at the street board prefix",
                    "smoothing": "Beta(1,1) means within revealed eligible hands",
                    "score": "min(1, high_card_aggression_mean / pair_or_better_aggression_mean)",
                    "evidence_weight": "clamp((min(category_counts)-8)/24,0,1)",
                    "floor": "0.15 + evidence_weight * (max(0.15,score)-0.15)",
                    "unchanged": "raise and paired-board narrowing factors, sparse-evidence factors, preflop and sizing",
                    "propagation": "Earlier tempered street weights can affect later raises or paired-board decisions.",
                },
                "limitations": [
                    "Reveal, action and non-all-in selection bias remain.",
                    "The score is not a bluff probability or calibrated range likelihood.",
                    "High-card hands include draws. The categories are not v4's top-half partition.",
                    "More uniform ranges are not an economic safety guarantee.",
                    "Activation may remain sparse within 400-hand matches.",
                ],
                "diagnostics": "Read adaptive_range_summary raw events for counts, floors and fallback reasons.",
                "stopping": "Fixed horizon. Report misses. Do not retune on this evidence.",
                "production": "Locked. Any promotion needs separate review and authorization.",
            },
            indent=2,
        )
        + "\n"
    ).encode()
    return files


def approve(proposal: Path, source: str, policy: str) -> dict:
    loaded = programme.load(proposal / "programme.json")
    if len(loaded.items) != len(OPPONENTS):
        raise ValueError("proposal must contain the four declared opponents")
    first = loaded.items[0].specs[0]
    stopping = first.stopping
    expected = documents(
        source,
        policy,
        first.created_at,
        stopping.max_matches,
        stopping.hands_per_match,
        loaded.workers,
    )
    if any((proposal / name).read_bytes() != data for name, data in expected.items()):
        raise ValueError("proposal differs from the committed source or frozen study")
    return documents(
        source,
        policy,
        first.created_at,
        stopping.max_matches,
        stopping.hands_per_match,
        loaded.workers,
        approved=True,
    )


def publish(output: Path, files: dict) -> None:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refuse to overwrite {output}")
    with tempfile.TemporaryDirectory(
        prefix=".adaptive-range-", dir=output.parent
    ) as temp:
        staging = Path(temp)
        for name, data in files.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        programme.load(staging / "programme.json")
        output.mkdir()
        try:
            staging.rename(output)
        except OSError:
            output.rmdir()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--approve-local",
        action="store_true",
        help="explicitly approve only this frozen local budget",
    )
    parser.add_argument(
        "--output", type=Path, help="new output directory with an existing parent"
    )
    parser.add_argument(
        "--proposal", type=Path, help="reviewed proposal to copy with --approve-local"
    )
    parser.add_argument(
        "--matches", type=int, help="proposal matches per arm (default 300)"
    )
    parser.add_argument(
        "--hands", type=int, help="proposal hands per match (default 400)"
    )
    parser.add_argument(
        "--workers", type=int, help="proposal workers, one or two (default two)"
    )
    args = parser.parse_args(argv)
    output = args.output or ROOT / "experiments" / (
        "adaptive-range-v1" if args.approve_local else "adaptive-range-v1-proposal"
    )
    try:
        if (ROOT / "runs-adaptive-range-v1").exists():
            raise ValueError("refuse to freeze a study after its evidence root exists")
        source = committed_source(ROOT)
        policy = runner.policy_revision(root=ROOT)
        if args.approve_local:
            if any(
                value is not None for value in (args.matches, args.hands, args.workers)
            ):
                raise ValueError("set budgets in the proposal, not during approval")
            proposal = args.proposal or ROOT / "experiments/adaptive-range-v1-proposal"
            files = approve(proposal, source, policy)
        else:
            if args.proposal is not None:
                raise ValueError("--proposal requires --approve-local")
            files = documents(
                source,
                policy,
                utc_now(),
                300 if args.matches is None else args.matches,
                400 if args.hands is None else args.hands,
                2 if args.workers is None else args.workers,
            )
        publish(output, files)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"prepare: {error}\n")
    print(
        f"Frozen {'LOCAL_APPROVED' if args.approve_local else 'REQUIRES_REVIEW'}: {output}"
    )
    budget = json.loads(files["study.json"])["budget"]
    print(f"Budget: 12 arms, {budget['matches']:,} matches, {budget['hands']:,} hands.")
    programme_path = output / "programme.json"
    options = (
        f"--programme {shlex.quote(str(programme_path))} "
        f"--root {shlex.quote(str(ROOT / 'runs-adaptive-range-v1'))}"
    )
    print(f"uv run research plan {options}")
    if args.approve_local:
        for index in range(11, 15):
            print(f"uv run research run E{index:04d} {options}")
            print(f"uv run research analyze E{index:04d} {options}")
    else:
        script = shlex.quote(str(ROOT / "scripts/prepare_adaptive_range.py"))
        print(f"Review {output / 'study.json'} before approving its budget.")
        print(
            f"uv run python {script} --approve-local "
            f"--proposal {shlex.quote(str(output))}"
        )
    print("No matches were run. Production remains unchanged.")


if __name__ == "__main__":
    main()
