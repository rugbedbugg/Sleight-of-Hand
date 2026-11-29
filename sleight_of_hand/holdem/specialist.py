"""Match-local routing over a fixed library of betting configurations."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from sleight_of_hand.policy.heuristic import DEFAULT_PARAMS, PolicyParams

from .profiles import Counts, identifier

VERSION = "public-counts/v1"
MIN_HANDS = 32
MIN_OPPORTUNITIES = 12
MAX_BOUNDARIES = 1024
FEATURES = (
    "btn_open",
    "btn_limp",
    "btn_fold",
    "bb_3bet",
    "bb_call_open",
    "bb_fold_open",
)


@dataclass(frozen=True)
class Profile:
    name: str
    params: PolicyParams
    range_equity: bool

    def to_dict(self) -> dict:
        return {"params": asdict(self.params), "range_equity": self.range_equity}


VALUE = PolicyParams(0.5, 1 / 3, 0.0, 1.0, 16.0)
CANONICAL = Profile("canonical", DEFAULT_PARAMS, False)
UNIFORM_VALUE = Profile("uniform-value", VALUE, False)
RANGE_VALUE = Profile("range-value", VALUE, True)
RANGE_SHARP = Profile("range-sharp", PolicyParams(0.55, 0.35, 0.15, 0.8, 16.0), True)
PROFILES = (CANONICAL, UNIFORM_VALUE, RANGE_VALUE, RANGE_SHARP)

# Keep inclusive rational bounds separate from opportunity requirements.
REGIONS = (
    (
        RANGE_VALUE,
        "wide_open",
        (
            ("btn_open", (5, 8), None),
            ("bb_3bet", None, (1, 4)),
            ("bb_fold_open", None, (1, 2)),
        ),
    ),
    (
        RANGE_SHARP,
        "fold_heavy",
        (
            ("btn_open", None, (1, 2)),
            ("bb_fold_open", (5, 8), None),
            ("bb_3bet", None, (1, 4)),
        ),
    ),
    (
        UNIFORM_VALUE,
        "passive",
        (
            ("btn_limp", (7, 8), None),
            ("bb_call_open", (7, 8), None),
            ("bb_3bet", None, (1, 8)),
            ("bb_fold_open", None, (1, 8)),
        ),
    ),
    (
        UNIFORM_VALUE,
        "mixed",
        (
            ("btn_open", (1, 8), (1, 2)),
            ("btn_limp", (1, 8), (1, 2)),
            ("bb_3bet", (1, 8), (1, 2)),
            ("bb_fold_open", (1, 8), (1, 2)),
        ),
    ),
)


def rule_contract() -> dict:
    return {
        "version": VERSION,
        "minimum_completed_hands": MIN_HANDS,
        "minimum_opportunities_per_family": MIN_OPPORTUNITIES,
        "features": list(FEATURES),
        "bounds": "inclusive rational rates; routing heuristics, not confidence bounds",
        "regions": [
            {
                "profile": profile.name,
                "reason": reason,
                "predicates": [
                    {
                        "feature": name,
                        "minimum": list(low) if low else None,
                        "maximum": list(high) if high else None,
                    }
                    for name, low, high in predicates
                ],
            }
            for profile, reason, predicates in REGIONS
        ],
    }


@dataclass(frozen=True)
class PublicEvidence:
    completed_hands: int = 0
    counts: tuple[Counts, ...] = (Counts(),) * len(FEATURES)
    eligible: bool = False
    valid: bool = True

    def __post_init__(self):
        if (
            type(self.completed_hands) is not int
            or not 0 <= self.completed_hands <= 2**53
            or type(self.eligible) is not bool
            or type(self.valid) is not bool
            or type(self.counts) is not tuple
            or len(self.counts) != len(FEATURES)
            or any(type(c) is not Counts for c in self.counts)
        ):
            raise ValueError("invalid public selector evidence")
        for cell in self.counts:
            Counts(cell.successes, cell.opportunities)
        for family in (self.counts[:3], self.counts[3:]):
            n = family[0].opportunities
            if (
                any(c.opportunities != n for c in family)
                or sum(c.successes for c in family) != n
            ):
                raise ValueError("inconsistent selector opportunities")
        if (
            self.counts[0].opportunities + self.counts[3].opportunities
            > self.completed_hands
        ):
            raise ValueError("selector opportunities exceed completed hands")

    @classmethod
    def from_counts(cls, current, completed_hands, eligible):
        try:
            if type(current) is not dict:
                raise ValueError("invalid current counts")
            return cls(
                completed_hands,
                tuple(current.get(name, Counts()) for name in FEATURES),
                eligible,
            )
        except (TypeError, ValueError, AttributeError):
            return cls(valid=False)

    def to_dict(self) -> dict:
        return {
            "completed_hands": self.completed_hands,
            "eligible": self.eligible,
            "valid": self.valid,
            "counts": {name: asdict(cell) for name, cell in zip(FEATURES, self.counts)},
        }


@dataclass(frozen=True)
class Choice:
    profile: Profile
    reason: str


def _qualifying(evidence: PublicEvidence) -> dict[str, Choice]:
    counts = dict(zip(FEATURES, evidence.counts))
    result = {}
    for profile, reason, predicates in REGIONS:
        qualifies = True
        for name, low, high in predicates:
            cell = counts[name]
            if low and cell.successes * low[1] < cell.opportunities * low[0]:
                qualifies = False
            if high and cell.successes * high[1] > cell.opportunities * high[0]:
                qualifies = False
        if qualifies:
            result.setdefault(profile.name, Choice(profile, reason))
    return result


def choose(evidence: PublicEvidence) -> Choice:
    """Use public rates as policy-routing proxies, not card-dependence estimates."""
    if type(evidence) is not PublicEvidence or not evidence.valid:
        return Choice(CANONICAL, "invalid_evidence")
    if not evidence.eligible:
        return Choice(CANONICAL, "ineligible")
    if evidence.completed_hands < MIN_HANDS:
        return Choice(CANONICAL, "insufficient_hands")
    if any(
        evidence.counts[index].opportunities < MIN_OPPORTUNITIES for index in (0, 3)
    ):
        return Choice(CANONICAL, "insufficient_opportunities")
    qualifying = _qualifying(evidence)
    if len(qualifying) != 1:
        return Choice(CANONICAL, "ambiguous" if qualifying else "unclassified")
    return next(iter(qualifying.values()))


@dataclass(frozen=True)
class Boundary:
    hand: int
    evidence: PublicEvidence
    choice: Choice

    def to_dict(self) -> dict:
        return {
            "hand": self.hand,
            "evidence": self.evidence.to_dict(),
            "assigned_profile": self.choice.profile.name,
            "reason": self.choice.reason,
        }


class SpecialistSelector:
    """Freeze ordinary assignments per hand. Quarantine lifecycle failures per match."""

    def __init__(self, collect_diagnostics: bool = True):
        if type(collect_diagnostics) is not bool:
            raise ValueError("collect_diagnostics must be a bool")
        self.collect_diagnostics = collect_diagnostics
        self._reset(None, None)

    def _reset(self, scope, hero):
        self._scope, self._hero = scope, hero
        self._key, self._hand = None, 0
        self._completed = 0
        self._closed = True
        self._finished = False
        self._quarantined = False
        self._quarantine_reason = None
        self._choice = Choice(CANONICAL, "cold_start")
        self._history: list[Boundary] = []
        self._boundaries = self._dropped = self._switches = self._emergencies = 0
        self._assigned, self._effective, self._backends = (
            Counter(),
            Counter(),
            Counter(),
        )
        self._reasons = Counter()

    def invalidate(self, reason: str) -> None:
        if not self._quarantined:
            if self.collect_diagnostics:
                self._emergencies += 1
            self._quarantine_reason = reason
        self._quarantined = True
        self._choice = Choice(CANONICAL, self._quarantine_reason)

    def enter(self, event, scope, hero, *, eligible, fresh, valid_hu):
        try:
            identifier(scope)
        except ValueError:
            valid_hu = False
        if (
            event not in {"match_start", "reconnected"}
            or not valid_hu
            or type(hero) is not int
            or hero not in (0, 1)
            or not eligible
        ):
            self.invalidate("invalid_match")
            return
        if self._scope is None:
            if fresh and (event == "match_start" or not self._quarantined):
                self._reset(scope, hero)
            else:
                self.invalidate("memory_not_fresh")
        elif scope == self._scope:
            if self._finished:
                self.invalidate("ended_scope")
            else:
                self.check_context(scope, hero, eligible)
        elif event == "match_start" and self._finished and fresh:
            self._reset(scope, hero)
        else:
            self.invalidate("cross_scope_lifecycle")

    def check_context(self, scope, hero, eligible):
        if self._finished:
            return
        if not eligible:
            self.invalidate("memory_unavailable")
        elif self._scope is None or scope != self._scope:
            self.invalidate("scope_mismatch")
        elif type(hero) is not int or hero != self._hero:
            self.invalidate("seat_mismatch")

    def needs_evidence(self, key, hand, *, accepted, processed):
        try:
            identifier(key)
        except ValueError:
            return False
        return (
            accepted
            and not processed
            and self._scope is not None
            and not self._finished
            and not self._quarantined
            and type(hand) is int
            and hand > 0
            and (key, hand) != (self._key, self._hand)
            and (self._key is None or (self._closed and hand == self._hand + 1))
        )

    def start(self, key, hand, evidence, *, accepted, processed):
        if self._quarantined:
            return
        number_ok = type(hand) is int and hand > 0
        if processed and number_ok and hand <= self._completed:
            return
        if key == self._key and hand == self._hand:
            if not accepted:
                self.invalidate("conflicting_start")
            return
        try:
            identifier(key)
        except ValueError:
            accepted = False
        if not accepted or not number_ok or self._scope is None or self._finished:
            self.invalidate("unaccepted_start")
            return
        if self._key is not None and (not self._closed or hand != self._hand + 1):
            self.invalidate("nonsequential_start")
            return
        if (
            type(evidence) is not PublicEvidence
            or not evidence.valid
            or not evidence.eligible
            or evidence.completed_hands >= hand
        ):
            self.invalidate("invalid_prefix")
            return
        previous = self._choice.profile
        self._key, self._hand, self._closed = key, hand, False
        choice = choose(evidence)
        self._choice = choice
        if self.collect_diagnostics:
            self._boundaries += 1
            self._switches += previous.name != choice.profile.name
            self._assigned[choice.profile.name] += 1
            self._reasons[choice.reason] += 1
            if len(self._history) < MAX_BOUNDARIES:
                self._history.append(Boundary(hand, evidence, choice))
            else:
                self._dropped += 1

    def result(self, key, hand, *, accepted_new):
        if not accepted_new:
            return
        if (
            self._finished
            or self._closed
            or key != self._key
            or type(hand) is not int
            or hand != self._hand
        ):
            self.invalidate("result_mismatch")
            return
        self._closed = True
        self._completed = hand

    def finish(self, scope):
        if self._scope is not None and scope == self._scope:
            self._finished = self._closed = True
            self._choice = Choice(CANONICAL, "ended")

    def policy(self, key, hand, hero, *, scope, eligible) -> Profile:
        self.check_context(scope, hero, eligible)
        if not self._finished and (
            self._key is None
            or key != self._key
            or type(hand) is not int
            or hand != self._hand
            or self._closed
        ):
            self.invalidate("decision_without_open_hand")
        profile = (
            CANONICAL if self._finished or self._quarantined else self._choice.profile
        )
        if self.collect_diagnostics:
            self._effective[profile.name] += 1
        return profile

    def record_equity(self, profile: Profile, backend: str):
        if self.collect_diagnostics:
            self._backends[f"{profile.name}/{backend}"] += 1

    def snapshot(self) -> dict:
        return {
            "version": VERSION,
            "rule": rule_contract(),
            "profiles": {p.name: p.to_dict() for p in PROFILES},
            "quarantined": self._quarantined,
            "quarantine_reason": self._quarantine_reason,
            "finished": self._finished,
            "boundaries": self._boundaries,
            "dropped_boundaries": self._dropped,
            "boundary_assignment_switches": self._switches,
            "emergency_fallbacks": self._emergencies,
            "assigned_hands": dict(sorted(self._assigned.items())),
            "assignment_reasons": dict(sorted(self._reasons.items())),
            "effective_decisions": dict(sorted(self._effective.items())),
            "successful_equity_evaluations": dict(sorted(self._backends.items())),
            "history": [record.to_dict() for record in self._history],
        }
