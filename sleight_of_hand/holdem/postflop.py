"""Match-local, reveal-conditioned tempering of first-bet range narrowing.

Revealed hands are selected by both players' actions and later cards. These
counts do not estimate an opponent's bluff probability. High-card hands can
include draws. Pair-or-better hands do not identify v4's strongest-half range.
Use their smoothed aggression ratio only as a bounded engineering score.
Keep raise and paired-board narrowing factors fixed. Earlier tempered street
weights still propagate. Keep sparse evidence on the fixed factors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .equity import encode, rank_hand
from .observations import preflop_observations
from .profiles import Counts
from .ranges import BET, DEFAULT_RANGE, STREETS

ACTIVATION_SAMPLES = 8
FULL_SAMPLES = 32


def unpaired(board) -> bool:
    return len({card // 4 for card in board}) == len(board)


@dataclass(frozen=True)
class PostflopObservation:
    street: str
    aggressive: bool
    made: bool | None


def observations(start, result, hero) -> tuple[PostflopObservation, ...] | None:
    """Replay complete ordinary HU betting without interpreting call amounts.

    Derive calls from outstanding commitments. Decline antes, all-ins,
    covering bets, incomplete rounds and ambiguous action histories. Read
    opponent cards only from the delivered showdown, then discard them.
    """
    try:
        if any(
            payload.get(flag, False) is not False
            for payload in (start, result)
            for flag in ("is_timeout", "timeout")
        ):
            return None
        if preflop_observations(start, result, "postflop", hero) is None:
            return None
        history = result["action_history"]
        if not any(entry.get("phase", "preflop") != "preflop" for entry in history):
            return ()
        board = result.get("board")
        if type(board) is not list or len(board) not in (3, 4, 5):
            return None
        if any(type(card) is not str for card in board):
            return None
        public = [encode(card) for card in board]
        if len(set(public)) != len(public):
            return None
        showdown = result.get("showdown", [])
        if type(showdown) is not list or len(showdown) > 2:
            return None
        revealed, known = {}, set(public)
        for entry in showdown:
            seat, cards = entry.get("seat"), entry.get("hole_cards")
            if (
                type(seat) is not int
                or seat not in (0, 1)
                or seat in revealed
                or type(cards) is not list
                or len(cards) != 2
                or any(type(card) is not str for card in cards)
            ):
                return None
            cards = [encode(card) for card in cards]
            if len(set(cards)) != 2 or known.intersection(cards):
                return None
            revealed[seat] = cards
            known.update(cards)

        stacks = start["stacks"]
        posts = history[:2]
        if {entry["action"] for entry in posts} != {
            "post_small_blind",
            "post_big_blind",
        }:
            return None
        button = next(e["seat"] for e in posts if e["action"] == "post_small_blind")
        big_blind = next(e["amount"] for e in posts if e["action"] == "post_big_blind")
        street, spent = [0, 0], [0, 0]
        for entry in posts:
            street[entry["seat"]] = spent[entry["seat"]] = entry["amount"]
        phase, level, increment = "preflop", big_blind, big_blind
        phases = ("preflop", *STREETS)
        pending, actor, folded = {0, 1}, button, False
        first = {}
        for entry in history[2:]:
            next_phase = entry.get("phase", "preflop")
            if next_phase != phase:
                if (
                    pending
                    or folded
                    or phases.index(next_phase) != phases.index(phase) + 1
                ):
                    return None
                phase = next_phase
                street, level, increment = [0, 0], 0, big_blind
                pending, actor = {0, 1}, 1 - button
            seat, action, amount = (
                entry["seat"],
                entry["action"],
                entry.get("amount", 0),
            )
            if folded or seat != actor or seat not in pending:
                return None
            other = 1 - seat
            owed = level - street[seat]
            remaining = stacks[seat] - spent[seat]
            if (
                remaining <= owed
                or stacks[other] <= spent[other]
                or action not in {"check", "call", "fold", "raise"}
            ):
                return None
            if phase != "preflop" and level == 0 and seat == 1 - hero:
                if action not in {"check", "raise"}:
                    return None
                first.setdefault(phase, action == "raise")
            if action == "check":
                if owed != 0 or amount != 0:
                    return None
                pending.remove(seat)
            elif action == "call":
                if owed <= 0:
                    return None
                spent[seat] += owed
                street[seat] += owed
                pending.remove(seat)
            elif action == "fold":
                if owed <= 0 or amount != 0:
                    return None
                folded = True
                pending.clear()
            else:
                payment = amount - street[seat]
                if (
                    amount - level < increment
                    or payment >= remaining
                    or amount >= street[other] + stacks[other] - spent[other]
                ):
                    return None
                increment, level = amount - level, amount
                spent[seat] += payment
                street[seat] = amount
                pending = {other}
            actor = other
        if pending or len(board) != STREETS.get(phase):
            return None
        if showdown and (folded or phase != "river"):
            return None
        hole = revealed.get(1 - hero)
        out = []
        for phase, aggressive in first.items():
            prefix = public[: STREETS[phase]]
            if unpaired(prefix):
                made = rank_hand([*hole, *prefix])[0] > 0 if hole else None
                out.append(PostflopObservation(phase, aggressive, made))
        return tuple(out)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None


@dataclass(frozen=True)
class Tempering:
    street: str
    high_card: Counts
    pair_or_better: Counts
    evidence_weight: float
    score: float | None
    floor: float
    reason: str

    def to_dict(self):
        return asdict(self)


@dataclass
class PostflopEvidence:
    """Aggregate completed hands without storing cards or persistent priors."""

    eligible: dict[str, Counts] = field(default_factory=dict)
    revealed: dict[tuple[str, bool], Counts] = field(default_factory=dict)
    accepted_hands: int = 0
    rejected_hands: int = 0

    def observe(self, start, result, hero) -> None:
        delta = observations(start, result, hero)
        if delta is None:
            self.rejected_hands += 1
            return
        eligible, revealed = dict(self.eligible), dict(self.revealed)
        for item in delta:
            count = Counts(int(item.aggressive), 1)
            eligible[item.street] = eligible.get(item.street, Counts()) + count
            if item.made is not None:
                key = (item.street, item.made)
                revealed[key] = revealed.get(key, Counts()) + count
        self.eligible, self.revealed = eligible, revealed
        self.accepted_hands += 1

    def adjustments(
        self, base_floor=DEFAULT_RANGE.bluff_floor
    ) -> tuple[Tempering, ...]:
        out = []
        for street in STREETS:
            high = self.revealed.get((street, False), Counts())
            made = self.revealed.get((street, True), Counts())
            samples = min(high.opportunities, made.opportunities)
            weight = max(
                0.0,
                min(
                    1.0,
                    (samples - ACTIVATION_SAMPLES)
                    / (FULL_SAMPLES - ACTIVATION_SAMPLES),
                ),
            )
            score = None
            floor, reason = base_floor, "insufficient_evidence"
            if weight > 0:
                high_rate = (high.successes + 1) / (high.opportunities + 2)
                made_rate = (made.successes + 1) / (made.opportunities + 2)
                score = min(1.0, high_rate / made_rate)
                floor = base_floor + weight * (max(base_floor, score) - base_floor)
                reason = "tempered" if floor > base_floor else "fixed_floor"
            out.append(Tempering(street, high, made, weight, score, floor, reason))
        return tuple(out)

    def overrides(self) -> tuple[tuple[str, str, float], ...]:
        return tuple(
            sorted(
                (item.street, BET, item.floor)
                for item in self.adjustments()
                if item.floor > DEFAULT_RANGE.bluff_floor
            )
        )

    def snapshot(self) -> dict:
        return {
            "scope": "match_local_reveal_conditioned_first_bets",
            "accepted_hands": self.accepted_hands,
            "unsupported_hands": self.rejected_hands,
            "eligible": {k: asdict(v) for k, v in sorted(self.eligible.items())},
            "tempering": [item.to_dict() for item in self.adjustments()],
        }


@dataclass
class RangeDiagnostics:
    decisions: int = 0
    tempered_decisions: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    last_floors: tuple[tuple[str, float], ...] = ()

    def record(self, villain, reason: str) -> None:
        self.decisions += 1
        self.last_floors = villain.tempered if villain is not None else ()
        if self.last_floors:
            self.tempered_decisions += 1
            reason = "tempered"
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def snapshot(self) -> dict:
        return asdict(self)
