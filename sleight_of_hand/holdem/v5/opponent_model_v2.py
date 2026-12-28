"""Street- and sizing-aware online Bayesian opponent model for v5."""

from __future__ import annotations

from dataclasses import dataclass

from sleight_of_hand.holdem.opponent_model import (
    MAX_HISTORY,
    MAX_PENDING_STARTS,
    BetaPosterior,
    TendencyPrior,
)
from sleight_of_hand.holdem.profiles import Counts, identifier

from .archetype_posterior import _GTO_ONLY, compute_archetype_posterior

STREETS = ("flop", "turn", "river")
AGGRESSIVE = frozenset({"raise", "bet", "all_in"})

PRIORS_V2: dict[str, TendencyPrior] = {
    # Preflop (fast shrinkage for 25-45 hand elimination matches)
    "btn_open": TendencyPrior(0.72, 5.0),
    "btn_limp": TendencyPrior(0.12, 5.0),
    "bb_iso": TendencyPrior(0.34, 5.0),
    "bb_3bet": TendencyPrior(0.15, 6.0),
    "bb_fold_open": TendencyPrior(0.34, 5.0),
    "btn_fold_3bet": TendencyPrior(0.45, 5.0),
    # Postflop street aggression
    "flop_bet": TendencyPrior(0.58, 4.0),
    "turn_bet": TendencyPrior(0.46, 4.0),
    "river_bet": TendencyPrior(0.36, 4.0),
    # Postflop fold-to-bet (hierarchical: pooled fold_any + street-specific)
    "fold_any": TendencyPrior(0.41, 3.5),
    "fold_flop": TendencyPrior(0.40, 4.0),
    "fold_turn": TendencyPrior(0.42, 4.0),
    "fold_river": TendencyPrior(0.44, 4.0),
    # Postflop raises, donks & sizing mix
    "pf_raise": TendencyPrior(0.13, 4.5),
    "pf_donk": TendencyPrior(0.08, 5.0),
    "bet_small": TendencyPrior(0.30, 5.0),
    "bet_overbet": TendencyPrior(0.16, 5.0),
}


@dataclass(frozen=True)
class OpponentProfile:
    btn_open: float
    btn_limp: float
    bb_iso: float
    bb_3bet: float
    bb_fold_open: float
    btn_fold_3bet: float
    flop_bet: float
    turn_bet: float
    river_bet: float
    fold_any: float
    fold_flop: float
    fold_turn: float
    fold_river: float
    pf_raise: float
    pf_donk: float
    bet_small: float
    bet_overbet: float
    hands_observed: int
    archetype_weights: tuple[float, ...] = _GTO_ONLY

    @property
    def exploit_mass(self) -> float:
        """Posterior probability mass on non-GTO exploitable archetypes."""
        if not self.archetype_weights:
            return 0.0
        return max(0.0, min(1.0, 1.0 - self.archetype_weights[0]))

    @property
    def agg_bias(self) -> float:
        """Normalized postflop aggression deviation from balanced baseline."""
        avg_bet = 0.45 * self.flop_bet + 0.35 * self.turn_bet + 0.20 * self.river_bet
        return avg_bet - 0.49

    @property
    def raise_bias(self) -> float:
        return self.pf_raise - 0.13

    @property
    def overbet_bias(self) -> float:
        return self.bet_overbet - 0.16


def extract_v2_observations(
    start: dict, result: dict, hero: int
) -> tuple[tuple[str, Counts], ...] | None:
    """Extract public preflop, postflop-street and sizing counts for villain."""
    try:
        if type(hero) is not int or hero not in (0, 1):
            return None
        if any(
            payload.get(flag, False) is not False
            for payload in (start, result)
            for flag in ("is_timeout", "timeout")
        ):
            return None
        stacks = start.get("stacks")
        history = result.get("action_history")
        if (
            type(stacks) is not list
            or len(stacks) != 2
            or any(type(v) is not int or v <= 0 for v in stacks)
            or type(history) is not list
            or not 2 <= len(history) <= MAX_HISTORY
        ):
            return None

        villain = 1 - hero
        phases = ("preflop", *STREETS)
        phase_idx = 0
        pot = 0
        street = [0, 0]
        level = 0
        sb_seat = None
        pf_raises = 0
        pf_aggressor = None
        first_pf_vol = True
        street_actions = 0
        counts: dict[str, Counts] = {}

        def add(name: str, ok: bool) -> None:
            counts[name] = counts.get(name, Counts()) + Counts(int(ok), 1)

        for entry in history:
            if type(entry) is not dict or entry.get("is_timeout", False) is not False:
                return None
            seat = entry.get("seat")
            act = entry.get("action")
            amt = entry.get("amount", 0)
            phase = entry.get("phase", "preflop")
            if (
                type(seat) is not int
                or seat not in (0, 1)
                or type(act) is not str
                or type(amt) is not int
                or amt < 0
                or phase not in phases
            ):
                return None
            next_idx = phases.index(phase)
            if next_idx < phase_idx:
                return None
            if next_idx > phase_idx:
                phase_idx = next_idx
                street = [0, 0]
                level = 0
                street_actions = 0

            if act.startswith("post_"):
                if act == "post_small_blind":
                    sb_seat = seat
                if act != "post_ante":
                    street[seat] += amt
                    level = max(level, street[seat])
                pot += amt
                continue

            if act not in {"check", "call", "fold", "raise", "bet", "all_in"}:
                return None

            owed = max(0, level - street[seat])
            pot_before = max(1, pot)
            if act == "call":
                added = owed
                street[seat] = level
                pot += added
            elif act in AGGRESSIVE:
                target = max(amt, street[seat])
                added = max(0, target - street[seat])
                street[seat] = target
                pot += added
            else:
                added = 0

            if phase_idx == 0:
                if seat == villain:
                    if first_pf_vol and seat == sb_seat:
                        add("btn_open", act in AGGRESSIVE)
                        add("btn_limp", act == "call")
                    elif seat != sb_seat and pf_raises == 0 and owed == 0:
                        add("bb_iso", act in AGGRESSIVE)
                    elif seat != sb_seat and pf_raises == 1 and owed > 0:
                        add("bb_3bet", act in AGGRESSIVE)
                        add("bb_fold_open", act == "fold")
                    elif seat == sb_seat and pf_raises == 2 and owed > 0:
                        add("btn_fold_3bet", act == "fold")
                first_pf_vol = False
                if act in AGGRESSIVE and street[seat] > level:
                    pf_raises += 1
                    pf_aggressor = seat
                    level = street[seat]
            else:
                sname = phases[phase_idx]
                if seat == villain:
                    if owed == 0:
                        is_bet = act in AGGRESSIVE
                        add(f"{sname}_bet", is_bet)
                        if (
                            sname == "flop"
                            and street_actions == 0
                            and pf_aggressor == hero
                        ):
                            add("pf_donk", is_bet)
                        if is_bet:
                            ratio = added / pot_before
                            add("bet_small", ratio <= 0.42)
                            add("bet_overbet", ratio >= 0.90)
                    else:
                        add("fold_any", act == "fold")
                        add(f"fold_{sname}", act == "fold")
                        add("pf_raise", act in AGGRESSIVE)
                street_actions += 1
                if act in AGGRESSIVE and street[seat] > level:
                    level = street[seat]

        return tuple(sorted(counts.items()))
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None


class OpponentModelV2:
    """Match-local street- and sizing-aware Bayesian opponent model."""

    def __init__(self, priors: dict[str, TendencyPrior] | None = None) -> None:
        self.priors = dict(PRIORS_V2 if priors is None else priors)
        self._reset(None)

    def _reset(self, match_key: str | None) -> None:
        self.match_key = match_key
        self.ended = False
        self.counts: dict[str, Counts] = {}
        self.starts: dict[str, dict] = {}
        self.processed: set[str] = set()
        self.rejected: set[str] = set()
        self.accepted_hands = 0
        self._anonymous_matches = 0
        self._cached_profile: OpponentProfile | None = None

    def begin_match(self, key: str) -> None:
        identifier(key)
        if self.match_key == key:
            return
        self._reset(key)

    def record_start(self, key: str | None, state: object) -> None:
        try:
            identifier(key)
        except ValueError:
            return
        if (
            self.match_key is None
            or self.ended
            or key in self.processed
            or key in self.rejected
            or type(state) is not dict
        ):
            return
        stacks = state.get("stacks")
        if (
            type(stacks) is not list
            or len(stacks) != 2
            or any(type(x) is not int or x <= 0 for x in stacks)
        ):
            return
        clean = {
            "stacks": list(stacks),
            "is_timeout": any(
                state.get(flag, False) is not False
                for flag in ("is_timeout", "timeout")
            ),
        }
        if key in self.starts:
            if self.starts[key] != clean:
                self.starts.pop(key)
                self.rejected.add(key)
            return
        self.starts[key] = clean
        while len(self.starts) > MAX_PENDING_STARTS:
            self.starts.pop(next(iter(self.starts)))

    def observe_result(self, key: str | None, result: object, hero: int | None) -> bool:
        try:
            identifier(key)
        except ValueError:
            return False
        if self.ended or key is None or key in self.processed:
            return False
        start = self.starts.get(key)
        if start is None or type(result) is not dict:
            return False
        delta = extract_v2_observations(start, result, hero)
        if delta is None:
            return False
        for name, cnt in delta:
            self.counts[name] = self.counts.get(name, Counts()) + cnt
        self.processed.add(key)
        self.starts.pop(key)
        self.accepted_hands += 1
        self._cached_profile = None
        return True

    def notify(self, event: str, message: object, hero: int | None) -> None:
        if type(message) is not dict:
            return
        if event in {"match_start", "reconnected"}:
            key = message.get("match_id")
            if key is None:
                if self.match_key is not None and not self.ended:
                    key = self.match_key
                else:
                    self._anonymous_matches += 1
                    key = f"anonymous-match-{self._anonymous_matches}"
            try:
                identifier(key)
            except ValueError:
                return
            self.begin_match(key)
        elif event == "match_end":
            if message.get("match_id", self.match_key) == self.match_key:
                self.ended = True
                self.starts = {}
        elif event in {"round_start", "round_result"}:
            if message.get("match_id", self.match_key) != self.match_key:
                return
            key = message.get("round_id")
            value = message.get("state" if event == "round_start" else "result")
            if key is None and type(value) is dict:
                hand = value.get("hand_number")
                if type(hand) is int and hand > 0:
                    key = f"hand:{hand}"
            if event == "round_start":
                self.record_start(key, value)
            else:
                self.observe_result(key, value, hero)

    def profile(self) -> OpponentProfile:
        if self._cached_profile is not None:
            return self._cached_profile

        def mean(name: str) -> float:
            return BetaPosterior(
                self.priors[name], self.counts.get(name, Counts())
            ).mean

        fold_any = mean("fold_any")

        def street_fold(name: str) -> float:
            # Empirical Bayes: only shrink downward toward fold_any (calling stations),
            # never inflate turn/river fold rates from high flop-fold rates.
            base_prior = self.priors[name]
            prior_mean = min(base_prior.mean, max(0.08, fold_any))
            cnt = self.counts.get(name, Counts())
            return BetaPosterior(
                TendencyPrior(prior_mean, base_prior.strength), cnt
            ).mean

        self._cached_profile = OpponentProfile(
            btn_open=mean("btn_open"),
            btn_limp=mean("btn_limp"),
            bb_iso=mean("bb_iso"),
            bb_3bet=mean("bb_3bet"),
            bb_fold_open=mean("bb_fold_open"),
            btn_fold_3bet=mean("btn_fold_3bet"),
            flop_bet=mean("flop_bet"),
            turn_bet=mean("turn_bet"),
            river_bet=mean("river_bet"),
            fold_any=fold_any,
            fold_flop=street_fold("fold_flop"),
            fold_turn=street_fold("fold_turn"),
            fold_river=street_fold("fold_river"),
            pf_raise=mean("pf_raise"),
            pf_donk=mean("pf_donk"),
            bet_small=mean("bet_small"),
            bet_overbet=mean("bet_overbet"),
            hands_observed=self.accepted_hands,
            archetype_weights=compute_archetype_posterior(self.counts),
        )
        return self._cached_profile
