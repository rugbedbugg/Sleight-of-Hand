"""Continuous Bayesian opponent model for unseen heads-up NLHE opponents.

Tracks public-action postflop tendencies alongside preflop OpponentMemory
beliefs using Beta-Binomial shrinkage from balanced population priors.
Adapts preflop range widths, postflop range narrowing and the five-parameter
betting policy smoothly without hardcoded opponent boxes or hole-card reads.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

from sleight_of_hand.policy.heuristic import PolicyParams

from .preflop import DEFAULT_PREFLOP, PreflopConfig
from .preflop_tables import WIDTHS
from .profiles import Counts, identifier
from .ranges import DEFAULT_RANGE, STREETS, RangeConfig

VERSION = "bayesian-opponent-model/v1"
MAX_HISTORY = 256
MAX_PENDING_STARTS = 16
POSTFLOP_TENDENCIES = (
    "pf_bet",
    "pf_check",
    "pf_fold_to_bet",
    "pf_call_bet",
    "pf_raise_bet",
)
PREFLOP_TENDENCIES = (
    "btn_open",
    "bb_iso",
    "bb_3bet",
    "bb_fold_open",
)
ALL_TENDENCIES = PREFLOP_TENDENCIES + POSTFLOP_TENDENCIES

BASE_POSTFLOP_PARAMS = PolicyParams(
    value_bet_threshold=0.52,
    call_threshold=0.34,
    bluff_freq=0.12,
    aggression=0.85,
    steepness=16.0,
)


@dataclass(frozen=True)
class TendencyPrior:
    mean: float
    strength: float

    def __post_init__(self):
        if not 0.0 < self.mean < 1.0:
            raise ValueError("prior mean must lie in (0, 1)")
        if not math.isfinite(self.strength) or self.strength <= 0.0:
            raise ValueError("prior strength must be finite and positive")


DEFAULT_PRIORS: dict[str, TendencyPrior] = {
    "btn_open": TendencyPrior(0.65, 10.0),
    "bb_iso": TendencyPrior(0.35, 10.0),
    "bb_3bet": TendencyPrior(0.16, 10.0),
    "bb_fold_open": TendencyPrior(0.35, 10.0),
    "pf_bet": TendencyPrior(0.45, 10.0),
    "pf_check": TendencyPrior(0.55, 10.0),
    "pf_fold_to_bet": TendencyPrior(0.42, 10.0),
    "pf_call_bet": TendencyPrior(0.46, 10.0),
    "pf_raise_bet": TendencyPrior(0.12, 10.0),
}


@dataclass(frozen=True)
class BetaPosterior:
    prior: TendencyPrior
    counts: Counts

    @property
    def alpha(self) -> float:
        return self.prior.mean * self.prior.strength + self.counts.successes

    @property
    def beta(self) -> float:
        failures = self.counts.opportunities - self.counts.successes
        return (1.0 - self.prior.mean) * self.prior.strength + failures

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def confidence(self) -> float:
        n = self.counts.opportunities
        return n / (n + self.prior.strength)

    def to_dict(self) -> dict:
        return {
            "successes": self.counts.successes,
            "opportunities": self.counts.opportunities,
            "prior_mean": self.prior.mean,
            "prior_strength": self.prior.strength,
            "mean": round(self.mean, 4),
            "confidence": round(self.confidence, 4),
        }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def extract_postflop_actions(
    start: dict, result: dict, hero: int
) -> tuple[tuple[str, Counts], ...] | None:
    """Extract public postflop action counts for villain from one completed hand.

    Reads only public action history and stacks. Never reads hole cards or
    showdowns. Declines timeouts, multiway stacks, non-monotonic streets and
    corrupted action histories.
    """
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
        if any(
            type(entry) is not dict or entry.get("is_timeout", False) is not False
            for entry in history
        ):
            return None

        phases = ("preflop", *STREETS)
        phase_index = 0
        villain = 1 - hero
        street = [0, 0]
        level = 0
        counts: dict[str, Counts] = {}

        def add(name: str, success: bool) -> None:
            counts[name] = counts.get(name, Counts()) + Counts(int(success), 1)

        for entry in history:
            seat = entry.get("seat")
            action = entry.get("action")
            amount = entry.get("amount", 0)
            phase = entry.get("phase", "preflop")
            if (
                type(seat) is not int
                or seat not in (0, 1)
                or type(action) is not str
                or type(amount) is not int
                or amount < 0
                or phase not in phases
            ):
                return None
            next_index = phases.index(phase)
            if next_index < phase_index:
                return None
            if next_index > phase_index:
                phase_index = next_index
                street = [0, 0]
                level = 0
            if action.startswith("post_"):
                if phase_index != 0:
                    return None
                street[seat] += amount
                level = max(level, street[seat])
                continue
            if action not in {"check", "call", "fold", "raise", "bet", "all_in"}:
                return None

            owed = max(0, level - street[seat])
            if phase_index > 0 and seat == villain:
                if owed == 0:
                    if action == "check":
                        add("pf_bet", False)
                        add("pf_check", True)
                    elif action in {"raise", "bet", "all_in"}:
                        add("pf_bet", True)
                        add("pf_check", False)
                    else:
                        return None
                else:
                    if action == "fold":
                        add("pf_fold_to_bet", True)
                        add("pf_call_bet", False)
                        add("pf_raise_bet", False)
                    elif action == "call":
                        add("pf_fold_to_bet", False)
                        add("pf_call_bet", True)
                        add("pf_raise_bet", False)
                    elif action in {"raise", "bet", "all_in"}:
                        add("pf_fold_to_bet", False)
                        add("pf_call_bet", False)
                        add("pf_raise_bet", True)
                    else:
                        return None

            if action == "call":
                street[seat] = level
            elif action in {"raise", "bet", "all_in"}:
                target = max(amount, street[seat])
                street[seat] = target
                level = max(level, target)

        return tuple(sorted(counts.items()))
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None


@dataclass(frozen=True)
class AdaptedStrategy:
    preflop_config: PreflopConfig
    range_config: RangeConfig
    params: PolicyParams
    posteriors: dict[str, BetaPosterior]

    def to_dict(self) -> dict:
        return {
            "preflop_widths": {
                "open_width": round(self.preflop_config.open_width, 2),
                "iso_width": round(self.preflop_config.iso_width, 2),
                "three_bet_width": round(self.preflop_config.three_bet_width, 2),
                "btn_raise_top": round(self.preflop_config.btn_raise_top, 2),
            },
            "range_config": asdict(self.range_config),
            "params": asdict(self.params),
            "posteriors": {k: v.to_dict() for k, v in sorted(self.posteriors.items())},
        }


def compute_strategy(
    posteriors: dict[str, BetaPosterior],
    base_preflop: PreflopConfig = DEFAULT_PREFLOP,
    base_params: PolicyParams = BASE_POSTFLOP_PARAMS,
) -> AdaptedStrategy:
    """Map continuous Beta posteriors to bounded preflop, range and betting configs."""
    btn_open = posteriors["btn_open"].mean
    bb_iso = posteriors["bb_iso"].mean
    bb_3bet = posteriors["bb_3bet"].mean
    bb_fold = posteriors["bb_fold_open"].mean

    pf_bet = posteriors["pf_bet"].mean
    pf_fold = posteriors["pf_fold_to_bet"].mean
    pf_call = posteriors["pf_call_bet"].mean
    pf_raise = posteriors["pf_raise_bet"].mean

    # 1. Preflop widths and button steal frequency
    open_w = _clamp(
        base_preflop.open_width
        + _clamp(100.0 * btn_open - base_preflop.open_width, -35.0, 20.0),
        float(WIDTHS[0]),
        95.0,
    )
    iso_w = _clamp(
        base_preflop.iso_width
        + _clamp(100.0 * bb_iso - base_preflop.iso_width, -25.0, 35.0),
        15.0,
        85.0,
    )
    three_bet_w = _clamp(
        base_preflop.three_bet_width
        + _clamp(100.0 * bb_3bet - base_preflop.three_bet_width, -20.0, 35.0),
        8.0,
        65.0,
    )
    btn_raise_top = _clamp(
        base_preflop.btn_raise_top
        + 35.0 * (bb_fold - 0.35)
        - 30.0 * max(0.0, bb_3bet - 0.16),
        50.0,
        88.0,
    )
    btn_play_top = max(base_preflop.btn_play_top, btn_raise_top + 4.0)
    preflop_cfg = replace(
        base_preflop,
        open_width=open_w,
        iso_width=iso_w,
        three_bet_width=three_bet_w,
        btn_raise_top=btn_raise_top,
        btn_play_top=min(95.0, btn_play_top),
    )

    # 2. Postflop range narrowing matched to villain's observed aggression
    bet_top = _clamp(100.0 * pf_bet + 10.0, 25.0, 95.0)
    raise_top = _clamp(100.0 * pf_raise + 18.0, 15.0, 85.0)
    excess_bet = max(0.0, pf_bet - 0.45) / 0.45
    excess_raise = max(0.0, pf_raise - 0.12) / 0.35
    tight_bet = max(0.0, 0.45 - pf_bet) / 0.35
    bluff_floor = _clamp(
        DEFAULT_RANGE.bluff_floor
        + 0.55 * excess_bet
        + 0.35 * excess_raise
        - 0.08 * tight_bet,
        0.08,
        0.92,
    )
    call_top = _clamp(100.0 * pf_call + 34.0, 60.0, 95.0)
    call_floor = _clamp(0.32 + 0.30 * max(0.0, pf_call - 0.46), 0.25, 0.60)
    raise_floor = _clamp(0.10 + 0.30 * excess_raise, 0.08, 0.45)
    range_cfg = RangeConfig(
        bet_top=bet_top,
        raise_top=raise_top,
        bluff_floor=bluff_floor,
        barrel_floor_boost=0.18,
        call_top=call_top,
        call_floor=call_floor,
        raise_floor=raise_floor,
    )

    # 3. Postflop five-parameter policy adaptation
    bluff_freq = _clamp(
        base_params.bluff_freq + 0.65 * (pf_fold - 0.42),
        0.0,
        0.38,
    )
    call_threshold = _clamp(
        base_params.call_threshold - 0.14 * (pf_bet - 0.45) - 0.12 * (pf_raise - 0.12),
        0.26,
        0.44,
    )
    value_bet_threshold = _clamp(
        base_params.value_bet_threshold
        - 0.16 * (pf_call - 0.46)
        + 0.18 * (pf_raise - 0.12),
        0.44,
        0.60,
    )
    value_bet_threshold = max(value_bet_threshold, call_threshold + 0.05)
    aggression = _clamp(
        base_params.aggression + 0.35 * (pf_call - 0.46) - 0.25 * (pf_fold - 0.42),
        0.60,
        1.0,
    )
    params = PolicyParams(
        value_bet_threshold=value_bet_threshold,
        call_threshold=call_threshold,
        bluff_freq=bluff_freq,
        aggression=aggression,
        steepness=base_params.steepness,
    ).clipped()

    return AdaptedStrategy(
        preflop_config=preflop_cfg,
        range_config=range_cfg,
        params=params,
        posteriors=posteriors,
    )


_PREV_STREET = {"flop": "preflop", "turn": "flop", "river": "turn"}
_POSTFLOP_VALUE_FRAC = {"flop": 0.55, "turn": 0.68, "river": 0.75}
_POSTFLOP_BLUFF_FRAC = {"flop": 0.45, "turn": 0.52, "river": 0.55}


def postflop_raise_amount(state: object, strength: float, params: PolicyParams) -> int:
    """Street- and strength-aware NLH postflop bet/raise-to target.

    Opening bets target a standard fraction of the pot scaled by opponent-model
    aggression instead of adding ``min_raise`` on top of a pot-sized bet.
    Raises add a controlled share of the pot-after-call above ``min_raise`` so
    raises land near 3x-4.5x instead of 5x+ or automatic shoves.
    """
    upper = state.max_raise
    lower = min(state.min_raise, upper)
    if state.to_call <= 0:
        if strength >= params.value_bet_threshold:
            base = _POSTFLOP_VALUE_FRAC.get(state.phase, 0.68)
            if strength >= 0.85:
                base += 0.10
            frac = min(0.95, base * (0.85 + 0.30 * params.aggression))
        else:
            frac = _POSTFLOP_BLUFF_FRAC.get(state.phase, 0.50)
        target = round(state.pot * frac)
        return max(lower, min(upper, target))
    pot_after_call = state.pot + min(state.to_call, state.your_stack)
    extra_frac = 0.65 if strength >= 0.85 else 0.40
    target = lower + round(pot_after_call * extra_frac)
    return max(lower, min(upper, target))


def is_oop_donk(state: object) -> bool:
    """Return True when hero acts first on a postflop street into the prior-street aggressor."""
    try:
        phase = state.phase
        if phase not in _PREV_STREET or state.to_call != 0:
            return False
        if "check" not in state.valid_actions:
            return False
        history = state.action_history
        if any(e.get("phase") == phase for e in history):
            return False
        prev = _PREV_STREET[phase]
        hero = int(state.your_seat)
        last_raiser = None
        for entry in history:
            if entry.get("phase", "preflop") != prev:
                continue
            if entry.get("action") in {"raise", "bet", "all_in"}:
                last_raiser = int(entry["seat"])
        return last_raiser is not None and last_raiser != hero
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def is_oop_flop_donk(state: object) -> bool:
    """Return True when hero acts first on the flop after calling a villain preflop raise."""
    return getattr(state, "phase", None) == "flop" and is_oop_donk(state)


def _current_street_raises(state: object) -> int:
    """Count aggressive actions already taken on the current postflop street."""
    try:
        phase = state.phase
        if phase not in _PREV_STREET:
            return 0
        return sum(
            1
            for entry in state.action_history
            if entry.get("phase") == phase
            and entry.get("action") in {"raise", "bet", "all_in"}
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return 0


def _prior_street_raised(state: object) -> bool:
    """Return True when the prior postflop street saw a raise over a bet."""
    try:
        prev = _PREV_STREET.get(state.phase)
        if prev not in _PREV_STREET:
            return False
        aggr = sum(
            1
            for entry in state.action_history
            if entry.get("phase") == prev
            and entry.get("action") in {"raise", "bet", "all_in"}
        )
        return aggr >= 2
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def adjust_deep_shove_width(
    context: object, width: float | None, shove: dict | None
) -> float | None:
    """Tighten assumed reshove range at deep stacks unless villain jams wide."""
    try:
        if getattr(context.facing, "value", None) != "shove":
            return width
        if not context.hero_acted:
            return width
        eff = float(context.effective_stack_bb)
        if eff < 35.0:
            return width
        if (
            shove is not None
            and shove.get("shoves", 0) >= 3
            and float(shove.get("adaptive_width", 0.0)) > 20.0
        ):
            return width
        cap = 7.5 if eff >= 50.0 else 10.0
        return cap if width is None else min(float(width), cap)
    except (AttributeError, TypeError, ValueError):
        return width


def adjust_postflop_params(state: object, params: PolicyParams) -> PolicyParams:
    """Restrain OOP donks, single-bet raises and call-offs vs postflop raises."""
    if is_oop_donk(state):
        if _prior_street_raised(state):
            return replace(
                params,
                value_bet_threshold=max(0.86, params.value_bet_threshold + 0.30),
                bluff_freq=0.0,
            ).clipped()
        return replace(
            params,
            value_bet_threshold=min(0.78, params.value_bet_threshold + 0.18),
            bluff_freq=params.bluff_freq * 0.25,
        ).clipped()
    phase = getattr(state, "phase", None)
    to_call = getattr(state, "to_call", 0)
    if phase in _PREV_STREET and to_call > 0:
        raises = _current_street_raises(state)
        if raises >= 2:
            call_boost = 0.10 if phase == "river" else 0.06 if phase == "turn" else 0.03
            return replace(
                params,
                call_threshold=min(0.58, params.call_threshold + call_boost),
                value_bet_threshold=max(0.86, params.value_bet_threshold + 0.26),
                aggression=min(params.aggression, 0.65),
            ).clipped()
        if raises == 1:
            raise_floor = 0.80 if phase == "river" else 0.74
            raise_boost = 0.24 if phase == "river" else 0.20
            return replace(
                params,
                value_bet_threshold=max(
                    raise_floor, params.value_bet_threshold + raise_boost
                ),
                aggression=min(params.aggression, 0.78),
            ).clipped()
    return params


class OpponentModel:
    """Match-local continuous Bayesian opponent model with fail-closed lifecycle."""

    def __init__(
        self,
        base_preflop: PreflopConfig = DEFAULT_PREFLOP,
        base_params: PolicyParams = BASE_POSTFLOP_PARAMS,
        priors: dict[str, TendencyPrior] | None = None,
    ) -> None:
        self.base_preflop = base_preflop
        self.base_params = base_params.clipped()
        self.priors = dict(DEFAULT_PRIORS if priors is None else priors)
        self._reset(None)

    def _reset(self, match_key: str | None) -> None:
        self.match_key = match_key
        self.ended = False
        self.postflop_counts: dict[str, Counts] = {}
        self.starts: dict[str, dict] = {}
        self.processed: set[str] = set()
        self.rejected: set[str] = set()
        self.accepted_hands = 0
        self.rejected_hands = 0
        self._anonymous_matches = 0
        self._cached_key: tuple | None = None
        self._cached_strategy: AdaptedStrategy | None = None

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
        delta = extract_postflop_actions(start, result, hero)
        if delta is None:
            self.rejected_hands += 1
            return False
        updated = dict(self.postflop_counts)
        for name, count in delta:
            updated[name] = updated.get(name, Counts()) + count
        self.postflop_counts = updated
        self.processed.add(key)
        self.starts.pop(key)
        self.accepted_hands += 1
        self._cached_key = None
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

    def _preflop_counts(self, memory: object | None) -> dict[str, Counts]:
        if memory is None:
            return {}
        try:
            if getattr(memory, "identity_conflict", False):
                return {}
            current = getattr(memory, "current", None)
            if type(current) is not dict:
                return {}
            return {
                name: current[name]
                for name in PREFLOP_TENDENCIES
                if name in current and isinstance(current[name], Counts)
            }
        except Exception:  # noqa: BLE001 - fail-closed on memory errors
            return {}

    def strategy(self, memory: object | None = None) -> AdaptedStrategy:
        preflop_counts = self._preflop_counts(memory)
        cache_key = (
            tuple(
                (k, preflop_counts[k].successes, preflop_counts[k].opportunities)
                for k in PREFLOP_TENDENCIES
                if k in preflop_counts
            ),
            tuple(
                (
                    k,
                    self.postflop_counts[k].successes,
                    self.postflop_counts[k].opportunities,
                )
                for k in POSTFLOP_TENDENCIES
                if k in self.postflop_counts
            ),
        )
        if cache_key == self._cached_key and self._cached_strategy is not None:
            return self._cached_strategy
        posteriors = {}
        for name in PREFLOP_TENDENCIES:
            posteriors[name] = BetaPosterior(
                self.priors[name], preflop_counts.get(name, Counts())
            )
        for name in POSTFLOP_TENDENCIES:
            posteriors[name] = BetaPosterior(
                self.priors[name], self.postflop_counts.get(name, Counts())
            )
        adapted = compute_strategy(posteriors, self.base_preflop, self.base_params)
        self._cached_key = cache_key
        self._cached_strategy = adapted
        return adapted

    def snapshot(self, memory: object | None = None) -> dict:
        return {
            "version": VERSION,
            "match_key": self.match_key,
            "ended": self.ended,
            "accepted_hands": self.accepted_hands,
            "rejected_hands": self.rejected_hands,
            "strategy": self.strategy(memory).to_dict(),
        }
