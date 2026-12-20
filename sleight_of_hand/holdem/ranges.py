"""Heads-up villain ranges from public actions, and equity against them.

Season 6 measures postflop strength against a uniformly random hand, so a
villain's bets never make his hand look stronger. This module rebuilds a
weighted range from the hand's public history instead:

1. The villain's last preflop raise sets a top-``width`` region of the
   preflop strength order, using the widths :class:`PreflopConfig` already
   assumes. A passive preflop line keeps every combo.
2. Each later street where the villain bet or raised keeps the strongest
   made hands on that street's board at full weight. Every other combo keeps
   a floor weight, so bluffs stay possible and the range never empties.

Checks and calls never change the weights. Hole cards revealed at showdown
are never read. Every constant is provisional judgement, collected in
:class:`RangeConfig`; none is a solver or Nash value.
"""

from __future__ import annotations

import random
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

from .equity import DECK, encode, rank_hand
from .hands import CLASSES, class_combos
from .preflop import DEFAULT_PREFLOP, PreflopConfig, share_in_top

STREETS = {"flop": 3, "turn": 4, "river": 5}
AGGRESSIVE = ("raise", "all_in", "bet")
BET, RAISE = "bet", "raise"


@dataclass(frozen=True)
class RangeConfig:
    """Provisional narrowing constants; percent values are range shares.

    ``bet_top`` and ``raise_top`` are the share of the villain's current
    range, by made-hand strength on that street's board, kept at full weight
    after he bets first or raises over our bet. ``bluff_floor`` is the weight
    every other combo keeps. Set ``skip_first_bet_narrowing`` to omit BET-class
    street updates.
    """

    bet_top: float = 50.0
    raise_top: float = 30.0
    bluff_floor: float = 0.15
    skip_first_bet_narrowing: bool = False
    barrel_floor_boost: float = 0.0
    call_top: float = 100.0
    call_floor: float = 0.25
    raise_floor: float | None = None

    def __post_init__(self):
        if type(self.skip_first_bet_narrowing) is not bool:
            raise ValueError("skip_first_bet_narrowing must be a bool")
        for value in (self.bet_top, self.raise_top, self.call_top):
            if not 0.0 < value <= 100.0:
                raise ValueError("kept shares must be in (0, 100]")
        if not 0.0 < self.bluff_floor <= 1.0:
            raise ValueError("bluff_floor must be in (0, 1]")
        if not 0.0 <= self.barrel_floor_boost <= 1.0:
            raise ValueError("barrel_floor_boost must be in [0, 1]")
        if not 0.0 < self.call_floor <= 1.0:
            raise ValueError("call_floor must be in (0, 1]")
        if self.raise_floor is not None and not 0.0 < self.raise_floor <= 1.0:
            raise ValueError("raise_floor must be in (0, 1]")


DEFAULT_RANGE = RangeConfig()


@dataclass(frozen=True)
class VillainRange:
    """Live combos with positive weights, plus the evidence that shaped them."""

    combos: tuple[tuple[int, int], ...]
    weights: tuple[float, ...]
    preflop_width: float
    aggression: tuple[tuple[str, str], ...]  # (street, BET | RAISE)
    tempered: tuple[tuple[str, float], ...] = ()


def checked_overrides(overrides, config=DEFAULT_RANGE):
    if type(overrides) is not tuple:
        raise ValueError("floor overrides must be an immutable tuple")
    if config.skip_first_bet_narrowing and overrides:
        raise ValueError("floor overrides require first-bet narrowing")
    checked = []
    for item in overrides:
        if type(item) is not tuple or len(item) != 3:
            raise ValueError("invalid floor override")
        street, kind, value = item
        if (
            type(street) is not str
            or street not in STREETS
            or kind != BET
            or type(value) not in (int, float)
            or not config.bluff_floor <= value <= 1.0
        ):
            raise ValueError("invalid floor override")
        checked.append((street, kind, float(value)))
    checked.sort()
    if len({item[:2] for item in checked}) != len(checked):
        raise ValueError("duplicate floor override")
    return tuple(checked)


def preflop_width(history: list[dict], villain: int, config: PreflopConfig) -> float:
    """Width of the region behind the villain's last preflop raise.

    Raises are counted across both players: the first is an open by the
    button or an iso-raise by the big blind over a limp, the second a 3-bet,
    any later one a 4-bet or more. A passive line keeps all combos (100).
    """
    width, raises, limped = 100.0, 0, False
    for entry in history:
        if entry.get("phase", "preflop") != "preflop":
            continue
        action, seat = entry["action"], int(entry["seat"])
        if action.startswith("post_"):
            continue
        if action == "call" and raises == 0 and seat != villain:
            limped = True  # hero, the button, completed first in
        if action not in AGGRESSIVE:
            continue
        raises += 1
        if seat != villain:
            continue
        if raises == 1:
            width = config.iso_width if limped else config.open_width
        elif raises == 2:
            width = config.three_bet_width
        else:
            width = config.four_bet_width
    return width


def street_aggression(history: list[dict], villain: int) -> tuple[tuple[str, str], ...]:
    """The villain's strongest aggression on each postflop street, in order.

    A first bet on a street is ``BET``; a raise after our own bet on that
    street is ``RAISE``. Streets without villain aggression are omitted.
    """
    found: dict[str, str] = {}
    hero_bet = {street: False for street in STREETS}
    for entry in history:
        street = entry.get("phase", "preflop")
        if street not in STREETS or entry["action"] not in AGGRESSIVE:
            continue
        if int(entry["seat"]) != villain:
            hero_bet[street] = True
        elif hero_bet[street]:
            found[street] = RAISE
        else:
            found.setdefault(street, BET)
    return tuple((street, found[street]) for street in STREETS if street in found)


def street_calls(history: list[dict], villain: int) -> frozenset[str]:
    """Postflop streets where the villain called a hero bet without betting or raising."""
    hero_bet: set[str] = set()
    villain_called: set[str] = set()
    villain_aggr: set[str] = set()
    for entry in history:
        street = entry.get("phase", "preflop")
        if street not in STREETS:
            continue
        seat, action = int(entry["seat"]), entry["action"]
        if action in AGGRESSIVE:
            if seat == villain:
                villain_aggr.add(street)
            else:
                hero_bet.add(street)
        elif action == "call" and seat == villain and street in hero_bet:
            villain_called.add(street)
    return frozenset(villain_called - villain_aggr)


def _preflop_weights(width: float, dead: set[int]):
    combos, weights = [], []
    for label in CLASSES:
        weight = share_in_top(label, width)
        if weight <= 0.0:
            continue
        for combo in class_combos(label):
            if combo[0] not in dead and combo[1] not in dead:
                combos.append(combo)
                weights.append(weight)
    return combos, weights


def narrow(combos, weights, board: list[int], keep: float, floor: float) -> list[float]:
    """Reweight a range after one aggressive action on ``board``.

    Combos are ordered by made-hand strength. The strongest ``keep`` percent
    of the current weight keeps full weight and the rest ``floor``. Equal
    hands form one block, and only the block on the boundary mixes, so the
    kept region is exactly ``keep`` percent and tied hands are never split.
    """
    total = sum(weights)
    blocks: dict[tuple, list[int]] = {}
    for i, combo in enumerate(combos):
        blocks.setdefault(rank_hand([*combo, *board]), []).append(i)
    out = list(weights)
    seen = 0.0
    target = keep / 100.0 * total
    for strength in sorted(blocks, reverse=True):
        members = blocks[strength]
        mass = sum(weights[i] for i in members)
        inside = max(0.0, min(1.0, (target - seen) / mass)) if mass else 0.0
        factor = floor + (1.0 - floor) * inside
        for i in members:
            out[i] = weights[i] * factor
        seen += mass
    return out


def diagnose_range(
    state,
    preflop_config: PreflopConfig = DEFAULT_PREFLOP,
    config: RangeConfig = DEFAULT_RANGE,
    overrides: tuple = (),
) -> tuple[VillainRange | None, str]:
    """Build the villain's range, or ``(None, reason)`` naming why not.

    Declines anything but a heads-up flop, turn or river with readable cards
    and history, so the caller can fall back to Season 6's uniform estimate.
    The reason is ``"ok"`` on success.
    """
    overrides = checked_overrides(overrides, config)
    if state.phase not in STREETS or len(state.board) != STREETS[state.phase]:
        return None, "not_postflop"
    if len(state.opponent_stacks) != 1:
        return None, "not_heads_up"
    try:
        hole = [encode(str(c)) for c in state.hole_cards]
        board = [encode(str(c)) for c in state.board]
        if len(hole) != 2 or len(set(hole + board)) != len(hole) + len(board):
            return None, "bad_cards"
        hero = int(state.your_seat)
        seats = {int(e["seat"]) for e in state.action_history}
        if hero not in seats or len(seats) != 2:
            return None, "bad_seats"
        (villain,) = seats - {hero}
        width = preflop_width(state.action_history, villain, preflop_config)
        aggression = street_aggression(state.action_history, villain)
        called_streets = (
            street_calls(state.action_history, villain)
            if config.call_top < 100.0
            else frozenset()
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None, "unreadable_history"

    combos, weights = _preflop_weights(width, set(hole + board))
    floors = {(street, kind): value for street, kind, value in overrides}
    tempered = []
    aggr_by_street = dict(aggression)
    aggr_index = 0
    for street in STREETS:
        if street in aggr_by_street:
            kind = aggr_by_street[street]
            street_index = aggr_index
            aggr_index += 1
            if kind == BET and config.skip_first_bet_narrowing:
                continue
            keep = config.raise_top if kind == RAISE else config.bet_top
            board_then = board[: STREETS[street]]
            floor = (
                config.raise_floor
                if kind == RAISE and config.raise_floor is not None
                else config.bluff_floor
            )
            if street_index > 0 and kind == BET and config.barrel_floor_boost > 0.0:
                floor = min(0.95, floor + config.barrel_floor_boost)
            if len({card // 4 for card in board_then}) == len(board_then):
                floor = floors.get((street, kind), floor)
            if floor > config.bluff_floor:
                tempered.append((street, floor))
            weights = narrow(combos, weights, board_then, keep, floor)
        elif street in called_streets:
            board_then = board[: STREETS[street]]
            weights = narrow(
                combos, weights, board_then, config.call_top, config.call_floor
            )
    if not combos or sum(weights) <= 0.0:
        return None, "empty_range"
    return (
        VillainRange(tuple(combos), tuple(weights), width, aggression, tuple(tempered)),
        "ok",
    )


def equity_vs_range(
    hole: list[str],
    board: list[str],
    villain: VillainRange,
    rng: random.Random,
    samples: int = 128,
) -> float:
    """Expected showdown share against combos drawn by weight.

    Each trial draws one villain combo by weight, then the unseen runout from
    the remaining deck. Ties split the pot, as in :func:`estimate_equity`.
    """
    if not 1 <= samples <= 512:
        raise ValueError("expected 1–512 equity samples")
    own, public = [encode(c) for c in hole], [encode(c) for c in board]
    known = set(own + public)
    missing = 5 - len(public)
    cumulative = list(accumulate(villain.weights))
    total = cumulative[-1]
    share = 0.0
    for _ in range(samples):
        pick = min(bisect_right(cumulative, rng.random() * total), len(cumulative) - 1)
        theirs = villain.combos[pick]
        deck = [card for card in DECK if card not in known and card not in theirs]
        completed = public + rng.sample(deck, missing)
        ours, other = rank_hand(own + completed), rank_hand([*theirs, *completed])
        share += 1.0 if ours > other else 0.5 if ours == other else 0.0
    return share / samples


class RangeEstimator:
    """Range-aware postflop strength with a per-hand weight cache.

    Weights depend only on the cards, the villain's preflop width and his
    postflop aggression, so repeated decisions in one hand reuse them.
    """

    def __init__(
        self,
        preflop_config: PreflopConfig = DEFAULT_PREFLOP,
        config: RangeConfig = DEFAULT_RANGE,
    ) -> None:
        self.preflop_config = preflop_config
        self.config = config
        self._cache: dict[tuple, tuple[VillainRange | None, str]] = {}

    def villain_range(
        self, state, overrides: tuple = ()
    ) -> tuple[VillainRange | None, str]:
        overrides = checked_overrides(overrides, self.config)
        try:
            key = (
                overrides,
                tuple(str(c) for c in state.hole_cards),
                tuple(str(c) for c in state.board),
                tuple(
                    (e.get("phase"), e.get("seat"), e.get("action"))
                    for e in state.action_history
                ),
            )
        except (TypeError, AttributeError):
            return diagnose_range(state, self.preflop_config, self.config, overrides)
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()  # bounded: one hand needs a handful
            self._cache[key] = diagnose_range(
                state, self.preflop_config, self.config, overrides
            )
        return self._cache[key]
