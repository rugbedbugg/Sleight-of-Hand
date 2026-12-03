"""Scripted opponent archetypes and probes for the local NLHE platform."""

from __future__ import annotations

import random

from chipzen import Action, GameState

from sleight_of_hand.holdem.equity import encode, rank_hand
from sleight_of_hand.holdem.hands import hand_class
from sleight_of_hand.holdem.preflop import PERCENTILES


class ScriptedSeat:
    """A Chipzen-hook-compatible scripted opponent; hooks default to no-ops."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.seat: int | None = None

    def on_match_start(self, message):
        for seat in message.get("seats", []):
            if seat.get("is_self"):
                self.seat = seat["seat"]

    def on_round_start(self, message): ...
    def on_turn_result(self, message): ...
    def on_phase_change(self, message): ...
    def on_round_result(self, message): ...
    def on_match_end(self, message): ...

    @staticmethod
    def passive(state: GameState) -> Action:
        return Action.check() if "check" in state.valid_actions else Action.call()


class CallingStation(ScriptedSeat):
    def decide(self, state):
        return self.passive(state)


class RandomLegal(ScriptedSeat):
    def decide(self, state):
        choice = self.rng.choice(state.valid_actions)
        if choice == "raise":
            top = min(state.max_raise, state.min_raise + state.pot)
            return Action.raise_to(
                self.rng.randint(state.min_raise, max(top, state.min_raise))
            )
        return Action(action=choice)


def strength_percentile(hole: list[str]) -> float:
    """Combo-weighted percentile of the hand class (0 = strongest)."""
    return PERCENTILES[hand_class(hole)][0]


class TightAggressive(ScriptedSeat):
    """A simple fixed TAG: card-strength thresholds, pot-fraction sizing."""

    def decide(self, state):
        hole = [str(c) for c in state.hole_cards]
        valid = state.valid_actions
        if state.phase == "preflop":
            top = strength_percentile(hole)
            facing = state.to_call > 0 and len(
                [h for h in state.action_history if h["action"] == "raise"]
            )
            if not facing:
                if "raise" in valid and top < 30.0:
                    return Action.raise_to(
                        max(state.min_raise, min(state.max_raise, 5 * state.to_call))
                    )
                return (
                    self.passive(state)
                    if "check" in valid or top < 55.0
                    else Action.fold()
                )
            if "raise" in valid and top < 5.0:
                return Action.raise_to(min(state.max_raise, state.min_raise * 2))
            return Action.call() if top < 15.0 else Action.fold()
        made = rank_hand([encode(c) for c in hole + [str(c) for c in state.board]])
        if made[0] >= 1:  # a pair or better
            if "raise" in valid:
                target = state.min_raise + (2 * state.pot) // 3
                return Action.raise_to(
                    max(state.min_raise, min(state.max_raise, target))
                )
            return self.passive(state)
        if "check" in valid:
            return Action.check()
        return Action.fold()


class PreflopArchetype(ScriptedSeat):
    """A fixed preflop type from public state and its own hand strength.

    Percent thresholds are combo-weighted strength percentiles (0 = best):
    as button, raise the strongest ``open_top`` and fold the rest; as big
    blind facing an open, re-raise the strongest ``three_bet_top``, call to
    ``defend_top``, fold the rest; check behind a limp. Facing a further
    raise or an all-in it continues with the strongest ``continue_top``.
    Postflop it plays fit-or-fold: pair or better calls, otherwise check or
    fold. No randomness and no knowledge of the other seat's cards. These
    are research fixtures that produce measurable tendencies (``btn_open``,
    ``bb_3bet``), not models of real players.
    """

    open_top = 70.0
    three_bet_top = 5.0
    defend_top = 60.0
    continue_top = 10.0
    open_bb = 2.5
    three_bet_mult = 3.0

    def _raise(self, state, target: float):
        if "raise" not in state.valid_actions or state.max_raise <= 0:
            return None
        target = max(state.min_raise, min(state.max_raise, round(target)))
        return Action.raise_to(target)

    @staticmethod
    def _big_blind(state) -> int:
        posts = [
            h["amount"] for h in state.action_history if h["action"] == "post_big_blind"
        ]
        return posts[0] if posts else 0

    def decide(self, state):
        valid = state.valid_actions
        hole = [str(c) for c in state.hole_cards]
        if state.phase != "preflop":
            made = rank_hand([encode(c) for c in hole + [str(c) for c in state.board]])
            if "check" in valid:
                return Action.check()
            return Action.call() if made[0] >= 1 else Action.fold()
        top = strength_percentile(hole)
        voluntary = [
            h for h in state.action_history if not h["action"].startswith("post_")
        ]
        raises = sum(h["action"] in ("raise", "all_in") for h in voluntary)
        if not voluntary:  # button, first in
            if top < self.open_top:
                action = self._raise(
                    state, round(self.open_bb * self._big_blind(state))
                )
                if action:
                    return action
            return Action.fold()
        if "check" in valid:  # behind a limp, or a free option
            return Action.check()
        if raises == 1 and len(voluntary) == 1:  # big blind facing an open
            if top < self.three_bet_top:
                action = self._raise(
                    state, self.three_bet_mult * voluntary[0]["amount"]
                )
                if action:
                    return action
            return Action.call() if top < self.defend_top else Action.fold()
        return Action.call() if top < self.continue_top else Action.fold()


class WideOpener(PreflopArchetype):
    """Opens almost every button hand; otherwise the shared simple defaults."""

    open_top = 95.0


class TightOpener(PreflopArchetype):
    """Opens only the strongest quarter of button hands."""

    open_top = 25.0


class ThreeBetHeavy(PreflopArchetype):
    """Re-raises a wide share of big-blind hands against a button open."""

    three_bet_top = 45.0
    defend_top = 75.0


class WideValueBettor(PreflopArchetype):
    """Opens wide, then bets made hands for value and bluffs a fixed share.

    Postflop with pair or better it bets about two thirds of the pot, and
    facing a bet it raises two pair or better, calls a pair and folds the
    rest. Without a pair it bets ``bluff_share`` of the time when checked to.
    The only randomness is that bluff draw, from the seat's own seeded RNG.
    """

    open_top = 80.0
    three_bet_top = 10.0
    defend_top = 70.0
    continue_top = 15.0
    bluff_share = 0.15

    def decide(self, state):
        if state.phase == "preflop":
            return super().decide(state)
        hole = [str(c) for c in state.hole_cards]
        made = rank_hand([encode(c) for c in hole + [str(c) for c in state.board]])
        if "check" in state.valid_actions:
            if made[0] >= 1 or self.rng.random() < self.bluff_share:
                action = self._raise(state, 2 * state.pot / 3)
                if action:
                    return action
            return Action.check()
        if made[0] >= 2:
            action = self._raise(state, state.min_raise + 2 * state.pot / 3)
            if action:
                return action
        return Action.call() if made[0] >= 1 else Action.fold()


def street_commit(state: GameState, seat: int) -> int:
    """Chips ``seat`` has put in on the current street, from public history."""
    total = 0
    for entry in state.action_history:
        if entry.get("phase") != state.phase or entry.get("seat") != seat:
            continue
        if entry.get("action") == "raise":
            total = entry["amount"]  # raise-to totals
        elif entry.get("action") in ("call", "post_small_blind", "post_big_blind"):
            total += entry["amount"]
    return total


class AccountingProbe(ScriptedSeat):
    """Engineers one covering postflop bet without tripping the observer early.

    The observer captures only the first hand where SOH faces a call of at
    least its stack (or the opponent has nothing behind), so before the target
    the probe never bets SOH's whole stack and never commits its own. It
    gathers chips with small raises and small value bets, and once it leads by
    ``margin`` it stops risking chips. The target is any hand where SOH has
    the button (so the probe acts first postflop) and the probe started with
    at least ``margin`` more chips: it calls into the flop without anyone
    all-in, then bets the maximum legal amount as the street's first action.
    After firing it only checks or folds.
    """

    def __init__(self, rng, margin: int):
        super().__init__(rng)
        self.margin = margin
        self.fired = False
        self.leading = False
        self.target = False

    def on_round_start(self, message):
        state = message["state"]
        stacks, hero = state["stacks"], self.seat
        self.leading = stacks[hero] >= stacks[1 - hero] + self.margin
        self.target = not self.fired and self.leading and state["dealer_seat"] != hero

    def _safe_raise(self, state, target: int):
        """A raise-to below both SOH's reach and our own all-in."""
        villain = 1 - self.seat
        reach = street_commit(state, villain) + state.opponent_stacks[0]
        target = min(target, state.max_raise - 1, reach - 1)
        if "raise" in state.valid_actions and target >= state.min_raise:
            return Action.raise_to(target)
        return None

    @staticmethod
    def _quiet(state):
        return Action.check() if "check" in state.valid_actions else Action.fold()

    def _affordable(self, state, limit: float) -> bool:
        return 0 < state.to_call < state.your_stack and state.to_call <= limit

    def decide(self, state):
        if self.fired:
            return self._quiet(state)
        if self.target:
            if state.phase == "preflop":
                if state.to_call == 0:
                    return Action.check()
                if (
                    self._affordable(state, state.your_stack)
                    and state.opponent_stacks[0]
                ):
                    return Action.call()  # reach the flop, nobody all-in
                return Action.fold()
            first = not any(h["phase"] == state.phase for h in state.action_history)
            if first and "raise" in state.valid_actions:
                self.fired = True  # first to act, no contribution: cover SOH
                return Action.raise_to(state.max_raise)
            return self._quiet(state)
        if self.leading:
            return self._quiet(state)  # protect the lead until SOH's button
        if state.phase == "preflop":
            if state.to_call <= self.margin // 2:
                raised = self._safe_raise(state, state.min_raise)
                if raised:
                    return raised
            if state.to_call == 0:
                return Action.check()
            # Sticky: a fold-prone probe is simply bullied out of every pot.
            if self._affordable(state, state.your_stack / 5):
                return Action.call()
            return Action.fold()
        hole = [str(c) for c in state.hole_cards]
        made = rank_hand([encode(c) for c in hole + [str(c) for c in state.board]])
        if made[0] >= 1:
            if state.to_call == 0:
                raised = self._safe_raise(state, state.min_raise + state.pot // 3)
                if raised:
                    return raised
            if self._affordable(state, min(state.pot, state.your_stack / 3)):
                return Action.call()
        return self._quiet(state)


SCRIPTED = {
    "calling_station": CallingStation,
    "random_legal": RandomLegal,
    "tag_simple": TightAggressive,
    # Exploit-sensitive preflop types; local fixtures, in no programme yet.
    "wide-opener": WideOpener,
    "tight-opener": TightOpener,
    "threebet-heavy": ThreeBetHeavy,
    # Postflop value-heavy reference for the range-equity ablation (E0007).
    "wide_value_bettor": WideValueBettor,
}
