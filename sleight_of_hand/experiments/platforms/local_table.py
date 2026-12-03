"""Local heads-up No-Limit Hold'em table and hand state machine."""

from __future__ import annotations

import copy

from sleight_of_hand.holdem.equity import RANKS, SUITS, encode, rank_hand

PHASES = ("preflop", "flop", "turn", "river")
CONFIG_KEYS = {
    "small_blind",
    "big_blind",
    "starting_stack",
    "stack_mode",
    "pot_convention",
    "to_call_convention",
    "cap_bets_to_effective",
    "accounting_observer",
}


def full_deck() -> list[str]:
    return [rank + suit for rank in RANKS for suit in SUITS]


def check_config(config: dict) -> dict:
    if set(config) != CONFIG_KEYS:
        raise ValueError(
            f"local platform config needs exactly {sorted(CONFIG_KEYS)}; "
            f"got {sorted(config)}"
        )
    sb, bb, stack = config["small_blind"], config["big_blind"], config["starting_stack"]
    if not all(type(v) is int for v in (sb, bb, stack)) or not 0 < sb <= bb < stack:
        raise ValueError("invalid blinds or starting stack")
    if config["stack_mode"] not in {"reset", "carry"}:
        raise ValueError("stack_mode must be reset or carry")
    if config["pot_convention"] not in {"committed", "contestable"}:
        raise ValueError("pot_convention must be committed or contestable")
    if config["to_call_convention"] not in {"owed", "capped"}:
        raise ValueError("to_call_convention must be owed or capped")
    for key in ("cap_bets_to_effective", "accounting_observer"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    return config


class Hand:
    """One heads-up hand. Seat ``button`` posts the small blind."""

    def __init__(self, number, button, stacks, deck, config, round_id):
        self.number, self.button, self.round_id = number, button, round_id
        self.config = config
        self.bb = config["big_blind"]
        self.start_stacks = list(stacks)
        self.stack = list(stacks)
        self.holes = {0: deck[0:2], 1: deck[2:4]}
        self.runout = deck[4:9]
        self.board: list[str] = []
        self.street = [0, 0]
        self.total = [0, 0]
        self.history: list[dict] = []
        self.phase = "preflop"
        self.folded: int | None = None
        self.acted: set[int] = set()
        self.closed: set[int] = set()  # may call/fold but not re-raise
        self.last_increment = self.bb
        big = 1 - button
        self._post(button, "post_small_blind", config["small_blind"])
        self._post(big, "post_big_blind", self.bb)

    def _post(self, seat, action, amount):
        paid = min(amount, self.stack[seat])
        self._pay(seat, paid)
        self.history.append(self._entry(seat, action, paid))

    def _entry(self, seat, action, amount):
        return {
            "seat": seat,
            "action": action,
            "amount": amount,
            "phase": self.phase,
            "is_timeout": False,
        }

    def _pay(self, seat, amount):
        self.stack[seat] -= amount
        self.street[seat] += amount
        self.total[seat] += amount

    # --- reporting conventions ------------------------------------------------

    def unmatched(self) -> int:
        """Chips one player has committed that the other can never match."""
        return max(
            max(0, self.total[s] - (self.total[1 - s] + self.stack[1 - s]))
            for s in (0, 1)
        )

    def pot(self) -> int:
        committed = self.total[0] + self.total[1]
        if self.config["pot_convention"] == "contestable":
            return committed - self.unmatched()
        return committed

    # --- legality -------------------------------------------------------------

    def owed(self, seat) -> int:
        return max(0, self.street[1 - seat] - self.street[seat])

    def needs_action(self, seat) -> bool:
        if self.folded is not None or self.stack[seat] == 0:
            return False
        other = 1 - seat
        if self.stack[other] == 0 and self.street[seat] >= self.street[other]:
            return False  # nothing left to respond to
        return self.owed(seat) > 0 or seat not in self.acted

    def legal(self, seat) -> dict:
        other, owed = 1 - seat, self.owed(seat)
        valid = ["fold", "call"] if owed > 0 else ["check"]
        top = self.street[seat] + self.stack[seat]
        if self.config["cap_bets_to_effective"]:
            top = min(top, self.street[other] + self.stack[other])
        low = self.street[other] + max(self.last_increment, self.bb)
        can_raise = (
            self.stack[seat] > owed
            and self.stack[other] > 0
            and seat not in self.closed
            and top > self.street[other]
        )
        if can_raise:
            valid.append("raise")
        to_call = owed
        if self.config["to_call_convention"] == "capped":
            to_call = min(owed, self.stack[seat])
        return {
            "valid_actions": valid,
            "to_call": to_call,
            "min_raise": min(low, top) if can_raise else 0,
            "max_raise": top if can_raise else 0,
        }

    # --- actions --------------------------------------------------------------

    def apply(self, seat, action: str, amount: int) -> dict:
        """Apply a legal action; illegal ones are rejected like the server.

        A rejected action becomes the SDK's safe fallback (check, else fold)
        and is reported so the run records it.
        """
        legal = self.legal(seat)
        rejected = None
        if action == "all_in":
            action, amount = (
                ("raise", legal["max_raise"])
                if "raise" in legal["valid_actions"]
                else ("call", 0)
            )
        ok = action in legal["valid_actions"] and (
            action != "raise"
            or (
                type(amount) is int
                and legal["min_raise"] <= amount <= legal["max_raise"]
            )
        )
        if not ok:
            rejected = {"action": action, "amount": amount}
            action = "check" if "check" in legal["valid_actions"] else "fold"
            amount = 0
        other = 1 - seat
        if action == "fold":
            self.folded = seat
            paid = 0
        elif action == "check":
            paid = 0
        elif action == "call":
            paid = min(self.owed(seat), self.stack[seat])
            self._pay(seat, paid)
        else:  # raise to ``amount`` on this street
            increment = amount - self.street[other]
            paid = amount - self.street[seat]
            self._pay(seat, paid)
            if increment >= self.last_increment:
                self.last_increment = increment
                self.acted = set()
                self.closed = set()
            else:  # a short all-in does not reopen raising for prior actors
                self.closed |= self.acted
        self.acted.add(seat)
        recorded = amount if action == "raise" else paid
        self.history.append(self._entry(seat, action, recorded))
        return {
            "seat": seat,
            "action": action,
            "amount": recorded,
            "rejected": rejected,
        }

    def next_street(self) -> bool:
        """Advance; False once the hand needs no more betting decisions."""
        index = PHASES.index(self.phase)
        if index == 3:
            return False
        self.phase = PHASES[index + 1]
        self.board = self.runout[: (3, 4, 5)[index]]
        self.street = [0, 0]
        self.acted, self.closed = set(), set()
        self.last_increment = self.bb
        return True

    def settle(self) -> dict:
        totals = list(self.total)
        payouts = [0, 0]
        showdown = []
        if self.folded is not None:
            winner = 1 - self.folded
            payouts[winner] = totals[0] + totals[1]
            winners = [winner]
        else:
            self.board = list(self.runout)
            low = min(totals)
            for seat in (0, 1):  # return uncalled chips
                payouts[seat] += totals[seat] - low
            ranks = {
                s: rank_hand([encode(c) for c in self.holes[s] + self.board])
                for s in (0, 1)
            }
            showdown = [
                {"seat": s, "hole_cards": list(self.holes[s]), "rank": list(ranks[s])}
                for s in (0, 1)
            ]
            contested = 2 * low
            if ranks[0] == ranks[1]:
                winners = [0, 1]
                half = contested // 2
                payouts[0] += half
                payouts[1] += half
                payouts[1 - self.button] += contested - 2 * half  # odd chip: BB
            else:
                winner = 0 if ranks[0] > ranks[1] else 1
                winners = [winner]
                payouts[winner] += contested
        final = [self.stack[s] + payouts[s] for s in (0, 1)]
        if sum(final) != sum(self.start_stacks):
            raise AssertionError("chip conservation violated")
        return {
            "hand_number": self.number,
            "winner_seats": winners,
            "pot": totals[0] + totals[1],
            "payouts": [{"seat": s, "amount": payouts[s]} for s in (0, 1)],
            "showdown": showdown,
            "action_history": copy.deepcopy(self.history),
            "stacks": final,
            "board": list(self.board),
        }
