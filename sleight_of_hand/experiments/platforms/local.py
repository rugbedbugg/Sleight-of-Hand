"""Local heads-up No-Limit Hold'em platform.

The repository's engine is Leduc-only, so this module is the local *platform*:
a minimal HU NLHE dealer that owns local reality (deck, blinds, betting,
showdown, payouts) and drives seats through the same Chipzen-shaped hook
sequence the official SDK uses (``on_match_start``, ``on_round_start``,
``decide`` with ``GameState.from_turn_request``, ``on_turn_result``,
``on_phase_change``, ``on_round_result``, ``on_match_end``).

Where the hosted protocol is ambiguous the dealer does not guess silently:
pot reporting, ``to_call`` capping, round-start stack timing and bet capping
are explicit platform configuration recorded with every run. Local results
therefore describe this dealer's conventions, not Chipzen's.
"""

from __future__ import annotations

import copy
import io
import os
import random
from contextlib import contextmanager, redirect_stderr, redirect_stdout

from chipzen import GameState

from sleight_of_hand.policy.heuristic import PolicyParams

from ..model import Availability, OpponentRef
from ..spec import ExperimentSpec
from .base import Emit, MatchContext, MatchSummary, Platform, PlatformStatus
from .local_opponents import (
    SCRIPTED,
    AccountingProbe,
    CallingStation,
    PreflopArchetype,
    RandomLegal,
    ScriptedSeat,
    ThreeBetHeavy,
    TightAggressive,
    TightOpener,
    WideOpener,
    WideValueBettor,
    street_commit,
    strength_percentile,
)
from .local_table import CONFIG_KEYS, PHASES, Hand, check_config, full_deck

__all__ = [
    "ADAPTER_VERSION",
    "CONFIG_KEYS",
    "OBSERVER_ENV",
    "PHASES",
    "SCRIPTED",
    "AccountingProbe",
    "CallingStation",
    "Hand",
    "LocalPlatform",
    "PreflopArchetype",
    "RandomLegal",
    "ScriptedSeat",
    "ThreeBetHeavy",
    "TightAggressive",
    "TightOpener",
    "WideOpener",
    "WideValueBettor",
    "build_soh",
    "check_config",
    "full_deck",
    "opponent_seat",
    "street_commit",
    "strength_percentile",
]

ADAPTER_VERSION = "local-nlhe/1"
OBSERVER_ENV = (
    "SLEIGHT_CHIPZEN_ACCOUNTING_OBSERVER",
    "SLEIGHT_CHIPZEN_ACCOUNTING_STDOUT",
    "SLEIGHT_CHIPZEN_ACCOUNTING_LOG",
)


@contextmanager
def _observer_env(enabled: bool):
    saved = {k: os.environ.get(k) for k in OBSERVER_ENV}
    for key in OBSERVER_ENV:
        os.environ.pop(key, None)
    if enabled:
        os.environ["SLEIGHT_CHIPZEN_ACCOUNTING_OBSERVER"] = "1"
        os.environ["SLEIGHT_CHIPZEN_ACCOUNTING_STDOUT"] = "1"
    try:
        yield
    finally:
        for key, value in saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value


def build_soh(policy_config: dict, seed: int, observer: bool = False):
    """The canonical adapter, configured only through approved surfaces."""
    from bots.chipzen.bot import SleightOfHandBot

    from .priors import memory_for

    if policy_config.get("adaptive_range_equity", False) and not policy_config.get(
        "opponent_memory", True
    ):
        raise ValueError("adaptive_range_equity requires memory")
    if policy_config.get("specialist_selector", False) and (
        not policy_config.get("opponent_memory", True)
        or policy_config.get("historical_prior") is not None
    ):
        raise ValueError("specialist_selector requires fresh opponent memory")
    with _observer_env(observer):
        bot = SleightOfHandBot(
            params=PolicyParams(**policy_config.get("params", {})),
            seed=seed,
            samples=policy_config.get("samples", 128),
            opponent_memory=memory_for(policy_config),
            safe_exploit=policy_config.get("safe_exploit", False),
            range_equity=policy_config.get("range_equity", False),
            adaptive_range_equity=policy_config.get("adaptive_range_equity", False),
            skip_first_bet_narrowing=policy_config.get(
                "skip_first_bet_narrowing", False
            ),
            specialist_selector=policy_config.get("specialist_selector", False),
            opponent_model=policy_config.get("opponent_model", False),
        )
    if not policy_config.get("opponent_memory", True):
        bot.opponent_memory = None  # the adapter's supported "no memory" state
    return bot


def opponent_seat(ref: OpponentRef, seed: int, config: dict):
    rng = random.Random(seed)
    if ref.kind == "script" and ref.key in SCRIPTED:
        return SCRIPTED[ref.key](rng)
    if ref.kind == "probe" and ref.key == "accounting_cover":
        return AccountingProbe(rng, margin=2 * config["big_blind"])
    if ref.kind == "soh" and ref.key == "canonical":
        return build_soh({}, seed)
    raise ValueError(f"unknown local opponent {ref.qualified}")


# --- the platform ------------------------------------------------------------------


class LocalPlatform(Platform):
    name = "local"
    adapter_version = ADAPTER_VERSION

    def status(self, spec: ExperimentSpec | None = None) -> PlatformStatus:
        return PlatformStatus(Availability.AVAILABLE, "in-process dealer")

    def metadata(self) -> dict:
        import chipzen

        return {
            "adapter_version": ADAPTER_VERSION,
            "chipzen_sdk": chipzen.__version__,
            "dealer": "heads-up NLHE; button posts the small blind",
            "round_start_stacks": "before_blinds",
            "action_history_amounts": "raise-to totals per street; calls add chips",
            "hook_order": "SDK order; GameState via GameState.from_turn_request",
            "rejected_actions": "SDK safe fallback: check, else fold",
            "tie_odd_chip": "big blind",
        }

    def prepare(self, spec: ExperimentSpec) -> None:
        check_config(spec.platform_config)
        if spec.game_variant != "nlhe_hu":
            raise ValueError("local platform plays nlhe_hu only")
        for ref in spec.opponent_cohort:
            opponent_seat(ref, 0, spec.platform_config)

    def play_match(self, context: MatchContext, emit: Emit) -> MatchSummary:
        spec = context.spec
        config = check_config(spec.platform_config)
        seeds = context.seeds
        # Arm-independent, so paired arms see byte-identical inputs.
        match_id = f"local-{spec.experiment_id}-m{context.match_index:06d}"
        soh = build_soh(
            spec.policy_config, seeds["soh"], observer=config["accounting_observer"]
        )
        opponent = opponent_seat(context.opponent, seeds["opponent"], config)
        seats = {0: soh, 1: opponent}
        deck_rng = random.Random(seeds["deck"])
        emit(
            {
                "kind": "match_meta",
                "soh_seat": 0,
                "opponent": context.opponent.qualified,
                "seeds": dict(seeds),
                "match_id": match_id,
            }
        )

        def call(seat, hook, message):
            # Capture SOH's own output (warnings, opt-in observer frames).
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                value = getattr(seats[seat], hook)(message)
            if seat == 0 and (out.getvalue() or err.getvalue()):
                emit(
                    {
                        "kind": "seat_output",
                        "seat": seat,
                        "hook": hook,
                        "stdout": out.getvalue(),
                        "stderr": err.getvalue(),
                    }
                )
            return value

        def broadcast(hook, message):
            emit({"kind": "message", "to": [0, 1], "message": message})
            for seat in (0, 1):
                call(seat, hook, copy.deepcopy(message))

        for seat in (0, 1):
            start = {
                "type": "match_start",
                "match_id": match_id,
                "seats": [
                    {
                        "seat": s,
                        "participant_id": f"{match_id}-p{s}",
                        "is_self": s == seat,
                    }
                    for s in (0, 1)
                ],
                "game_config": {
                    "variant": "nlhe",
                    "starting_stack": config["starting_stack"],
                    "small_blind": config["small_blind"],
                    "big_blind": config["big_blind"],
                    "ante": 0,
                    "total_hands": spec.stopping.hands_per_match,
                },
            }
            emit({"kind": "message", "to": [seat], "message": start})
            call(seat, "on_match_start", start)

        stacks = [config["starting_stack"]] * 2
        net = [0, 0]  # cumulative chips won; stacks reset in "reset" mode
        played, ended = 0, "complete"
        for number in range(1, spec.stopping.hands_per_match + 1):
            if config["stack_mode"] == "reset":
                stacks = [config["starting_stack"]] * 2
            elif min(stacks) < config["big_blind"]:
                ended = "bust"
                break
            deck = full_deck()
            deck_rng.shuffle(deck)
            button = (number + context.match_index) % 2
            round_id = f"{match_id}-r{number:05d}"
            hand = Hand(number, button, stacks, deck, config, round_id)
            emit(
                {
                    "kind": "deal",
                    "hand": number,
                    "button": button,
                    "stacks": list(stacks),
                    "holes": {str(s): hand.holes[s] for s in (0, 1)},
                    "runout": hand.runout,
                }
            )
            for seat in (0, 1):
                message = {
                    "type": "round_start",
                    "match_id": match_id,
                    "round_id": round_id,
                    "round_number": number,
                    "state": {
                        "hand_number": number,
                        "dealer_seat": button,
                        "your_hole_cards": list(hand.holes[seat]),
                        "stacks": list(stacks),
                    },
                }
                emit({"kind": "message", "to": [seat], "message": message})
                call(seat, "on_round_start", message)
            self._betting(hand, seats, call, broadcast, emit, match_id, first=button)
            while hand.folded is None and hand.next_street():
                broadcast(
                    "on_phase_change",
                    {
                        "type": "phase_change",
                        "match_id": match_id,
                        "round_id": round_id,
                        "state": {"phase": hand.phase, "board": list(hand.board)},
                    },
                )
                self._betting(hand, seats, call, broadcast, emit, match_id, 1 - button)
            result = hand.settle()
            broadcast(
                "on_round_result",
                {
                    "type": "round_result",
                    "match_id": match_id,
                    "round_id": round_id,
                    "round_number": number,
                    "result": result,
                },
            )
            for seat in (0, 1):
                net[seat] += result["stacks"][seat] - hand.start_stacks[seat]
            stacks = result["stacks"]
            played = number
        broadcast(
            "on_match_end",
            {
                "type": "match_end",
                "match_id": match_id,
                "reason": ended,
                "results": [
                    {"seat": s, "score": stacks[s], "net_chips": net[s]} for s in (0, 1)
                ],
            },
        )
        for seat, bot in seats.items():
            diagnostics = getattr(bot, "range_diagnostics", None)
            if diagnostics is not None:
                memory = getattr(bot, "opponent_memory", None)
                evidence = getattr(memory, "postflop", None)
                emit(
                    {
                        "kind": "adaptive_range_summary",
                        "seat": seat,
                        "decisions": diagnostics.snapshot(),
                        "evidence": evidence.snapshot()
                        if evidence is not None
                        else None,
                    }
                )
            selector = getattr(bot, "specialist_selector", None)
            if selector is not None:
                emit(
                    {
                        "kind": "specialist_selector_summary",
                        "seat": seat,
                        "selector": selector.snapshot(),
                    }
                )
        return MatchSummary(
            match_index=context.match_index,
            hands=played,
            platform_ids={"match_id": match_id},
            ended=ended,
        )

    @staticmethod
    def _betting(hand, seats, call, broadcast, emit, match_id, first):
        seat = first
        while hand.folded is None:
            if not hand.needs_action(seat):
                if not hand.needs_action(1 - seat):
                    return
                seat = 1 - seat
                continue
            legal = hand.legal(seat)
            request = {
                "type": "turn_request",
                "match_id": match_id,
                "round_id": hand.round_id,
                "request_id": f"{hand.round_id}-a{len(hand.history)}",
                "seat": seat,
                "valid_actions": legal["valid_actions"],
                "state": {
                    "hand_number": hand.number,
                    "phase": hand.phase,
                    "board": list(hand.board),
                    "your_hole_cards": list(hand.holes[seat]),
                    "pot": hand.pot(),
                    "your_stack": hand.stack[seat],
                    "opponent_stacks": [hand.stack[1 - seat]],
                    "your_seat": seat,
                    "dealer_seat": hand.button,
                    "to_call": legal["to_call"],
                    "min_raise": legal["min_raise"],
                    "max_raise": legal["max_raise"],
                    "action_history": copy.deepcopy(hand.history),
                },
            }
            emit({"kind": "message", "to": [seat], "message": request})
            state = GameState.from_turn_request(
                request, your_seat=seat, dealer_seat=hand.button
            )
            action = call(seat, "decide", state)
            chosen = {
                "action": action.action,
                "amount": action.amount if action.action == "raise" else 0,
            }
            emit(
                {
                    "kind": "action",
                    "seat": seat,
                    "request_id": request["request_id"],
                    **chosen,
                }
            )
            applied = hand.apply(seat, chosen["action"], chosen["amount"])
            if applied["rejected"] is not None:
                emit({"kind": "rejected", "seat": seat, **applied["rejected"]})
            broadcast(
                "on_turn_result",
                {
                    "type": "turn_result",
                    "match_id": match_id,
                    "round_id": hand.round_id,
                    "is_timeout": False,
                    "details": {
                        "seat": seat,
                        "action": applied["action"],
                        "amount": applied["amount"],
                        "pot": hand.pot(),
                    },
                },
            )
            seat = 1 - seat
