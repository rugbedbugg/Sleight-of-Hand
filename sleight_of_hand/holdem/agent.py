"""SDK-independent Hold'em decisions using the existing preflop/equity policies."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace

from sleight_of_hand.holdem import preflop
from sleight_of_hand.holdem.decision import Decision, DecisionState
from sleight_of_hand.holdem.equity import estimate_equity
from sleight_of_hand.holdem.exploit import ExploitAdjustment, SafeExploitController
from sleight_of_hand.holdem.hands import hand_class
from sleight_of_hand.holdem.memory import OpponentMemory
from sleight_of_hand.holdem.opponent import OPEN, RESHOVE, ShoveModel
from sleight_of_hand.holdem.opponent_model import (
    OpponentModel,
    adjust_deep_shove_width,
    adjust_postflop_params,
    postflop_raise_amount,
)
from sleight_of_hand.holdem.postflop import RangeDiagnostics
from sleight_of_hand.holdem.ranges import (
    DEFAULT_RANGE,
    RangeEstimator,
    checked_overrides,
    equity_vs_range,
)
from sleight_of_hand.holdem.specialist import SpecialistSelector
from sleight_of_hand.holdem.v5.engine import EngineV5
from sleight_of_hand.policy.actions import ActionType
from sleight_of_hand.policy.heuristic import (
    DEFAULT_PARAMS,
    PolicyParams,
    action_probs_from_strength,
    sample_action,
)


def live_opponents(state: DecisionState) -> int:
    """Seat-indexed stacks include folded players; zero stacks can be all-in."""
    seats = set(range(len(state.opponent_stacks) + 1)) - {state.your_seat}
    folded = {
        entry.get("seat")
        for entry in state.action_history
        if entry.get("action") == "fold"
    }
    return len(seats - folded)


def raise_amount(state: DecisionState, aggression: float) -> int:
    """Use a pot-based raise-to target, bounded by the server's legal totals.

    The minimum already includes the current bet and minimum increment.
    Add up to a pot-sized amount above that minimum as aggression increases;
    never interpret the resulting amount as chips to add to a previous bet.
    """
    upper = state.max_raise
    lower = min(state.min_raise, upper)  # short all-in below the normal minimum
    extra = round((state.pot + min(state.to_call, state.your_stack)) * aggression)
    return max(lower, min(upper, lower + extra))


def betting_params(state: DecisionState, params: PolicyParams) -> PolicyParams:
    """Adjust equity thresholds for the price of continuing.

    Calling a pot-sized bet requires 1/3 equity to break even. Preserve the
    original call threshold at that reference price; its offset from 1/3
    remains the strategy's risk margin at other prices. Cap the payment
    at our stack for short all-in calls. Pot is the server's current pot,
    including the opponent's bet, but not our pending call.

    This is a one-pot approximation: future betting, equity realization
    and side-pot eligibility still require a richer model.
    """
    if "check" in state.valid_actions or state.to_call <= 0:
        return params
    cost = min(state.to_call, state.your_stack)
    if cost <= 0 or state.pot < 0:
        return params
    price = cost / (state.pot + cost)
    price_adjustment = price - 1.0 / 3.0
    threshold = max(0.0, min(1.0, params.call_threshold + price_adjustment))
    return replace(
        params,
        call_threshold=threshold,
        value_bet_threshold=min(
            1.0,
            max(threshold, params.value_bet_threshold + max(0.0, price_adjustment)),
        ),
    )


class HoldemAgent:
    """One match's policy and shove model, using a caller-owned RNG.

    State is read directly, without normalizing cards, history mappings or
    seats. Lifecycle callers use ``shove_model.record_start`` and
    ``shove_model.observe_result`` with an explicit round key and hero seat.
    ``safe_exploit`` (default off) lets :mod:`.exploit` reinterpret three
    preflop raise widths from opponent memory.
    ``range_equity`` (default off) measures heads-up postflop strength
    against the villain's public-action range from :mod:`.ranges`.
    ``adaptive_range_equity`` additionally tempers
    first-bet narrowing with match-local reveal-conditioned evidence.
    ``skip_first_bet_narrowing`` omits BET-class street updates for an ablation.
    ``specialist_selector`` selects a fixed postflop configuration from
    completed match-local public counts. All consumers are disabled by default.
    """

    def __init__(
        self,
        rng: random.Random,
        params: PolicyParams = DEFAULT_PARAMS,
        samples: int = 128,
        preflop_config: preflop.PreflopConfig = preflop.DEFAULT_PREFLOP,
        trace_preflop: bool = False,
        opponent_memory: OpponentMemory | None = None,
        safe_exploit: bool = False,
        range_equity: bool = False,
        adaptive_range_equity: bool = False,
        skip_first_bet_narrowing: bool = False,
        specialist_selector: bool = False,
        opponent_model: bool = False,
        engine_v5: bool = False,
    ) -> None:
        if not 1 <= samples <= 512:
            raise ValueError("samples must be between 1 and 512")
        if type(safe_exploit) is not bool:
            raise ValueError("safe_exploit must be a bool")
        if type(range_equity) is not bool:
            raise ValueError("range_equity must be a bool")
        if type(adaptive_range_equity) is not bool:
            raise ValueError("adaptive_range_equity must be a bool")
        if type(skip_first_bet_narrowing) is not bool:
            raise ValueError("skip_first_bet_narrowing must be a bool")
        if type(specialist_selector) is not bool:
            raise ValueError("specialist_selector must be a bool")
        if type(opponent_model) is not bool:
            raise ValueError("opponent_model must be a bool")
        if type(engine_v5) is not bool:
            raise ValueError("engine_v5 must be a bool")
        if opponent_model and any(
            (
                safe_exploit,
                range_equity,
                adaptive_range_equity,
                skip_first_bet_narrowing,
                specialist_selector,
                engine_v5,
            )
        ):
            raise ValueError(
                "opponent_model cannot be combined with other adaptation flags"
            )
        if engine_v5 and any(
            (
                safe_exploit,
                range_equity,
                adaptive_range_equity,
                skip_first_bet_narrowing,
                specialist_selector,
                opponent_model,
            )
        ):
            raise ValueError("engine_v5 cannot be combined with other adaptation flags")
        if adaptive_range_equity and not range_equity:
            raise ValueError("adaptive_range_equity requires range_equity")
        if skip_first_bet_narrowing and (not range_equity or adaptive_range_equity):
            raise ValueError(
                "skip_first_bet_narrowing requires non-adaptive range_equity"
            )
        if specialist_selector:
            if params != DEFAULT_PARAMS or any(
                (
                    safe_exploit,
                    range_equity,
                    adaptive_range_equity,
                    skip_first_bet_narrowing,
                )
            ):
                raise ValueError(
                    "specialist_selector requires the canonical base configuration"
                )
            if opponent_memory is not None and (
                not isinstance(opponent_memory, OpponentMemory)
                or opponent_memory.match_key is not None
                or opponent_memory.prior is not None
                or opponent_memory.current
                or opponent_memory.processed
                or opponent_memory.rejected
                or opponent_memory.starts
                or opponent_memory.ended
                or opponent_memory.identity_conflict
                or opponent_memory.postflop is not None
            ):
                raise ValueError("specialist_selector requires fresh opponent memory")
        self.params = params.clipped()
        self.rng = rng
        self.samples = samples
        self.preflop_config = preflop_config
        self.trace_preflop = trace_preflop
        self._warned_preflop = False
        self.shove_model = ShoveModel(preflop_config)
        self.opponent_memory = (
            opponent_memory
            if opponent_memory is not None
            else OpponentMemory(collect_postflop=adaptive_range_equity)
        )
        self.safe_exploit = safe_exploit
        self.exploit_controller = SafeExploitController(preflop_config)
        self.range_equity = range_equity
        self.skip_first_bet_narrowing = skip_first_bet_narrowing
        range_config = DEFAULT_RANGE
        if skip_first_bet_narrowing:
            range_config = replace(DEFAULT_RANGE, skip_first_bet_narrowing=True)
        self.range_estimator = RangeEstimator(preflop_config, range_config)
        self.adaptive_range_equity = adaptive_range_equity
        self.range_diagnostics = RangeDiagnostics() if adaptive_range_equity else None
        self.specialist_selector = SpecialistSelector() if specialist_selector else None
        self.opponent_model = opponent_model
        self.opponent_model_state = (
            OpponentModel(base_preflop=preflop_config) if opponent_model else None
        )
        self.engine_v5 = engine_v5
        self.engine_v5_state = (
            EngineV5(samples=max(samples, 256)) if engine_v5 else None
        )

    def shove_estimate(self, context: preflop.PreflopContext) -> dict | None:
        """Adaptive shove-range estimate for a shove decision, else None."""
        if context.facing is not preflop.Facing.SHOVE:
            return None
        kind = RESHOVE if context.hero_acted else OPEN
        return self.shove_model.estimate(
            kind, preflop.stack_bucket(context.effective_stack_bb)
        )

    def exploit_adjustment(
        self, context: preflop.PreflopContext
    ) -> ExploitAdjustment | None:
        """SafeExploit attribution when enabled, else None (memory unread)."""
        if not self.safe_exploit:
            return None
        return self.exploit_controller.adjust(context, self.opponent_memory)

    def preflop_decision(self, state: DecisionState) -> Decision | None:
        """Decide a heads-up preflop state, or ``None`` to use Season 6.

        Declines multiway tables, states whose history cannot be reconciled
        with the pot, and unreadable cards (Season 6's safe fallback owns
        those). Unsupported choices degrade to the passive legal action;
        folding is never chosen when checking is free.
        """
        if state.phase != "preflop":
            return None
        context, reason = preflop.diagnose_context(state)
        if context is None:
            if len(state.opponent_stacks) == 1 and not self._warned_preflop:
                self._warned_preflop = True
                print(
                    "Preflop context unavailable; using the Season 6 policy.",
                    file=sys.stderr,
                )
            self._trace(state, None, reason)
            return None
        try:
            label = hand_class([str(c) for c in state.hole_cards])
        except ValueError:
            self._trace(state, context, "unreadable_hole_cards")
            return None
        if self.engine_v5_state is not None:
            shove = self.shove_estimate(context)
            shove_w = (
                shove["adaptive_width"]
                if shove and shove.get("shoves", 0) >= 2
                else None
            )
            action = self.engine_v5_state.decide_preflop(
                state, self.rng, shove_width_override=shove_w
            )
            if action is not None:
                self._trace(state, context, "ok", label, None, action, shove, None)
                return action
        shove = self.shove_estimate(context)
        exploit = self.exploit_adjustment(context)
        # ShoveModel alone owns shove widths; SafeExploit never adjusts them.
        width = (
            shove["adaptive_width"]
            if shove
            else exploit.villain_width
            if exploit
            else None
        )
        active_preflop = (
            self.opponent_model_state.strategy(self.opponent_memory).preflop_config
            if self.opponent_model_state is not None
            else self.preflop_config
        )
        if self.opponent_model_state is not None:
            width = adjust_deep_shove_width(context, width, shove)
        probs = preflop.action_distribution(context, label, active_preflop, width)
        choices = [a for a, p in probs.items() if p > 0]
        choice = self.rng.choices(choices, weights=[probs[a] for a in choices])[0]
        action = self.legal_preflop_decision(state, context, choice)
        self._trace(
            state,
            context,
            "ok" if action else "no_legal_action",
            label,
            probs,
            action,
            shove,
            exploit,
        )
        return action

    def legal_preflop_decision(
        self, state: DecisionState, context: preflop.PreflopContext, choice: str
    ) -> Decision | None:
        valid = set(state.valid_actions)
        if choice == preflop.RAISE:
            if "raise" in valid and state.max_raise > 0:
                return Decision(
                    "raise",
                    preflop.raise_to(
                        context, state.min_raise, state.max_raise, self.preflop_config
                    ),
                )
            if "all_in" in valid:
                return Decision("all_in")
        if choice == preflop.FOLD and "fold" in valid and "check" not in valid:
            return Decision("fold")
        if "check" in valid:
            return Decision("check")
        if "call" in valid:
            return Decision("call")
        return Decision("fold") if "fold" in valid else None

    def _trace(
        self,
        state: DecisionState,
        context: preflop.PreflopContext | None,
        reason: str,
        label: str | None = None,
        probs: dict[str, float] | None = None,
        action: Decision | None = None,
        shove: dict | None = None,
        exploit: ExploitAdjustment | None = None,
    ) -> None:
        """One JSON line per preflop decision when tracing is enabled.

        Only public state and our own hand class; no hole cards, credentials
        or connection details. Tracing never touches the RNG or the choice.
        The ``safe_exploit`` object appears only when SafeExploit is enabled.
        """
        if not self.trace_preflop:
            return
        record = {
            "event": "preflop",
            "hand": state.hand_number,
            "round_id": state.round_id,
            "seat": state.your_seat,
            "context_ok": context is not None,
            "reason": reason,
            "valid": list(state.valid_actions),
            "to_call": state.to_call,
            "pot": state.pot,
            "your_stack": state.your_stack,
            "opponent_stacks": list(state.opponent_stacks),
            "min_raise": state.min_raise,
            "max_raise": state.max_raise,
            "history": [
                [e.get("seat"), e.get("action"), e.get("amount")]
                if isinstance(e, dict)
                else repr(e)
                for e in state.action_history
            ],
        }
        if context is not None:
            record.update(
                position=context.position.value,
                facing=context.facing.value,
                big_blind=context.big_blind,
                effective_bb=round(context.effective_stack_bb, 2),
                hero_bet=context.hero_bet,
                villain_bet=context.villain_bet,
                amount_owed=context.amount_owed,
                call_cost=context.call_cost,
                sequence=list(context.action_sequence),
            )
        if shove is not None:
            record["shove_model"] = {
                k: round(v, 4) if isinstance(v, float) else v for k, v in shove.items()
            }
        if exploit is not None:
            record["safe_exploit"] = exploit.to_dict()
        if label is not None:
            record["hand_class"] = label
        if probs is not None:
            record["probs"] = {a: round(p, 4) for a, p in probs.items()}
        if action is not None:
            record["action"] = action.action
            if action.action == "raise":
                record["raise_to"] = action.amount
        print(json.dumps(record, separators=(",", ":")), file=sys.stderr)

    def decide(
        self, state: DecisionState, *, equity_estimator=estimate_equity
    ) -> Decision:
        params, use_range = self.params, self.range_equity
        selected = None
        if self.opponent_model_state is not None:
            adapted = self.opponent_model_state.strategy(self.opponent_memory)
            params = adjust_postflop_params(state, adapted.params)
            use_range = True
            if (
                self.range_estimator.preflop_config != adapted.preflop_config
                or self.range_estimator.config != adapted.range_config
            ):
                self.range_estimator = RangeEstimator(
                    adapted.preflop_config, adapted.range_config
                )
        if self.specialist_selector is not None:
            memory = self.opponent_memory
            eligible = (
                memory is not None
                and memory.ended is False
                and memory.identity_conflict is False
                and memory.prior is None
            )
            selected = self.specialist_selector.policy(
                getattr(state, "round_id", None),
                getattr(state, "hand_number", None),
                getattr(state, "your_seat", None),
                scope=memory.match_key if memory is not None else None,
                eligible=eligible,
            )
            params, use_range = selected.params, selected.range_equity
        valid = set(state.valid_actions)
        if not valid:
            raise ValueError("ChipZen requested a decision without legal actions")
        passive = "check" if "check" in valid else "call" if "call" in valid else None
        mapped = {}
        if passive:
            mapped[ActionType.CALL] = (
                Decision("check") if passive == "check" else Decision("call")
            )
        if "fold" in valid:
            mapped[ActionType.FOLD] = Decision("fold")
        if "raise" in valid and state.max_raise > 0:
            mapped[ActionType.RAISE] = Decision(
                "raise", raise_amount(state, params.aggression)
            )
        elif "all_in" in valid:
            # Older SDK vocabulary: only emit this if the server offers it.
            mapped[ActionType.RAISE] = Decision("all_in")
        if not mapped:
            raise ValueError(f"no supported Hold'em actions: {sorted(valid)}")
        if len(mapped) == 1:
            return next(iter(mapped.values()))
        action = self.preflop_decision(state)
        if action is not None:
            return action

        if self.engine_v5_state is not None and len(state.opponent_stacks) == 1:
            try:
                return self.engine_v5_state.decide_postflop(state, self.rng)
            except (ValueError, IndexError, KeyError) as exc:
                print(f"Hold'em v5 state unavailable: {exc}", file=sys.stderr)
                for fallback in (ActionType.CALL, ActionType.FOLD):
                    if fallback in mapped and (
                        fallback == ActionType.FOLD or passive == "check"
                    ):
                        return mapped[fallback]
                return next(iter(mapped.values()))

        villain = None
        if use_range:
            overrides, adaptation_reason = (), "insufficient_evidence"
            if self.adaptive_range_equity:
                try:
                    evidence = self.opponent_memory.postflop
                    if evidence is None:
                        adaptation_reason = "postflop_memory_unavailable"
                    else:
                        overrides = checked_overrides(evidence.overrides())
                        if not overrides and any(
                            item.evidence_weight > 0 for item in evidence.adjustments()
                        ):
                            adaptation_reason = "fixed_floor"
                except Exception:  # noqa: BLE001 - optional evidence is fail-closed
                    overrides, adaptation_reason = (), "postflop_memory_unavailable"
            villain, reason = self.range_estimator.villain_range(state, overrides)
            if self.range_diagnostics is not None:
                if reason == "ok" and overrides and not villain.tempered:
                    adaptation_reason = "unsupported_board_or_no_first_bet"
                self.range_diagnostics.record(
                    villain, adaptation_reason if reason == "ok" else reason
                )
        try:
            if villain is not None:
                strength = equity_vs_range(
                    [str(c) for c in state.hole_cards],
                    [str(c) for c in state.board],
                    villain,
                    self.rng,
                    self.samples,
                )
            else:
                strength = equity_estimator(
                    [str(c) for c in state.hole_cards],
                    [str(c) for c in state.board],
                    live_opponents(state),
                    self.rng,
                    self.samples,
                )
        except ValueError as exc:
            # Missing/invalid cards should lose one decision, not the session.
            print(f"Hold'em state unavailable: {exc}", file=sys.stderr)
            for action in (ActionType.CALL, ActionType.FOLD):
                if action in mapped and (
                    action == ActionType.FOLD or passive == "check"
                ):
                    return mapped[action]
            return next(iter(mapped.values()))

        if (
            self.opponent_model_state is not None
            and "raise" in valid
            and state.max_raise > 0
        ):
            mapped[ActionType.RAISE] = Decision(
                "raise", postflop_raise_amount(state, strength, params)
            )
        if self.specialist_selector is not None:
            self.specialist_selector.record_equity(
                selected, "range" if villain is not None else "uniform"
            )
        probs = action_probs_from_strength(
            strength,
            list(mapped),
            0 if passive == "check" else state.to_call,
            betting_params(state, params),
        )
        return mapped[sample_action(self.rng, probs)]
