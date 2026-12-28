"""Top-level Sleight-of-Hand v5 engine orchestrating preflop, postflop EV and opponent modeling."""

from __future__ import annotations

import random

from sleight_of_hand.holdem.decision import Decision

from .opponent_model_v2 import OpponentModelV2
from .postflop_ev import decide_postflop_v5
from .preflop_v2 import decide_preflop_v5


class EngineV5:
    """Self-contained v5 decision engine with fail-closed opponent modeling."""

    def __init__(self, samples: int = 256) -> None:
        self.samples = max(64, min(512, samples))
        self.opponent_model = OpponentModelV2()

    def notify(self, event: str, message: object, hero: int | None) -> None:
        self.opponent_model.notify(event, message, hero)

    def decide_preflop(
        self,
        state,
        rng: random.Random,
        shove_width_override: float | None = None,
    ) -> Decision | None:
        opp = self.opponent_model.profile()
        return decide_preflop_v5(
            state,
            rng,
            opp_btn_open=opp.btn_open,
            opp_btn_limp=opp.btn_limp,
            opp_bb_iso=opp.bb_iso,
            opp_bb_3bet=opp.bb_3bet,
            opp_bb_fold_open=opp.bb_fold_open,
            opp_btn_fold_3bet=opp.btn_fold_3bet,
            opp_pf_raise=opp.pf_raise,
            shove_width_override=shove_width_override,
        )

    def decide_postflop(self, state, rng: random.Random) -> Decision:
        opp = self.opponent_model.profile()
        return decide_postflop_v5(state, rng, opp, samples=self.samples)
