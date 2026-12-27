from __future__ import annotations

import asyncio
import os
import sys
import time

from chipzen import ChessBot
from chipzen.chess import ChessState
from chipzen.client import run_bot

from sleight_of_hand.chess.book import book_move
from sleight_of_hand.chess.opponent_model import ChessOpponentModel
from sleight_of_hand.chess.selector import allocate_movetime_ms, select_move
from sleight_of_hand.chess.uci import MultiPVLine, UciEngine


class SleightOfHandChessBot(ChessBot):
    """UCI MultiPV core + live Bayesian opponent model."""

    send_margin_ms = 180

    def __init__(
        self,
        *,
        engine_path: str | None = None,
        threads: int = 1,
        hash_mb: int = 256,
        multipv: int = 3,
        engine: UciEngine | None = None,
    ) -> None:
        super().__init__()
        self.multipv = max(1, int(multipv))
        self.engine = (
            engine
            if engine is not None
            else UciEngine(engine_path, threads=threads, hash_mb=hash_mb)
        )
        self.opponent_model = ChessOpponentModel()

    def start_engine(self) -> None:
        """Start the UCI engine off the clock before connecting to ChipZen."""
        self.engine.start()

    def _probe_narrow_traps(
        self,
        state: ChessState,
        candidates: list[MultiPVLine],
        remaining_ms: int,
    ) -> dict[str, float]:
        """Measure opponent reply spread on close candidates to spot practical traps."""
        if len(candidates) < 2 or remaining_ms < 260:
            return {}
        top = candidates[: min(3, len(candidates))]
        per_probe = min(140, max(60, (remaining_ms - 80) // len(top)))
        bonuses: dict[str, float] = {}
        for cand in top:
            try:
                replies = self.engine.analyze(
                    state.start_fen,
                    [*state.moves, cand.move],
                    per_probe,
                    multipv=2,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"trap probe skipped: {exc}", file=sys.stderr)
                continue
            if len(replies) >= 2:
                gap = max(0, replies[0].effective_cp - replies[1].effective_cp)
                if gap >= 50:
                    bonuses[cand.move] = min(18.0, (gap - 40) * 0.12)
        return bonuses

    def choose_move(self, state: ChessState) -> str:
        """Choose one legal UCI move balancing tactical accuracy and opponent pressure."""
        if not state.legal_moves:
            raise ValueError("No legal moves in ChessState")
        if len(state.legal_moves) == 1:
            return state.legal_moves[0]

        t0 = time.monotonic()
        self.opponent_model.sync_game(
            state.start_fen,
            state.side,
            state.ply,
            state.clock.opp_bank_ms,
            my_bank_ms=state.clock.my_bank_ms,
        )

        # Use sharp asymmetric book (or solid Berlin book as Black in Armageddon).
        profile_pre = self.opponent_model.profile(
            state.start_fen, state.moves, state.is_white
        )
        if state.start_fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"):
            bm = book_move(
                state.moves,
                state.legal_moves,
                armageddon_draw_wins=(profile_pre.armageddon_role == "draw_wins"),
            )
            if bm is not None:
                return bm

        budget_ms = allocate_movetime_ms(
            window_ms=state.clock.window_ms,
            my_bank_ms=state.clock.my_bank_ms,
            opp_bank_ms=state.clock.opp_bank_ms,
            ply=state.ply,
            legal_count=len(state.legal_moves),
            own_moves_left=state.own_moves_left,
            send_margin_ms=self.send_margin_ms,
            timeout_ms=state.timeout_ms,
        )

        # Dynamically drop to MultiPV=1 against near-oracle engines for max search depth.
        pre_params = self.opponent_model.params(profile_pre, best_cp=0)
        active_multipv = min(self.multipv, pre_params.multipv, len(state.legal_moves))

        # Reserve a small slice for trap probing only when budget is healthy.
        primary_ms = (
            int(budget_ms * 0.72)
            if budget_ms >= 900 and active_multipv > 1
            else budget_ms
        )
        lines = self.engine.analyze(
            state.start_fen,
            state.moves,
            max(40, primary_ms),
            multipv=max(1, active_multipv),
        )

        best_cp = lines[0].effective_cp if lines else 0
        opp_moves = state.opponent_moves
        self.opponent_model.observe_eval_after_opponent_move(
            best_cp, opp_moves[-1] if opp_moves else None
        )

        profile = self.opponent_model.profile(
            state.start_fen, state.moves, state.is_white
        )
        params = self.opponent_model.params(profile, best_cp)

        traps: dict[str, float] = {}
        if params.probe_traps and lines and lines[0].mate is None:
            floor_cp = best_cp - params.max_cp_sacrifice
            close = [
                line
                for line in lines
                if line.move in state.legal_moves
                and line.mate is None
                and line.effective_cp >= floor_cp
            ]
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            traps = self._probe_narrow_traps(state, close, budget_ms - elapsed_ms)

        choice = select_move(
            state.fen,
            state.legal_moves,
            lines,
            params,
            profile=profile,
            trap_bonuses=traps,
        )
        self.opponent_model.record_our_prediction(
            choice.base_cp, choice.expected_opp_reply
        )
        return choice.move


def main() -> None:
    """Entry point called by the ChipZen container."""
    url = os.environ.get("CHIPZEN_WS_URL") or (
        sys.argv[1] if len(sys.argv) > 1 else None
    )
    if not url:
        print(
            "error: CHIPZEN_WS_URL not set and no URL passed on the command line",
            file=sys.stderr,
        )
        sys.exit(1)

    bot = SleightOfHandChessBot()
    bot.start_engine()
    try:
        asyncio.run(
            run_bot(
                url,
                bot,
                token=os.environ.get("CHIPZEN_TOKEN"),
                ticket=os.environ.get("CHIPZEN_TICKET"),
            )
        )
    finally:
        bot.engine.close()


if __name__ == "__main__":
    main()
