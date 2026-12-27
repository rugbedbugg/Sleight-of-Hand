"""Online Bayesian chess opponent model for play-the-man move selection.

Tracks public move history and public clock usage within a single game:
- Empirical centipawn loss (ACPL) estimated from our own prior search evals
- Piece-trade eagerness
- Aggression (checks, captures and forward king-zone pressure)
- Opponent clock bank remaining and burn rate
"""

from __future__ import annotations

from dataclasses import dataclass

import chess


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class OpponentProfile:
    """Posterior summary of the current opponent's live tendencies."""

    acpl_mean: float
    acpl_samples: int
    trade_rate: float
    aggression_rate: float
    opp_bank_ms: int
    opp_burn_rate_ms: float
    opponent_moves_seen: int
    armageddon_role: str = "none"


@dataclass(frozen=True)
class PlayTheManParams:
    """Bounded move-selection parameters derived from the opponent profile."""

    max_cp_sacrifice: int
    complexity_weight: float
    trade_aversion: float
    contempt_cp: int
    probe_traps: bool
    multipv: int = 3


class ChessOpponentModel:
    """Game-local Bayesian opponent tracker using public moves and clocks."""

    def __init__(
        self,
        *,
        prior_acpl: float = 35.0,
        prior_acpl_weight: float = 4.0,
        prior_trade: float = 0.35,
        prior_aggression: float = 0.30,
        prior_strength: float = 6.0,
    ) -> None:
        self.prior_acpl = prior_acpl
        self.prior_acpl_weight = prior_acpl_weight
        self.prior_trade = prior_trade
        self.prior_aggression = prior_aggression
        self.prior_strength = prior_strength
        self.reset()

    def reset(self) -> None:
        self._last_game_key: tuple[str, str] | None = None
        self._last_expected_cp: int | None = None
        self._last_expected_reply: str | None = None
        self._last_ply_seen: int = -1
        self._acpl_sum: float = 0.0
        self._acpl_n: int = 0
        self._initial_opp_bank_ms: int | None = None
        self._last_opp_bank_ms: int = 60000
        self._opp_bank_burns: list[int] = []
        self._armageddon_role: str = "none"

    def sync_game(
        self,
        start_fen: str,
        side: str,
        ply: int,
        opp_bank_ms: int,
        my_bank_ms: int | None = None,
    ) -> None:
        """Detect a new game and Armageddon clock asymmetry automatically."""
        key = (start_fen, side)
        if self._last_game_key != key or ply < self._last_ply_seen:
            self.reset()
            self._last_game_key = key
            self._initial_opp_bank_ms = opp_bank_ms
            self._last_opp_bank_ms = opp_bank_ms
            if ply <= 1 and my_bank_ms is not None:
                if side == "white" and my_bank_ms >= opp_bank_ms + 5000:
                    self._armageddon_role = "must_win"
                elif side == "black" and opp_bank_ms >= my_bank_ms + 5000:
                    self._armageddon_role = "draw_wins"
        else:
            burned = max(0, self._last_opp_bank_ms - opp_bank_ms)
            if ply > self._last_ply_seen:
                self._opp_bank_burns.append(burned)
            self._last_opp_bank_ms = opp_bank_ms
        self._last_ply_seen = ply

    def record_our_prediction(
        self, expected_cp: int, expected_opp_reply: str | None
    ) -> None:
        """Store our post-move eval and expected opponent reply for ACPL tracking."""
        self._last_expected_cp = expected_cp
        self._last_expected_reply = expected_opp_reply

    def observe_eval_after_opponent_move(
        self, current_best_cp: int, actual_opp_move: str | None
    ) -> None:
        """Update opponent ACPL from how much our eval jumped after their reply."""
        if self._last_expected_cp is None or actual_opp_move is None:
            return
        if actual_opp_move == self._last_expected_reply:
            loss = 0.0
        else:
            # Positive gain in our eval means the opponent conceded centipawns.
            loss = max(0.0, min(400.0, float(current_best_cp - self._last_expected_cp)))
        self._acpl_sum += loss
        self._acpl_n += 1
        self._last_expected_cp = None
        self._last_expected_reply = None

    def profile(
        self, start_fen: str, moves: list[str], hero_is_white: bool
    ) -> OpponentProfile:
        """Compute posterior opponent tendencies from the public game history."""
        board = chess.Board(start_fen)
        opp_color = chess.BLACK if hero_is_white else chess.WHITE

        trade_hits = 0
        trade_opps = 0
        aggr_hits = 0
        opp_moves = 0

        for uci in moves:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                break
            if move not in board.legal_moves:
                break
            if board.turn == opp_color:
                opp_moves += 1
                has_piece_capture = any(
                    board.is_capture(m)
                    and board.piece_at(m.to_square) is not None
                    and board.piece_at(m.to_square).piece_type != chess.PAWN
                    for m in board.legal_moves
                )
                captured = board.piece_at(move.to_square)
                is_piece_trade = (
                    board.is_capture(move)
                    and captured is not None
                    and captured.piece_type != chess.PAWN
                )
                if has_piece_capture:
                    trade_opps += 1
                    if is_piece_trade:
                        trade_hits += 1

                gives_check = board.gives_check(move)
                to_rank = chess.square_rank(move.to_square)
                in_our_half = to_rank <= 3 if hero_is_white else to_rank >= 4
                if gives_check or board.is_capture(move) or in_our_half:
                    aggr_hits += 1
            board.push(move)

        acpl_mean = (self.prior_acpl * self.prior_acpl_weight + self._acpl_sum) / (
            self.prior_acpl_weight + self._acpl_n
        )

        trade_rate = (self.prior_trade * self.prior_strength + trade_hits) / (
            self.prior_strength + trade_opps
        )

        aggr_rate = (self.prior_aggression * self.prior_strength + aggr_hits) / (
            self.prior_strength + opp_moves
        )

        burn_rate = (
            sum(self._opp_bank_burns) / len(self._opp_bank_burns)
            if self._opp_bank_burns
            else 0.0
        )

        return OpponentProfile(
            acpl_mean=round(acpl_mean, 2),
            acpl_samples=self._acpl_n,
            trade_rate=round(trade_rate, 4),
            aggression_rate=round(aggr_rate, 4),
            opp_bank_ms=self._last_opp_bank_ms,
            opp_burn_rate_ms=round(burn_rate, 1),
            opponent_moves_seen=opp_moves,
            armageddon_role=self._armageddon_role,
        )

    def params(self, profile: OpponentProfile, best_cp: int) -> PlayTheManParams:
        """Map live opponent profile and position eval to move-selection parameters."""
        # Never sacrifice accuracy in clearly decisive or critical tactical positions.
        if abs(best_cp) >= 350:
            return PlayTheManParams(
                max_cp_sacrifice=0,
                complexity_weight=-1.0 if best_cp >= 200 else 1.5,
                trade_aversion=-1.0 if best_cp >= 200 else 1.0,
                contempt_cp=0,
                probe_traps=False,
                multipv=1,
            )

        # Armageddon overrides: White must avoid draws; Black welcomes solid draws.
        if profile.armageddon_role == "must_win":
            return PlayTheManParams(
                max_cp_sacrifice=25,
                complexity_weight=1.6,
                trade_aversion=1.8,
                contempt_cp=65,
                probe_traps=abs(best_cp) <= 180,
                multipv=3,
            )
        if profile.armageddon_role == "draw_wins":
            return PlayTheManParams(
                max_cp_sacrifice=18,
                complexity_weight=-1.0,
                trade_aversion=-1.4,
                contempt_cp=-45,
                probe_traps=False,
                multipv=3,
            )

        # Opponent error pressure: 0.0 for strong oracle (<15 acpl), 1.0 for weak (>75 acpl).
        weakness = _clamp((profile.acpl_mean - 15.0) / 60.0, 0.0, 1.0)
        # Clock pressure: rises as opponent burns below 20s of their 60s bank.
        clock_pressure = _clamp((20000.0 - profile.opp_bank_ms) / 18000.0, 0.0, 1.0)
        exploit_signal = _clamp(0.70 * weakness + 0.45 * clock_pressure, 0.0, 1.0)

        # Sacrifice budget: 5 cp vs near-oracle, up to 35 cp vs weak/flagging opponent.
        max_cp_sacrifice = round(5 + 30 * exploit_signal)

        # Keep complexity high against passive, trade-happy, weak or low-bank opponents.
        passivity = _clamp((0.35 - profile.aggression_rate) / 0.25, -0.5, 1.0)
        trade_bias = _clamp((profile.trade_rate - 0.35) / 0.30, -0.5, 1.0)

        if best_cp >= 160:
            # Ahead cleanly: prefer clean conversion and trades over wild complications.
            complexity_weight = -0.6
            trade_aversion = -1.2
        elif best_cp <= -120:
            # Behind: maximize complications and avoid trades to create swindle chances.
            complexity_weight = 1.6
            trade_aversion = 1.4
        else:
            complexity_weight = _clamp(
                0.4 + 1.0 * exploit_signal + 0.5 * passivity, -0.5, 2.0
            )
            trade_aversion = _clamp(
                0.2 + 0.8 * exploit_signal + 0.6 * trade_bias, -0.8, 1.8
            )

        contempt_cp = round(10 + 35 * exploit_signal)
        probe_traps = exploit_signal >= 0.35 and abs(best_cp) <= 180
        multipv = 1 if max_cp_sacrifice <= 8 else 3

        return PlayTheManParams(
            max_cp_sacrifice=max_cp_sacrifice,
            complexity_weight=round(complexity_weight, 3),
            trade_aversion=round(trade_aversion, 3),
            contempt_cp=contempt_cp,
            probe_traps=probe_traps,
            multipv=multipv,
        )
