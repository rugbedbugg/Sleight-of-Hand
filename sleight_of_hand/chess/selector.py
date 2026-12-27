"""Play-the-man MultiPV move selector and bank-aware clock manager."""

from __future__ import annotations

from dataclasses import dataclass

import chess

from sleight_of_hand.chess.opponent_model import OpponentProfile, PlayTheManParams
from sleight_of_hand.chess.uci import MultiPVLine

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


@dataclass(frozen=True)
class MoveSelection:
    """Selected move with full diagnostics for logging and testing."""

    move: str
    base_cp: int
    practical_score: float
    expected_opp_reply: str | None
    used_play_the_man: bool
    candidates_considered: int


def allocate_movetime_ms(
    *,
    window_ms: int,
    my_bank_ms: int,
    opp_bank_ms: int,
    ply: int,
    legal_count: int,
    own_moves_left: int | None = None,
    send_margin_ms: int = 180,
    timeout_ms: int | None = None,
) -> int:
    """Allocate search time to exploit the free per-move window and save the bank.

    Routine opening and endgame moves stay inside the free window (0 bank cost).
    Middlegame turning points draw a bounded slice of the bank, scaling up
    slightly when we have a bank surplus over the opponent.
    """
    if legal_count <= 1:
        return 25

    overhead_ms = 100
    hard_cap_ms = window_ms + my_bank_ms
    if timeout_ms is not None:
        hard_cap_ms = min(hard_cap_ms, timeout_ms)
    total_safe = max(40, hard_cap_ms - send_margin_ms - overhead_ms)
    free_budget = max(40, min(window_ms - send_margin_ms - overhead_ms, total_safe))

    # Opening moves (first 6 full moves) or low bank: stay strictly inside free window.
    if ply < 12 or my_bank_ms < 8000:
        return free_budget

    moves_to_go = 28 if ply < 40 else 22 if ply < 80 else 16
    if own_moves_left is not None:
        moves_to_go = max(1, min(moves_to_go, own_moves_left))

    # Spend bank primarily in the rich middlegame (plies 16-70).
    if 16 <= ply <= 70:
        bank_share = int(my_bank_ms / max(18, moves_to_go))
        if my_bank_ms > opp_bank_ms + 8000:
            bank_share = int(bank_share * 1.25)
        target = free_budget + min(bank_share, 2200)
    else:
        # Late endgame / transition: modest bank use only when healthy.
        bank_share = int(my_bank_ms / max(30, moves_to_go * 2))
        target = free_budget + min(bank_share, 700)

    return max(40, min(target, total_safe))


def _move_features(board: chess.Board, uci: str) -> dict[str, float]:
    """Compute interpretable tactical/practical features of one candidate move."""
    move = chess.Move.from_uci(uci)
    moving = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square)
    is_capture = board.is_capture(move)
    is_queen_trade = (
        is_capture
        and moving is not None
        and captured is not None
        and moving.piece_type == chess.QUEEN
        and captured.piece_type == chess.QUEEN
    )
    is_piece_trade = (
        is_capture and captured is not None and captured.piece_type != chess.PAWN
    )
    gives_check = board.gives_check(move)

    board.push(move)
    is_repetition = board.is_repetition(2) or board.can_claim_fifty_moves()
    opp_king = board.king(board.turn)
    king_pressure = 0.0
    if opp_king is not None:
        kf, kr = chess.square_file(opp_king), chess.square_rank(opp_king)
        tf, tr = chess.square_file(move.to_square), chess.square_rank(move.to_square)
        dist = max(abs(kf - tf), abs(kr - tr))
        if dist <= 2:
            king_pressure = 1.0 if dist <= 1 else 0.5
    opp_legal = board.legal_moves.count()
    board.pop()

    # Queen trades simplify the position rather than adding attacking complexity.
    if is_queen_trade:
        king_pressure = 0.0
        forcing = 0.0
    else:
        forcing = 1.0 if gives_check else (0.5 if opp_legal <= 12 else 0.0)
    return {
        "queen_trade": 1.0 if is_queen_trade else 0.0,
        "piece_trade": 1.0 if is_piece_trade else 0.0,
        "check": 0.0 if is_queen_trade else (1.0 if gives_check else 0.0),
        "king_pressure": king_pressure,
        "forcing": forcing,
        "repetition": 1.0 if is_repetition else 0.0,
    }


def select_move(
    fen: str,
    legal_moves: list[str],
    lines: list[MultiPVLine],
    params: PlayTheManParams,
    profile: OpponentProfile | None = None,
    trap_bonuses: dict[str, float] | None = None,
) -> MoveSelection:
    """Choose the highest practical-EV legal move within the tactical safety floor."""
    legal_set = set(legal_moves)
    valid_lines = [line for line in lines if line.move in legal_set]
    if not valid_lines:
        return MoveSelection(
            move=legal_moves[0],
            base_cp=0,
            practical_score=0.0,
            expected_opp_reply=None,
            used_play_the_man=False,
            candidates_considered=0,
        )

    best = max(valid_lines, key=lambda x: x.effective_cp)
    # Forced mate found or facing forced mate: always play the exact best line.
    if best.mate is not None or params.max_cp_sacrifice <= 0 or len(valid_lines) == 1:
        return MoveSelection(
            move=best.move,
            base_cp=best.effective_cp,
            practical_score=float(best.effective_cp),
            expected_opp_reply=best.pv[1] if len(best.pv) >= 2 else None,
            used_play_the_man=False,
            candidates_considered=1,
        )

    floor_cp = best.effective_cp - params.max_cp_sacrifice
    survivors = [
        line
        for line in valid_lines
        if line.mate is None and line.effective_cp >= floor_cp
    ]
    if not survivors:
        survivors = [best]

    board = chess.Board(fen)
    traps = trap_bonuses or {}
    best_choice = best
    best_score = -1e9

    for line in survivors:
        feats = _move_features(board, line.move)
        practical = float(line.effective_cp)

        # Trade aversion: avoid simplifying trades when playing for a win against weaker/passive opponents.
        practical -= params.trade_aversion * (
            18.0 * feats["queen_trade"] + 8.0 * feats["piece_trade"]
        )

        # Complexity & pressure: reward king-zone pressure and forcing lines when complexity_weight > 0.
        practical += params.complexity_weight * (
            10.0 * feats["king_pressure"]
            + 7.0 * feats["forcing"]
            + 5.0 * feats["check"]
        )

        # Dynamic contempt: penalize repetitions when pressing, reward them when draw wins.
        if feats["repetition"] > 0.0 and params.contempt_cp != 0:
            practical -= float(params.contempt_cp)

        # Optional narrow-refutation trap bonus (in cp) from opponent MultiPV spread probe.
        if line.move in traps:
            practical += traps[line.move]

        if practical > best_score:
            best_score = practical
            best_choice = line

    return MoveSelection(
        move=best_choice.move,
        base_cp=best_choice.effective_cp,
        practical_score=round(best_score, 2),
        expected_opp_reply=best_choice.pv[1] if len(best_choice.pv) >= 2 else None,
        used_play_the_man=(best_choice.move != best.move),
        candidates_considered=len(survivors),
    )
