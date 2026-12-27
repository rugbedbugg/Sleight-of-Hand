"""Unit tests for the play-the-man standard chess layer."""

from __future__ import annotations

import pytest

chess = pytest.importorskip("chess")

from sleight_of_hand.chess.book import book_move
from sleight_of_hand.chess.opponent_model import (
    ChessOpponentModel,
    OpponentProfile,
    PlayTheManParams,
)
from sleight_of_hand.chess.selector import (
    allocate_movetime_ms,
    select_move,
)
from sleight_of_hand.chess.uci import (
    MATE_SCORE_CP,
    MultiPVLine,
    parse_info_line,
)


def test_parse_info_line_cp_mate_and_bounds():
    cp_line = parse_info_line(
        "info depth 16 seldepth 22 multipv 2 score cp 45 nodes 12345 pv e2e4 e7e5 g1f3"
    )
    assert cp_line is not None
    assert cp_line.move == "e2e4"
    assert cp_line.score_cp == 45
    assert cp_line.mate is None
    assert cp_line.depth == 16
    assert cp_line.multipv == 2
    assert cp_line.pv == ("e2e4", "e7e5", "g1f3")

    mate_line = parse_info_line(
        "info depth 12 multipv 1 score mate 3 pv d1h5 g7g6 h5e5"
    )
    assert mate_line is not None
    assert mate_line.mate == 3
    assert mate_line.effective_cp == MATE_SCORE_CP - 30

    assert (
        parse_info_line("info depth 10 multipv 1 score cp 20 lowerbound pv e2e4")
        is None
    )
    assert parse_info_line("info depth 10 seldepth 12 nodes 500") is None


def test_opponent_model_adapts_to_oracle_vs_weak_and_low_bank():
    model = ChessOpponentModel()
    start_fen = chess.STARTING_FEN

    # Strong accurate opponent: matches our PV replies with healthy bank.
    model.sync_game(start_fen, "white", 0, 60000)
    for ply in range(2, 16, 2):
        model.record_our_prediction(20, "e7e5")
        model.sync_game(start_fen, "white", ply, 58000)
        model.observe_eval_after_opponent_move(20, "e7e5")
    strong_profile = model.profile(start_fen, ["e2e4", "e7e5"], hero_is_white=True)
    strong_params = model.params(strong_profile, best_cp=20)
    assert strong_profile.acpl_mean < 20.0
    assert strong_params.max_cp_sacrifice <= 10
    assert strong_params.probe_traps is False

    # Weak, low-bank opponent: blunders centipawns and burns bank below 10s.
    model.sync_game(start_fen, "black", 1, 60000)  # new game resets model
    for ply in range(3, 15, 2):
        model.record_our_prediction(0, "d2d4")
        model.sync_game(start_fen, "black", ply, 6000)
        model.observe_eval_after_opponent_move(95, "a2a3")
    weak_profile = model.profile(start_fen, ["e2e4", "e7e5"], hero_is_white=False)
    weak_params = model.params(weak_profile, best_cp=15)
    assert weak_profile.acpl_mean > 55.0
    assert weak_params.max_cp_sacrifice >= 25
    assert weak_params.complexity_weight > strong_params.complexity_weight
    assert weak_params.probe_traps is True

    # Decisive eval never sacrifices accuracy.
    decisive = model.params(weak_profile, best_cp=420)
    assert decisive.max_cp_sacrifice == 0
    assert decisive.trade_aversion < 0


def test_allocate_movetime_respects_free_window_and_bank():
    # Opening stays strictly inside free window (1000 - 180 - 100 = 720).
    assert (
        allocate_movetime_ms(
            window_ms=1000,
            my_bank_ms=60000,
            opp_bank_ms=60000,
            ply=4,
            legal_count=20,
        )
        == 720
    )
    # Low bank stays strictly inside free window.
    assert (
        allocate_movetime_ms(
            window_ms=1000,
            my_bank_ms=4000,
            opp_bank_ms=50000,
            ply=30,
            legal_count=30,
        )
        == 720
    )
    # Middlegame with healthy bank draws a controlled burst above free window.
    mid = allocate_movetime_ms(
        window_ms=1000,
        my_bank_ms=50000,
        opp_bank_ms=30000,
        ply=28,
        legal_count=35,
    )
    assert 1200 < mid <= 3020
    # Single legal move returns immediately.
    assert (
        allocate_movetime_ms(
            window_ms=1000,
            my_bank_ms=60000,
            opp_bank_ms=60000,
            ply=28,
            legal_count=1,
        )
        == 25
    )


def test_select_move_avoids_queen_trade_when_pressing_and_never_drops_mate():
    # Queen trade available on d1xd8 vs keeping queens with d1f3.
    fen = "rnbqkbnr/ppp2ppp/4p3/8/4P3/8/PPP2PPP/RNBQKBNR w KQkq - 0 4"
    board = chess.Board(fen)
    legal = [m.uci() for m in board.legal_moves]
    assert "d1d8" in legal and "d1f3" in legal

    lines = [
        MultiPVLine(move="d1d8", score_cp=30, mate=None, depth=14, pv=("d1d8", "e8d8")),
        MultiPVLine(move="d1f3", score_cp=15, mate=None, depth=14, pv=("d1f3", "g8f6")),
    ]
    press_params = PlayTheManParams(
        max_cp_sacrifice=30,
        complexity_weight=1.2,
        trade_aversion=1.5,
        contempt_cp=30,
        probe_traps=True,
    )
    choice = select_move(fen, legal, lines, press_params)
    assert choice.move == "d1f3"
    assert choice.used_play_the_man is True

    # Ahead cleanly: liquidate queens.
    liquidate_params = PlayTheManParams(
        max_cp_sacrifice=30,
        complexity_weight=-0.6,
        trade_aversion=-1.2,
        contempt_cp=0,
        probe_traps=False,
    )
    choice_liq = select_move(fen, legal, lines, liquidate_params)
    assert choice_liq.move == "d1d8"

    # Forced mate always overrides play-the-man preferences.
    mate_lines = [
        MultiPVLine(move="d1d8", score_cp=30000, mate=2, depth=14, pv=("d1d8", "e8d8")),
        MultiPVLine(
            move="d1f3", score_cp=100, mate=None, depth=14, pv=("d1f3", "g8f6")
        ),
    ]
    mate_choice = select_move(fen, legal, mate_lines, press_params)
    assert mate_choice.move == "d1d8"
    assert mate_choice.used_play_the_man is False


def test_select_move_uses_trap_bonus_within_safety_floor():
    fen = chess.STARTING_FEN
    board = chess.Board(fen)
    legal = [m.uci() for m in board.legal_moves]
    lines = [
        MultiPVLine(move="e2e4", score_cp=25, mate=None, depth=14, pv=("e2e4", "e7e5")),
        MultiPVLine(move="d2d4", score_cp=18, mate=None, depth=14, pv=("d2d4", "d7d5")),
        MultiPVLine(
            move="a2a4", score_cp=-60, mate=None, depth=14, pv=("a2a4", "e7e5")
        ),
    ]
    params = PlayTheManParams(
        max_cp_sacrifice=20,
        complexity_weight=0.5,
        trade_aversion=0.5,
        contempt_cp=15,
        probe_traps=True,
    )
    profile = OpponentProfile(60.0, 5, 0.35, 0.30, 12000, 1500.0, 8)
    # Huge trap bonus on a2a4 is ignored because -60 cp violates the 20 cp safety floor.
    choice = select_move(
        fen,
        legal,
        lines,
        params,
        profile=profile,
        trap_bonuses={"d2d4": 16.0, "a2a4": 500.0},
    )
    assert choice.move == "d2d4"
    assert choice.used_play_the_man is True


def test_armageddon_detection_and_opening_book():
    import random

    model = ChessOpponentModel()
    # White in Armageddon: 60s vs 48s bank on ply 0 -> must_win
    model.sync_game(chess.STARTING_FEN, "white", 0, opp_bank_ms=48000, my_bank_ms=60000)
    prof_w = model.profile(chess.STARTING_FEN, [], hero_is_white=True)
    assert prof_w.armageddon_role == "must_win"
    p_w = model.params(prof_w, best_cp=10)
    assert p_w.contempt_cp >= 60 and p_w.trade_aversion >= 1.5

    # Black in Armageddon: 48s vs 60s bank on ply 1 -> draw_wins
    model.sync_game(chess.STARTING_FEN, "black", 1, opp_bank_ms=60000, my_bank_ms=48000)
    prof_b = model.profile(chess.STARTING_FEN, ["e2e4"], hero_is_white=False)
    assert prof_b.armageddon_role == "draw_wins"
    p_b = model.params(prof_b, best_cp=-10)
    assert p_b.contempt_cp < 0 and p_b.trade_aversion < 0

    # Sharp book avoids symmetrical 1...e5 vs 1.e4; Armageddon Black chooses solid 1...e5
    board = chess.Board()
    board.push_uci("e2e4")
    legal = [m.uci() for m in board.legal_moves]
    sharp = book_move(["e2e4"], legal, armageddon_draw_wins=False, rng=random.Random(1))
    solid = book_move(["e2e4"], legal, armageddon_draw_wins=True, rng=random.Random(1))
    assert sharp in {"c7c5", "e7e6"}
    assert solid == "e7e5"

    # Anti-Berlin: White avoids 4.O-O Nxe4 with 4.d3
    berlin_prefix = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"]
    b2 = chess.Board()
    for mv in berlin_prefix:
        b2.push_uci(mv)
    assert book_move(berlin_prefix, [m.uci() for m in b2.legal_moves]) == "d2d3"
