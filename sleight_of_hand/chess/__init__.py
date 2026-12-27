"""Play-the-man standard chess layer built on a UCI search core."""

from sleight_of_hand.chess.book import book_move
from sleight_of_hand.chess.opponent_model import (
    ChessOpponentModel,
    OpponentProfile,
    PlayTheManParams,
)
from sleight_of_hand.chess.selector import (
    MoveSelection,
    allocate_movetime_ms,
    select_move,
)
from sleight_of_hand.chess.uci import MultiPVLine, UciEngine

__all__ = [
    "ChessOpponentModel",
    "MoveSelection",
    "MultiPVLine",
    "OpponentProfile",
    "PlayTheManParams",
    "UciEngine",
    "allocate_movetime_ms",
    "book_move",
    "select_move",
]
