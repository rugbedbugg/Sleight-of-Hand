"""Structured postflop hand, draw, blocker and board texture features."""

from __future__ import annotations

from dataclasses import dataclass

from .fast_eval import rank_cards


@dataclass(frozen=True)
class PostflopFeatures:
    hand_rank: int
    category: int  # 0=high .. 8=straight flush
    tier: int  # 0=air, 1=weak_pair, 2=mid/weak_tp, 3=tpgk/overpair, 4=2p/trips, 5=str/fl/fh+
    is_overpair: bool
    is_top_pair: bool
    has_nut_flush_draw: bool
    has_flush_draw: bool
    has_oesd: bool
    has_gutshot: bool
    draw_outs: int
    blocks_nut_flush: bool
    blocks_top_set: bool
    blocker_score: float
    board_paired: bool
    board_monotone: bool
    board_two_tone: bool
    board_flush_possible: bool
    board_four_flush: bool
    board_straight_possible: bool
    board_four_straight: bool
    board_wetness: float
    spr: float


def extract_features(
    hole: tuple[int, int],
    board: tuple[int, ...],
    pot: int,
    eff_stack: int,
) -> PostflopFeatures:
    """Compute made-hand tier, draws, nut blockers, board texture and SPR."""
    all_cards = (*hole, *board)
    hand_rank = rank_cards(all_cards)
    category = hand_rank >> 20

    hr0, hr1 = hole[0] >> 2, hole[1] >> 2
    hs0, hs1 = hole[0] & 3, hole[1] & 3
    hole_hi = max(hr0, hr1)
    board_ranks = sorted((c >> 2 for c in board), reverse=True)
    board_suits = [c & 3 for c in board]
    top_board = board_ranks[0]
    second_board = board_ranks[1] if len(board_ranks) >= 2 else -1

    # Board texture
    rank_counts: dict[int, int] = {}
    for r in board_ranks:
        rank_counts[r] = rank_counts.get(r, 0) + 1
    max_board_rc = max(rank_counts.values())
    board_pair_count = sum(1 for v in rank_counts.values() if v >= 2)
    board_paired = max_board_rc >= 2

    suit_counts = [0, 0, 0, 0]
    for s in board_suits:
        suit_counts[s] += 1
    max_suit = max(suit_counts)
    flush_suit = suit_counts.index(max_suit)
    board_monotone = len(board) == 3 and max_suit == 3
    board_two_tone = max_suit == 2
    board_flush_possible = max_suit >= 3
    board_four_flush = max_suit >= 4

    unique_br = sorted(set(board_ranks))
    straight_windows = 0
    board_four_straight = False
    if 12 in unique_br:
        ext_br = [-1, *unique_br]
    else:
        ext_br = unique_br
    for start in range(-1, 9):
        in_win = sum(1 for r in ext_br if start <= r <= start + 4)
        if in_win >= 3:
            straight_windows += 1
        if in_win >= 4:
            board_four_straight = True
    board_straight_possible = straight_windows >= 1

    wetness = 0.0
    if board_monotone or board_four_flush:
        wetness += 0.45
    elif board_flush_possible:
        wetness += 0.30
    elif board_two_tone:
        wetness += 0.15
    wetness += min(0.45, straight_windows * 0.14)
    if board_paired:
        wetness = max(0.0, wetness - 0.12)
    board_wetness = min(1.0, wetness)

    # Made-hand tier
    is_pocket_pair = hr0 == hr1
    is_overpair = is_pocket_pair and hr0 > top_board
    is_top_pair = (
        category == 1 and top_board in (hr0, hr1) and rank_counts.get(top_board, 0) == 1
    )

    if category >= 4:
        # Check if hero is merely playing the board (board flush, board straight, board boat)
        if category == 6 and max_board_rc >= 3 and board_pair_count >= 2:
            tier = 1
        elif category == 5 and max_suit >= 5:
            hero_f_hi = max(
                (hr0 if hs0 == flush_suit else -1),
                (hr1 if hs1 == flush_suit else -1),
            )
            tier = 5 if hero_f_hi >= 9 else 2
        elif (
            category == 4
            and len(board) == 5
            and rank_cards(board) >> 20 == 4
            and hand_rank <= rank_cards(board)
        ):
            tier = 1
        else:
            tier = 5
    elif category == 3:
        if max_board_rc >= 3:
            # Playing the board trips without holding the fourth card -> effectively air/high-card
            tier = 0
        else:
            tier = 4
    elif category == 2:
        if board_pair_count >= 2:
            # Playing the board's two pair -> effectively air/high-card
            tier = 0
        elif board_paired and not (hr0 in board_ranks and hr1 in board_ranks):
            # Hero holds one pair on a paired board
            hero_pair = hr0 if is_pocket_pair else (hr0 if hr0 in board_ranks else hr1)
            if hero_pair >= top_board:
                tier = 3
            elif hero_pair >= second_board:
                tier = 2
            else:
                tier = 1
        else:
            tier = 4
    elif category == 1:
        if is_overpair:
            tier = 3
        elif is_top_pair:
            kicker = hr1 if hr0 == top_board else hr0
            tier = 3 if kicker >= 8 else 2  # T+ kicker = TPGK
        elif (
            is_pocket_pair
            and hr0 > second_board
            or second_board in (hr0, hr1)
            and rank_counts.get(second_board, 0) == 1
        ):
            tier = 2
        elif board_paired:
            # Just playing the board pair -> effectively high-card / air
            tier = 0
        else:
            tier = 1
    else:
        tier = 0

    # Draws (flop and turn only)
    has_flush_draw = False
    has_nut_flush_draw = False
    has_oesd = False
    has_gutshot = False
    draw_outs = 0

    if len(board) < 5 and category < 4:
        all_suit_counts = list(suit_counts)
        all_suit_counts[hs0] += 1
        all_suit_counts[hs1] += 1
        for s in range(4):
            if all_suit_counts[s] == 4 and (hs0 == s or hs1 == s):
                has_flush_draw = True
                draw_outs += 9
                if (
                    (hs0 == s and hr0 == 12)
                    or (hs1 == s and hr1 == 12)
                    or (
                        (12 in board_ranks and board_suits[board_ranks.index(12)] == s)
                        and ((hs0 == s and hr0 == 11) or (hs1 == s and hr1 == 11))
                    )
                ):
                    has_nut_flush_draw = True
                break

        # Straight draws using hero cards
        all_ranks = set(board_ranks) | {hr0, hr1}
        if 12 in all_ranks:
            all_ranks.add(-1)
        board_rset = set(board_ranks)
        if 12 in board_rset:
            board_rset.add(-1)
        out_ranks: set[int] = set()
        for start in range(-1, 9):
            window = set(range(start, start + 5))
            missing = window - all_ranks
            if len(missing) == 1:
                m_rank = next(iter(missing))
                # Ensure hero contributes to the straight
                if len(window - board_rset) > 1:
                    out_ranks.add(12 if m_rank == -1 else m_rank)
        if len(out_ranks) >= 2:
            has_oesd = True
            draw_outs += 8 if not has_flush_draw else 6
        elif len(out_ranks) == 1:
            has_gutshot = True
            draw_outs += 4 if not has_flush_draw else 3

    # Nut blockers (most useful on turn/river for polarized bluffs & hero-calls)
    blocks_nut_flush = board_flush_possible and (
        (hs0 == flush_suit and hr0 >= 11) or (hs1 == flush_suit and hr1 >= 11)
    )
    blocks_top_set = top_board in (hr0, hr1)
    blocker_score = 0.0
    if blocks_nut_flush:
        blocker_score += 0.65
    if blocks_top_set:
        blocker_score += 0.25
    if hole_hi == 12:
        blocker_score += 0.15
    blocker_score = min(1.0, blocker_score)

    spr = eff_stack / max(1, pot)
    return PostflopFeatures(
        hand_rank=hand_rank,
        category=category,
        tier=tier,
        is_overpair=is_overpair,
        is_top_pair=is_top_pair,
        has_nut_flush_draw=has_nut_flush_draw,
        has_flush_draw=has_flush_draw,
        has_oesd=has_oesd,
        has_gutshot=has_gutshot,
        draw_outs=draw_outs,
        blocks_nut_flush=blocks_nut_flush,
        blocks_top_set=blocks_top_set,
        blocker_score=blocker_score,
        board_paired=board_paired,
        board_monotone=board_monotone,
        board_two_tone=board_two_tone,
        board_flush_possible=board_flush_possible,
        board_four_flush=board_four_flush,
        board_straight_possible=board_straight_possible,
        board_four_straight=board_four_straight,
        board_wetness=board_wetness,
        spr=spr,
    )
