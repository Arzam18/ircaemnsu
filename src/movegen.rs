//! Strictly legal, zero-allocation move generator using bitboards, Magic Bitboards,
//! pin masks, and check masks.

use crate::bitboard::{
    between_bb, bishop_attacks, king_attacks, knight_attacks, line_bb, pawn_attacks, pop_lsb,
    rook_attacks, NOT_FILE_A, NOT_FILE_H, RANK_2, RANK_3, RANK_6, RANK_7, RANK_8, RANK_1,
};
use crate::board::Board;
use crate::types::{
    Bitboard, Color, Move, MoveList, PieceType, B1, B8, BK_CASTLE, BQ_CASTLE, C1, C8, D1, D8, E1,
    E8, F1, F8, G1, G8, MOVE_CAPTURE, MOVE_DOUBLE_PAWN_PUSH, MOVE_EP_CAPTURE, MOVE_KING_CASTLE,
    MOVE_PROMO_BISHOP, MOVE_PROMO_CAPTURE_BISHOP, MOVE_PROMO_CAPTURE_KNIGHT,
    MOVE_PROMO_CAPTURE_QUEEN, MOVE_PROMO_CAPTURE_ROOK, MOVE_PROMO_KNIGHT, MOVE_PROMO_QUEEN,
    MOVE_PROMO_ROOK, MOVE_QUEEN_CASTLE, MOVE_QUIET, NO_SQUARE, WK_CASTLE, WQ_CASTLE,
};

#[inline(always)]
fn push_quiet_or_capture(list: &mut MoveList, from: u8, mut targets: Bitboard, them_occ: Bitboard) {
    while targets != 0 {
        let to = pop_lsb(&mut targets) as u8;
        let flag = if ((them_occ >> to) & 1) != 0 {
            MOVE_CAPTURE
        } else {
            MOVE_QUIET
        };
        list.push(Move::new(from, to, flag));
    }
}

#[inline(always)]
fn push_captures(list: &mut MoveList, from: u8, mut targets: Bitboard) {
    while targets != 0 {
        let to = pop_lsb(&mut targets) as u8;
        list.push(Move::new(from, to, MOVE_CAPTURE));
    }
}

#[inline(always)]
fn push_promotions<const NOISY_ONLY: bool>(
    list: &mut MoveList,
    from: u8,
    to: u8,
    is_capture: bool,
) {
    if is_capture {
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_QUEEN));
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_ROOK));
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_BISHOP));
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_KNIGHT));
    } else if NOISY_ONLY {
        list.push(Move::new(from, to, MOVE_PROMO_QUEEN));
    } else {
        list.push(Move::new(from, to, MOVE_PROMO_QUEEN));
        list.push(Move::new(from, to, MOVE_PROMO_ROOK));
        list.push(Move::new(from, to, MOVE_PROMO_BISHOP));
        list.push(Move::new(from, to, MOVE_PROMO_KNIGHT));
    }
}

#[inline]
pub fn generate_moves(board: &Board, list: &mut MoveList) {
    generate_moves_inner::<false>(board, list);
}

#[inline]
pub fn generate_noisy_moves(board: &Board, list: &mut MoveList) {
    generate_moves_inner::<true>(board, list);
}

#[inline(always)]
fn push_targets<const NOISY_ONLY: bool>(
    list: &mut MoveList,
    from: usize,
    targets: Bitboard,
    them_occ: Bitboard,
) {
    if NOISY_ONLY {
        push_captures(list, from as u8, targets);
    } else {
        push_quiet_or_capture(list, from as u8, targets, them_occ);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn compute_checkers_and_pins(
    us: Color,
    king_sq: usize,
    us_occ: Bitboard,
    them_occ: Bitboard,
    enemy_pawns: Bitboard,
    enemy_knights: Bitboard,
    enemy_rq: Bitboard,
    enemy_bq: Bitboard,
) -> (Bitboard, Bitboard) {
    let mut checkers = (pawn_attacks(us, king_sq) & enemy_pawns)
        | (knight_attacks(king_sq) & enemy_knights);
    let mut pinned = 0u64;

    let mut candidate_pinners = (rook_attacks(king_sq, them_occ) & enemy_rq)
        | (bishop_attacks(king_sq, them_occ) & enemy_bq);
    while candidate_pinners != 0 {
        let pinner_sq = pop_lsb(&mut candidate_pinners);
        let between = between_bb(king_sq, pinner_sq) & us_occ;
        if between == 0 {
            checkers |= 1u64 << pinner_sq;
        } else if between.count_ones() == 1 {
            pinned |= between;
        }
    }
    (checkers, pinned)
}

#[inline(always)]
fn gen_king_moves<const NOISY_ONLY: bool>(
    board: &Board,
    list: &mut MoveList,
    king_sq: usize,
    us_occ: Bitboard,
    them_occ: Bitboard,
    all_occ: Bitboard,
    them: Color,
) {
    let occ_no_king = all_occ ^ (1u64 << king_sq);
    let king_target_mask = if NOISY_ONLY { them_occ } else { !us_occ };
    let mut king_targets = king_attacks(king_sq) & king_target_mask;
    while king_targets != 0 {
        let to = pop_lsb(&mut king_targets);
        if !board.is_square_attacked_with_occ(to, them, occ_no_king) {
            let flag = if NOISY_ONLY || ((them_occ >> to) & 1) != 0 {
                MOVE_CAPTURE
            } else {
                MOVE_QUIET
            };
            list.push(Move::new(king_sq as u8, to as u8, flag));
        }
    }
}

#[inline(always)]
fn gen_castling_moves(board: &Board, list: &mut MoveList, us: Color, all_occ: Bitboard) {
    if us == Color::White {
        if (board.castling & WK_CASTLE) != 0
            && (all_occ & ((1u64 << F1) | (1u64 << G1))) == 0
            && !board.is_square_attacked(F1 as usize, Color::Black)
            && !board.is_square_attacked(G1 as usize, Color::Black)
        {
            list.push(Move::new(E1, G1, MOVE_KING_CASTLE));
        }
        if (board.castling & WQ_CASTLE) != 0
            && (all_occ & ((1u64 << B1) | (1u64 << C1) | (1u64 << D1))) == 0
            && !board.is_square_attacked(D1 as usize, Color::Black)
            && !board.is_square_attacked(C1 as usize, Color::Black)
        {
            list.push(Move::new(E1, C1, MOVE_QUEEN_CASTLE));
        }
    } else {
        if (board.castling & BK_CASTLE) != 0
            && (all_occ & ((1u64 << F8) | (1u64 << G8))) == 0
            && !board.is_square_attacked(F8 as usize, Color::White)
            && !board.is_square_attacked(G8 as usize, Color::White)
        {
            list.push(Move::new(E8, G8, MOVE_KING_CASTLE));
        }
        if (board.castling & BQ_CASTLE) != 0
            && (all_occ & ((1u64 << B8) | (1u64 << C8) | (1u64 << D8))) == 0
            && !board.is_square_attacked(D8 as usize, Color::White)
            && !board.is_square_attacked(C8 as usize, Color::White)
        {
            list.push(Move::new(E8, C8, MOVE_QUEEN_CASTLE));
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gen_piece_moves<const NOISY_ONLY: bool>(
    board: &Board,
    list: &mut MoveList,
    us: Color,
    king_sq: usize,
    pinned: Bitboard,
    them_occ: Bitboard,
    all_occ: Bitboard,
    piece_target_mask: Bitboard,
    check_mask: Bitboard,
) {
    let mut knights = board.piece_bb(us, PieceType::Knight) & !pinned;
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let targets = knight_attacks(from) & piece_target_mask & check_mask;
        push_targets::<NOISY_ONLY>(list, from, targets, them_occ);
    }

    let queens = board.piece_bb(us, PieceType::Queen);

    let mut bishops = board.piece_bb(us, PieceType::Bishop) | queens;
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut targets = bishop_attacks(from, all_occ) & piece_target_mask & check_mask;
        if ((pinned >> from) & 1) != 0 {
            targets &= line_bb(king_sq, from);
        }
        push_targets::<NOISY_ONLY>(list, from, targets, them_occ);
    }

    let mut rooks = board.piece_bb(us, PieceType::Rook) | queens;
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut targets = rook_attacks(from, all_occ) & piece_target_mask & check_mask;
        if ((pinned >> from) & 1) != 0 {
            targets &= line_bb(king_sq, from);
        }
        push_targets::<NOISY_ONLY>(list, from, targets, them_occ);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gen_pawns<const NOISY_ONLY: bool, const IS_WHITE: bool>(
    list: &mut MoveList,
    our_pawns: Bitboard,
    pinned: Bitboard,
    king_sq: usize,
    empty: Bitboard,
    them_occ: Bitboard,
    check_mask: Bitboard,
) {
    #[inline(always)]
    const fn shift_fwd<const IS_W: bool>(bb: Bitboard) -> Bitboard {
        if IS_W { bb << 8 } else { bb >> 8 }
    }
    #[inline(always)]
    const fn shift_cap_left<const IS_W: bool>(bb: Bitboard) -> Bitboard {
        if IS_W { bb << 7 } else { bb >> 9 }
    }
    #[inline(always)]
    const fn shift_cap_right<const IS_W: bool>(bb: Bitboard) -> Bitboard {
        if IS_W { bb << 9 } else { bb >> 7 }
    }
    #[inline(always)]
    const fn step_back<const IS_W: bool>(to: u8, d: u8) -> u8 {
        if IS_W { to - d } else { to + d }
    }

    let promo_rank = if IS_WHITE { RANK_8 } else { RANK_1 };
    let double_mid_rank = if IS_WHITE { RANK_3 } else { RANK_6 };
    let start_rank = if IS_WHITE { RANK_2 } else { RANK_7 };
    let us = if IS_WHITE { Color::White } else { Color::Black };

    let unpinned_pawns = our_pawns & !pinned;
    let mut pinned_pawns = our_pawns & pinned;

    // Unpinned single & double pushes + non-capture promotions
    let push1_all = shift_fwd::<IS_WHITE>(unpinned_pawns) & empty;
    let push1_checked = push1_all & check_mask;
    if !NOISY_ONLY {
        let mut single_quiet = push1_checked & !promo_rank;
        let mut double_pushes = (shift_fwd::<IS_WHITE>(push1_all & double_mid_rank) & empty) & check_mask;
        while single_quiet != 0 {
            let to = pop_lsb(&mut single_quiet) as u8;
            list.push(Move::new(step_back::<IS_WHITE>(to, 8), to, MOVE_QUIET));
        }
        while double_pushes != 0 {
            let to = pop_lsb(&mut double_pushes) as u8;
            list.push(Move::new(step_back::<IS_WHITE>(to, 16), to, MOVE_DOUBLE_PAWN_PUSH));
        }
    }
    let mut single_promo = push1_checked & promo_rank;
    while single_promo != 0 {
        let to = pop_lsb(&mut single_promo) as u8;
        push_promotions::<NOISY_ONLY>(list, step_back::<IS_WHITE>(to, 8), to, false);
    }

    // Unpinned captures & capture-promotions
    let cap_left = shift_cap_left::<IS_WHITE>(unpinned_pawns & NOT_FILE_A) & them_occ & check_mask;
    let cap_right = shift_cap_right::<IS_WHITE>(unpinned_pawns & NOT_FILE_H) & them_occ & check_mask;

    let mut cap_left_quiet = cap_left & !promo_rank;
    let mut cap_left_promo = cap_left & promo_rank;
    let mut cap_right_quiet = cap_right & !promo_rank;
    let mut cap_right_promo = cap_right & promo_rank;

    let left_delta = if IS_WHITE { 7 } else { 9 };
    let right_delta = if IS_WHITE { 9 } else { 7 };

    while cap_left_quiet != 0 {
        let to = pop_lsb(&mut cap_left_quiet) as u8;
        list.push(Move::new(step_back::<IS_WHITE>(to, left_delta), to, MOVE_CAPTURE));
    }
    while cap_left_promo != 0 {
        let to = pop_lsb(&mut cap_left_promo) as u8;
        push_promotions::<NOISY_ONLY>(list, step_back::<IS_WHITE>(to, left_delta), to, true);
    }
    while cap_right_quiet != 0 {
        let to = pop_lsb(&mut cap_right_quiet) as u8;
        list.push(Move::new(step_back::<IS_WHITE>(to, right_delta), to, MOVE_CAPTURE));
    }
    while cap_right_promo != 0 {
        let to = pop_lsb(&mut cap_right_promo) as u8;
        push_promotions::<NOISY_ONLY>(list, step_back::<IS_WHITE>(to, right_delta), to, true);
    }

    // Pinned pawns
    while pinned_pawns != 0 {
        let from = pop_lsb(&mut pinned_pawns);
        let pin_line = line_bb(king_sq, from);
        let from_bb = 1u64 << from;

        let p1 = shift_fwd::<IS_WHITE>(from_bb) & empty & pin_line;
        if (p1 & check_mask) != 0 {
            let to = if IS_WHITE { from + 8 } else { from - 8 };
            if (p1 & promo_rank) != 0 {
                push_promotions::<NOISY_ONLY>(list, from as u8, to as u8, false);
            } else if !NOISY_ONLY {
                list.push(Move::new(from as u8, to as u8, MOVE_QUIET));
            }
        }
        if !NOISY_ONLY
            && (from_bb & start_rank) != 0
            && (shift_fwd::<IS_WHITE>(from_bb) & empty) != 0
        {
            let p2 = shift_fwd::<IS_WHITE>(shift_fwd::<IS_WHITE>(from_bb))
                & empty
                & pin_line
                & check_mask;
            if p2 != 0 {
                let to2 = if IS_WHITE { from + 16 } else { from - 16 };
                list.push(Move::new(from as u8, to2 as u8, MOVE_DOUBLE_PAWN_PUSH));
            }
        }
        let mut caps = pawn_attacks(us, from) & them_occ & pin_line & check_mask;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if ((1u64 << to) & promo_rank) != 0 {
                push_promotions::<NOISY_ONLY>(list, from as u8, to as u8, true);
            } else {
                list.push(Move::new(from as u8, to as u8, MOVE_CAPTURE));
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gen_ep_moves(
    board: &Board,
    list: &mut MoveList,
    us: Color,
    them: Color,
    king_sq: usize,
    our_pawns: Bitboard,
    all_occ: Bitboard,
    enemy_pawns: Bitboard,
    enemy_knights: Bitboard,
    enemy_rq: Bitboard,
    enemy_bq: Bitboard,
) {
    if board.ep_square == NO_SQUARE {
        return;
    }
    let ep_sq = board.ep_square as usize;
    let cap_sq = if us == Color::White { ep_sq - 8 } else { ep_sq + 8 };
    let mut attackers = pawn_attacks(them, ep_sq) & our_pawns;
    while attackers != 0 {
        let from = pop_lsb(&mut attackers);
        let occ_after = (all_occ ^ (1u64 << from) ^ (1u64 << cap_sq)) | (1u64 << ep_sq);
        let safe = (rook_attacks(king_sq, occ_after) & enemy_rq) == 0
            && (bishop_attacks(king_sq, occ_after) & enemy_bq) == 0
            && (knight_attacks(king_sq) & enemy_knights) == 0
            && (pawn_attacks(us, king_sq) & (enemy_pawns ^ (1u64 << cap_sq))) == 0;
        if safe {
            list.push(Move::new(from as u8, ep_sq as u8, MOVE_EP_CAPTURE));
        }
    }
}

fn generate_moves_inner<const NOISY_ONLY: bool>(board: &Board, list: &mut MoveList) {
    let us = board.side_to_move;
    let them = us.flip();

    let us_occ = board.occupancies[us.index()];
    let them_occ = board.occupancies[them.index()];
    let all_occ = board.all_occupied;
    let empty = !all_occ;

    let king_sq = board.king_square(us);
    let enemy_pawns = board.piece_bb(them, PieceType::Pawn);
    let enemy_knights = board.piece_bb(them, PieceType::Knight);
    let enemy_rq =
        board.piece_bb(them, PieceType::Rook) | board.piece_bb(them, PieceType::Queen);
    let enemy_bq =
        board.piece_bb(them, PieceType::Bishop) | board.piece_bb(them, PieceType::Queen);

    let (checkers, pinned) = compute_checkers_and_pins(
        us,
        king_sq,
        us_occ,
        them_occ,
        enemy_pawns,
        enemy_knights,
        enemy_rq,
        enemy_bq,
    );

    gen_king_moves::<NOISY_ONLY>(board, list, king_sq, us_occ, them_occ, all_occ, them);

    let num_checkers = checkers.count_ones();
    if num_checkers > 1 {
        return;
    }

    let check_mask = if num_checkers == 0 {
        !0u64
    } else {
        let checker_sq = checkers.trailing_zeros() as usize;
        checkers | between_bb(king_sq, checker_sq)
    };

    if !NOISY_ONLY && num_checkers == 0 {
        gen_castling_moves(board, list, us, all_occ);
    }

    let piece_target_mask = if NOISY_ONLY { them_occ } else { !us_occ };
    gen_piece_moves::<NOISY_ONLY>(
        board,
        list,
        us,
        king_sq,
        pinned,
        them_occ,
        all_occ,
        piece_target_mask,
        check_mask,
    );

    let our_pawns = board.piece_bb(us, PieceType::Pawn);
    if us == Color::White {
        gen_pawns::<NOISY_ONLY, true>(list, our_pawns, pinned, king_sq, empty, them_occ, check_mask);
    } else {
        gen_pawns::<NOISY_ONLY, false>(list, our_pawns, pinned, king_sq, empty, them_occ, check_mask);
    }

    gen_ep_moves(
        board,
        list,
        us,
        them,
        king_sq,
        our_pawns,
        all_occ,
        enemy_pawns,
        enemy_knights,
        enemy_rq,
        enemy_bq,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard;

    fn verify_noisy_tree(board: &mut Board, depth: u8) {
        let mut all = MoveList::new();
        generate_moves(board, &mut all);
        let mut noisy = MoveList::new();
        generate_noisy_moves(board, &mut noisy);

        let mut expected: Vec<u16> = all
            .as_slice()
            .iter()
            .copied()
            .filter(|m| {
                m.is_capture()
                    || (m.is_promotion() && m.promotion_piece_type() == PieceType::Queen)
            })
            .map(|m| m.raw())
            .collect();
        let mut got: Vec<u16> = noisy.as_slice().iter().copied().map(|m| m.raw()).collect();
        expected.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, expected, "noisy movegen mismatch at FEN {}", board.to_fen());

        if depth == 0 {
            return;
        }
        for &mv in all.as_slice() {
            board.make_move(mv);
            verify_noisy_tree(board, depth - 1);
            board.unmake_move(mv);
        }
    }

    #[test]
    fn noisy_movegen_matches_filtered_all_moves() {
        bitboard::init();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ];
        for fen in fens {
            let mut board = Board::from_fen(fen).expect("valid fen");
            verify_noisy_tree(&mut board, 2);
        }
    }
}
