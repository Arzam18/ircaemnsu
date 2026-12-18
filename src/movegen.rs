//! Strictly legal, zero-allocation move generator using bitboards, Magic Bitboards,
//! pin masks, and check masks, plus O(1) pseudo-legal/legal validation for TT and killer moves.

use crate::bitboard::{
    between_bb, bishop_attacks, king_attacks, knight_attacks, line_bb, pawn_attacks, pop_lsb,
    rook_attacks, NOT_FILE_A, NOT_FILE_H, RANK_1, RANK_2, RANK_3, RANK_6, RANK_7, RANK_8,
};
use crate::board::Board;
use crate::types::{
    piece_type_from_u8, Bitboard, Color, Move, MoveList, Piece, PieceType, B1, B8, BK_CASTLE, BQ_CASTLE, C1, C8, D1,
    D8, E1, E8, F1, F8, G1, G8, MOVE_CAPTURE, MOVE_DOUBLE_PAWN_PUSH, MOVE_EP_CAPTURE,
    MOVE_KING_CASTLE, MOVE_PROMO_BISHOP, MOVE_PROMO_CAPTURE_BISHOP, MOVE_PROMO_CAPTURE_KNIGHT,
    MOVE_PROMO_CAPTURE_QUEEN, MOVE_PROMO_CAPTURE_ROOK, MOVE_PROMO_KNIGHT, MOVE_PROMO_QUEEN,
    MOVE_PROMO_ROOK, MOVE_QUEEN_CASTLE, MOVE_QUIET, NO_PIECE, NO_SQUARE, WK_CASTLE, WQ_CASTLE,
};

const GEN_ALL: u8 = 0;
const GEN_NOISY: u8 = 1;
const GEN_QUIET: u8 = 2;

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
fn push_quiet(list: &mut MoveList, from: u8, mut targets: Bitboard) {
    while targets != 0 {
        let to = pop_lsb(&mut targets) as u8;
        list.push(Move::new(from, to, MOVE_QUIET));
    }
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: u8, to: u8, is_capture: bool) {
    if is_capture {
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_QUEEN));
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_ROOK));
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_BISHOP));
        list.push(Move::new(from, to, MOVE_PROMO_CAPTURE_KNIGHT));
    } else {
        list.push(Move::new(from, to, MOVE_PROMO_QUEEN));
        list.push(Move::new(from, to, MOVE_PROMO_ROOK));
        list.push(Move::new(from, to, MOVE_PROMO_BISHOP));
        list.push(Move::new(from, to, MOVE_PROMO_KNIGHT));
    }
}

#[inline]
pub fn generate_moves(board: &Board, list: &mut MoveList) {
    generate_moves_inner::<GEN_ALL>(board, list);
}

#[inline]
pub fn generate_noisy_moves(board: &Board, list: &mut MoveList) {
    generate_moves_inner::<GEN_NOISY>(board, list);
}

#[inline]
pub fn generate_quiet_moves(board: &Board, list: &mut MoveList) {
    generate_moves_inner::<GEN_QUIET>(board, list);
}

#[inline(always)]
fn push_targets<const MODE: u8>(
    list: &mut MoveList,
    from: usize,
    targets: Bitboard,
    them_occ: Bitboard,
) {
    if MODE == GEN_NOISY {
        push_captures(list, from as u8, targets);
    } else if MODE == GEN_QUIET {
        push_quiet(list, from as u8, targets);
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
#[allow(clippy::too_many_arguments)]
fn gen_king_moves<const MODE: u8>(
    board: &Board,
    list: &mut MoveList,
    king_sq: usize,
    us_occ: Bitboard,
    them_occ: Bitboard,
    all_occ: Bitboard,
    them: Color,
) {
    let occ_no_king = all_occ ^ (1u64 << king_sq);
    let king_target_mask = if MODE == GEN_NOISY {
        them_occ
    } else if MODE == GEN_QUIET {
        !all_occ
    } else {
        !us_occ
    };
    let mut king_targets = king_attacks(king_sq) & king_target_mask;
    while king_targets != 0 {
        let to = pop_lsb(&mut king_targets);
        if !board.is_square_attacked_with_occ(to, them, occ_no_king) {
            let flag = if MODE == GEN_NOISY || (MODE == GEN_ALL && ((them_occ >> to) & 1) != 0) {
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
fn gen_piece_moves<const MODE: u8>(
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
        push_targets::<MODE>(list, from, targets, them_occ);
    }

    let queens = board.piece_bb(us, PieceType::Queen);

    let mut bishops = board.piece_bb(us, PieceType::Bishop) | queens;
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut targets = bishop_attacks(from, all_occ) & piece_target_mask & check_mask;
        if ((pinned >> from) & 1) != 0 {
            targets &= line_bb(king_sq, from);
        }
        push_targets::<MODE>(list, from, targets, them_occ);
    }

    let mut rooks = board.piece_bb(us, PieceType::Rook) | queens;
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut targets = rook_attacks(from, all_occ) & piece_target_mask & check_mask;
        if ((pinned >> from) & 1) != 0 {
            targets &= line_bb(king_sq, from);
        }
        push_targets::<MODE>(list, from, targets, them_occ);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gen_pawns<const MODE: u8, const IS_WHITE: bool>(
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
    if MODE != GEN_NOISY {
        let mut single_quiet = push1_checked & !promo_rank;
        let mut double_pushes =
            (shift_fwd::<IS_WHITE>(push1_all & double_mid_rank) & empty) & check_mask;
        while single_quiet != 0 {
            let to = pop_lsb(&mut single_quiet) as u8;
            list.push(Move::new(step_back::<IS_WHITE>(to, 8), to, MOVE_QUIET));
        }
        while double_pushes != 0 {
            let to = pop_lsb(&mut double_pushes) as u8;
            list.push(Move::new(
                step_back::<IS_WHITE>(to, 16),
                to,
                MOVE_DOUBLE_PAWN_PUSH,
            ));
        }
    }
    if MODE != GEN_QUIET {
        let mut single_promo = push1_checked & promo_rank;
        while single_promo != 0 {
            let to = pop_lsb(&mut single_promo) as u8;
            push_promotions(list, step_back::<IS_WHITE>(to, 8), to, false);
        }

        // Unpinned captures & capture-promotions
        let cap_left =
            shift_cap_left::<IS_WHITE>(unpinned_pawns & NOT_FILE_A) & them_occ & check_mask;
        let cap_right =
            shift_cap_right::<IS_WHITE>(unpinned_pawns & NOT_FILE_H) & them_occ & check_mask;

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
            push_promotions(list, step_back::<IS_WHITE>(to, left_delta), to, true);
        }
        while cap_right_quiet != 0 {
            let to = pop_lsb(&mut cap_right_quiet) as u8;
            list.push(Move::new(step_back::<IS_WHITE>(to, right_delta), to, MOVE_CAPTURE));
        }
        while cap_right_promo != 0 {
            let to = pop_lsb(&mut cap_right_promo) as u8;
            push_promotions(list, step_back::<IS_WHITE>(to, right_delta), to, true);
        }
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
                if MODE != GEN_QUIET {
                    push_promotions(list, from as u8, to as u8, false);
                }
            } else if MODE != GEN_NOISY {
                list.push(Move::new(from as u8, to as u8, MOVE_QUIET));
            }
        }
        if MODE != GEN_NOISY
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
        if MODE != GEN_QUIET {
            let mut caps = pawn_attacks(us, from) & them_occ & pin_line & check_mask;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                if ((1u64 << to) & promo_rank) != 0 {
                    push_promotions(list, from as u8, to as u8, true);
                } else {
                    list.push(Move::new(from as u8, to as u8, MOVE_CAPTURE));
                }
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

fn generate_moves_inner<const MODE: u8>(board: &Board, list: &mut MoveList) {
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

    gen_king_moves::<MODE>(board, list, king_sq, us_occ, them_occ, all_occ, them);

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

    if MODE != GEN_NOISY && num_checkers == 0 {
        gen_castling_moves(board, list, us, all_occ);
    }

    let piece_target_mask = if MODE == GEN_NOISY {
        them_occ
    } else if MODE == GEN_QUIET {
        empty
    } else {
        !us_occ
    };
    gen_piece_moves::<MODE>(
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
        gen_pawns::<MODE, true>(list, our_pawns, pinned, king_sq, empty, them_occ, check_mask);
    } else {
        gen_pawns::<MODE, false>(list, our_pawns, pinned, king_sq, empty, them_occ, check_mask);
    }

    if MODE != GEN_QUIET {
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
}

/// Checks full pseudo-legality + king safety (pins, checks, EP horizontal pin, castling transit)
/// for an arbitrary `Move` in O(1) without calling `make_move`.
#[inline]
pub fn is_legal_move(board: &Board, mv: Move) -> bool {
    if mv == Move::NULL {
        return false;
    }
    let from = mv.from() as usize;
    let to = mv.to() as usize;
    if from == to {
        return false;
    }
    let moving = board.mailbox[from];
    if moving == NO_PIECE {
        return false;
    }
    let us = board.side_to_move;
    let moving_piece = Piece::from_u8(moving);
    if moving_piece.color() != us {
        return false;
    }
    let dest = board.mailbox[to];
    if dest != NO_PIECE
        && (Piece::from_u8(dest).color() == us || piece_type_from_u8(dest) == PieceType::King)
    {
        return false;
    }

    let pt = piece_type_from_u8(moving);
    let flags = mv.flags();
    let them = us.flip();
    let all_occ = board.all_occupied;
    let king_sq = board.king_square(us);
    let to_bb = 1u64 << to;

    // Castling
    if flags == MOVE_KING_CASTLE || flags == MOVE_QUEEN_CASTLE {
        if pt != PieceType::King || dest != NO_PIECE || board.in_check() {
            return false;
        }
        return match (us, flags == MOVE_KING_CASTLE) {
            (Color::White, true) => {
                from == E1 as usize
                    && to == G1 as usize
                    && (board.castling & WK_CASTLE) != 0
                    && (all_occ & ((1u64 << F1) | (1u64 << G1))) == 0
                    && !board.is_square_attacked(F1 as usize, Color::Black)
                    && !board.is_square_attacked(G1 as usize, Color::Black)
            }
            (Color::White, false) => {
                from == E1 as usize
                    && to == C1 as usize
                    && (board.castling & WQ_CASTLE) != 0
                    && (all_occ & ((1u64 << B1) | (1u64 << C1) | (1u64 << D1))) == 0
                    && !board.is_square_attacked(D1 as usize, Color::Black)
                    && !board.is_square_attacked(C1 as usize, Color::Black)
            }
            (Color::Black, true) => {
                from == E8 as usize
                    && to == G8 as usize
                    && (board.castling & BK_CASTLE) != 0
                    && (all_occ & ((1u64 << F8) | (1u64 << G8))) == 0
                    && !board.is_square_attacked(F8 as usize, Color::White)
                    && !board.is_square_attacked(G8 as usize, Color::White)
            }
            (Color::Black, false) => {
                from == E8 as usize
                    && to == C8 as usize
                    && (board.castling & BQ_CASTLE) != 0
                    && (all_occ & ((1u64 << B8) | (1u64 << C8) | (1u64 << D8))) == 0
                    && !board.is_square_attacked(D8 as usize, Color::White)
                    && !board.is_square_attacked(C8 as usize, Color::White)
            }
        };
    }

    // En passant capture
    if flags == MOVE_EP_CAPTURE {
        if pt != PieceType::Pawn
            || dest != NO_PIECE
            || board.ep_square == NO_SQUARE
            || to != board.ep_square as usize
            || (pawn_attacks(us, from) & to_bb) == 0
        {
            return false;
        }
        let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
        if board.mailbox[cap_sq] != Piece::new(them, PieceType::Pawn) as u8 {
            return false;
        }
        let occ_after = (all_occ ^ (1u64 << from) ^ (1u64 << cap_sq)) | to_bb;
        let enemy_pawns = board.piece_bb(them, PieceType::Pawn) ^ (1u64 << cap_sq);
        let enemy_knights = board.piece_bb(them, PieceType::Knight);
        let enemy_rq =
            board.piece_bb(them, PieceType::Rook) | board.piece_bb(them, PieceType::Queen);
        let enemy_bq =
            board.piece_bb(them, PieceType::Bishop) | board.piece_bb(them, PieceType::Queen);
        return (rook_attacks(king_sq, occ_after) & enemy_rq) == 0
            && (bishop_attacks(king_sq, occ_after) & enemy_bq) == 0
            && (knight_attacks(king_sq) & enemy_knights) == 0
            && (pawn_attacks(us, king_sq) & enemy_pawns) == 0;
    }

    let is_cap_dest = dest != NO_PIECE;
    if flags == MOVE_DOUBLE_PAWN_PUSH {
        if pt != PieceType::Pawn || is_cap_dest {
            return false;
        }
        let ok = if us == Color::White {
            (8..16).contains(&from) && to == from + 16 && board.mailbox[from + 8] == NO_PIECE
        } else {
            (48..56).contains(&from) && to + 16 == from && board.mailbox[from - 8] == NO_PIECE
        };
        if !ok {
            return false;
        }
    } else if mv.is_promotion() {
        if pt != PieceType::Pawn {
            return false;
        }
        let promo_rank_ok = if us == Color::White { to >= 56 } else { to < 8 };
        if !promo_rank_ok {
            return false;
        }
        if mv.is_capture() {
            if !is_cap_dest || (pawn_attacks(us, from) & to_bb) == 0 {
                return false;
            }
        } else if is_cap_dest || to != if us == Color::White { from + 8 } else { from - 8 } {
            return false;
        }
    } else if flags == MOVE_QUIET || flags == MOVE_CAPTURE {
        if (flags == MOVE_CAPTURE) != is_cap_dest {
            return false;
        }
        match pt {
            PieceType::King => {
                return (king_attacks(from) & to_bb) != 0
                    && !board.is_square_attacked_with_occ(to, them, all_occ ^ (1u64 << from));
            }
            PieceType::Pawn => {
                if (to_bb & (RANK_1 | RANK_8)) != 0 {
                    return false;
                }
                let ok = if is_cap_dest {
                    (pawn_attacks(us, from) & to_bb) != 0
                } else if us == Color::White {
                    from + 8 == to
                } else {
                    to + 8 == from
                };
                if !ok {
                    return false;
                }
            }
            PieceType::Knight => {
                if (knight_attacks(from) & to_bb) == 0 {
                    return false;
                }
            }
            PieceType::Bishop => {
                if (bishop_attacks(from, all_occ) & to_bb) == 0 {
                    return false;
                }
            }
            PieceType::Rook => {
                if (rook_attacks(from, all_occ) & to_bb) == 0 {
                    return false;
                }
            }
            PieceType::Queen => {
                if ((bishop_attacks(from, all_occ) | rook_attacks(from, all_occ)) & to_bb) == 0 {
                    return false;
                }
            }
        }
    } else {
        return false;
    }

    // Non-king, non-EP, non-castling king safety check
    let not_to = !to_bb;
    let occ_after = (all_occ ^ (1u64 << from)) | to_bb;
    let enemy_pawns = board.piece_bb(them, PieceType::Pawn) & not_to;
    let enemy_knights = board.piece_bb(them, PieceType::Knight) & not_to;
    let enemy_rq =
        (board.piece_bb(them, PieceType::Rook) | board.piece_bb(them, PieceType::Queen)) & not_to;
    let enemy_bq =
        (board.piece_bb(them, PieceType::Bishop) | board.piece_bb(them, PieceType::Queen)) & not_to;

    (pawn_attacks(us, king_sq) & enemy_pawns) == 0
        && (knight_attacks(king_sq) & enemy_knights) == 0
        && (rook_attacks(king_sq, occ_after) & enemy_rq) == 0
        && (bishop_attacks(king_sq, occ_after) & enemy_bq) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard;
    use crate::types::{A1, A2, A7, A8, D4, D5, E4, E5, H8};

    fn verify_partition_tree(board: &mut Board, depth: u8) {
        let mut all = MoveList::new();
        generate_moves(board, &mut all);
        let mut noisy = MoveList::new();
        generate_noisy_moves(board, &mut noisy);
        let mut quiet = MoveList::new();
        generate_quiet_moves(board, &mut quiet);

        let mut expected_noisy: Vec<u16> = all
            .as_slice()
            .iter()
            .copied()
            .filter(|m| m.is_capture() || m.is_promotion())
            .map(|m| m.raw())
            .collect();
        let mut expected_quiet: Vec<u16> = all
            .as_slice()
            .iter()
            .copied()
            .filter(|m| !m.is_capture() && !m.is_promotion())
            .map(|m| m.raw())
            .collect();
        let mut got_noisy: Vec<u16> = noisy.as_slice().iter().copied().map(|m| m.raw()).collect();
        let mut got_quiet: Vec<u16> = quiet.as_slice().iter().copied().map(|m| m.raw()).collect();

        expected_noisy.sort_unstable();
        expected_quiet.sort_unstable();
        got_noisy.sort_unstable();
        got_quiet.sort_unstable();

        assert_eq!(got_noisy, expected_noisy, "noisy mismatch at {}", board.to_fen());
        assert_eq!(got_quiet, expected_quiet, "quiet mismatch at {}", board.to_fen());

        let mut combined = [got_noisy, got_quiet].concat();
        combined.sort_unstable();
        let mut expected_all: Vec<u16> = all.as_slice().iter().copied().map(|m| m.raw()).collect();
        expected_all.sort_unstable();
        assert_eq!(combined, expected_all, "partition mismatch at {}", board.to_fen());

        if depth == 0 {
            return;
        }
        for &mv in all.as_slice() {
            assert!(is_legal_move(board, mv));
            board.make_move(mv);
            verify_partition_tree(board, depth - 1);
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
            verify_partition_tree(&mut board, 2);
        }
    }

    #[test]
    fn is_legal_move_matches_movegen_across_positions() {
        bitboard::init();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/8/8/KPp4r/8/8/8/4k3 w - c6 0 1", // Horizontal EP rank pin
            "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "r3k2r/8/8/8/8/4r3/8/R3K2R w KQkq - 0 1", // In check with castling rights
            "r3k2r/8/8/8/8/5r2/8/R3K2R w KQkq - 0 1", // Transit f1 attacked
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        ];

        // Collect a broad pool of cross-position + adversarial bogus moves
        let mut pool = vec![
            Move::NULL,
            Move::new(E1, E1, MOVE_QUIET),
            Move::new(A2, A7, MOVE_QUIET),
            Move::new(A7, A8, MOVE_QUIET),
            Move::new(E4, E5, MOVE_PROMO_QUEEN),
            Move::new(E4, D5, MOVE_PROMO_CAPTURE_QUEEN),
            Move::new(E1, G1, MOVE_KING_CASTLE),
            Move::new(E1, C1, MOVE_QUEEN_CASTLE),
            Move::new(E8, G8, MOVE_KING_CASTLE),
            Move::new(E8, C8, MOVE_QUEEN_CASTLE),
            Move::new(D4, E5, MOVE_EP_CAPTURE),
            Move::new(A1, H8, 0b0101), // Invalid flag
            Move::new(A1, H8, 0b0110), // Invalid flag
            Move::new(A1, A2, MOVE_CAPTURE),
        ];

        for fen in fens {
            let board = Board::from_fen(fen).expect("valid fen");
            let mut list = MoveList::new();
            generate_moves(&board, &mut list);
            for &mv in list.as_slice() {
                assert!(is_legal_move(&board, mv), "legal move rejected at {}", fen);
                if !pool.contains(&mv) {
                    pool.push(mv);
                }
            }
        }

        for fen in fens {
            let board = Board::from_fen(fen).expect("valid fen");
            let mut legal = MoveList::new();
            generate_moves(&board, &mut legal);
            for &cand in &pool {
                assert_eq!(
                    is_legal_move(&board, cand),
                    legal.as_slice().contains(&cand),
                    "is_legal_move mismatch for {} at {}",
                    cand.to_uci(),
                    fen
                );
            }
        }
    }
}
