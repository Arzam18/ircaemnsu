//! Bitboard-based Static Exchange Evaluation (SEE) with X-ray support.

use crate::bitboard::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::board::Board;
pub use crate::params::SEE_VALUE;
use crate::types::{
    piece_type_from_u8, Bitboard, Color, Move, PieceType, MOVE_EP_CAPTURE, MOVE_KING_CASTLE,
    MOVE_QUEEN_CASTLE, NO_PIECE,
};

#[inline(always)]
fn all_attackers_to_sq(
    board: &Board,
    sq: usize,
    occ: Bitboard,
    bq: Bitboard,
    rq: Bitboard,
) -> Bitboard {
    (pawn_attacks(Color::Black, sq) & board.piece_bb(Color::White, PieceType::Pawn))
        | (pawn_attacks(Color::White, sq) & board.piece_bb(Color::Black, PieceType::Pawn))
        | (knight_attacks(sq)
            & (board.piece_bb(Color::White, PieceType::Knight)
                | board.piece_bb(Color::Black, PieceType::Knight)))
        | (king_attacks(sq)
            & (board.piece_bb(Color::White, PieceType::King)
                | board.piece_bb(Color::Black, PieceType::King)))
        | (bishop_attacks(sq, occ) & bq)
        | (rook_attacks(sq, occ) & rq)
}

#[inline(always)]
fn least_valuable_attacker(
    board: &Board,
    attackers: Bitboard,
    stm: Color,
) -> (PieceType, Bitboard) {
    let base = stm.index() * 6;
    for pt_idx in 0..6 {
        let sub = attackers & board.pieces[base + pt_idx];
        if sub != 0 {
            return (PieceType::from_index(pt_idx), sub & sub.wrapping_neg());
        }
    }
    (PieceType::King, 0)
}

/// Returns `true` if the static exchange evaluation of `mv` is `>= threshold`.
#[inline]
pub fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    let flags = mv.flags();
    if flags == MOVE_KING_CASTLE || flags == MOVE_QUEEN_CASTLE {
        return 0 >= threshold;
    }

    let from = mv.from() as usize;
    let to = mv.to() as usize;
    let moving_pt = piece_type_from_u8(board.mailbox[from]);

    let captured_val = if flags == MOVE_EP_CAPTURE {
        SEE_VALUE[PieceType::Pawn.index()]
    } else {
        let cap = board.mailbox[to];
        if cap == NO_PIECE {
            0
        } else {
            SEE_VALUE[piece_type_from_u8(cap).index()]
        }
    };

    let (gain0, victim_on_to) = if mv.is_promotion() {
        let promo_pt = mv.promotion_piece_type();
        let promo_val = SEE_VALUE[promo_pt.index()];
        (
            captured_val + promo_val - SEE_VALUE[PieceType::Pawn.index()],
            promo_val,
        )
    } else {
        (captured_val, SEE_VALUE[moving_pt.index()])
    };

    let mut balance = gain0 - threshold;
    if balance < 0 {
        return false;
    }

    balance -= victim_on_to;
    if balance >= 0 {
        return true;
    }

    let mut occ = (board.all_occupied ^ (1u64 << from)) & !(1u64 << to);
    if flags == MOVE_EP_CAPTURE {
        let cap_sq = if board.side_to_move == Color::White {
            to - 8
        } else {
            to + 8
        };
        occ &= !(1u64 << cap_sq);
    }

    let bq = board.piece_bb(Color::White, PieceType::Bishop)
        | board.piece_bb(Color::White, PieceType::Queen)
        | board.piece_bb(Color::Black, PieceType::Bishop)
        | board.piece_bb(Color::Black, PieceType::Queen);
    let rq = board.piece_bb(Color::White, PieceType::Rook)
        | board.piece_bb(Color::White, PieceType::Queen)
        | board.piece_bb(Color::Black, PieceType::Rook)
        | board.piece_bb(Color::Black, PieceType::Queen);

    let mut attackers = all_attackers_to_sq(board, to, occ, bq, rq) & occ;
    let mut stm = board.side_to_move.flip();

    loop {
        let my_attackers = attackers & board.occupancies[stm.index()];
        if my_attackers == 0 {
            break;
        }

        let (pt, attacker_bb) = least_valuable_attacker(board, my_attackers, stm);
        occ ^= attacker_bb;

        if pt == PieceType::Pawn || pt == PieceType::Bishop || pt == PieceType::Queen {
            attackers |= bishop_attacks(to, occ) & bq;
        }
        if pt == PieceType::Rook || pt == PieceType::Queen {
            attackers |= rook_attacks(to, occ) & rq;
        }
        attackers &= occ;

        stm = stm.flip();
        balance = -balance - 1 - SEE_VALUE[pt.index()];

        if balance >= 0 {
            // King cannot stand on `to` if the opponent still attacks `to`
            if pt == PieceType::King && (attackers & board.occupancies[stm.index()]) != 0 {
                stm = stm.flip();
            }
            break;
        }
    }

    stm != board.side_to_move
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard;
    use crate::movegen::generate_moves;
    use crate::types::MoveList;

    fn find_move(board: &Board, uci: &str) -> Move {
        let mut list = MoveList::new();
        generate_moves(board, &mut list);
        list.as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == uci)
            .unwrap_or_else(|| panic!("move {} not found in FEN {}", uci, board.to_fen()))
    }

    #[test]
    fn see_basic_winning_equal_and_losing_captures() {
        bitboard::init();

        // PxN defended by pawn: +300 - 100 = +200 >= 0
        let b1 = Board::from_fen("4k3/3p4/4n3/3P4/8/8/8/4K3 w - - 0 1").expect("valid");
        let mv1 = find_move(&b1, "d5e6");
        assert!(see_ge(&b1, mv1, 0));
        assert!(see_ge(&b1, mv1, 200));
        assert!(!see_ge(&b1, mv1, 201));

        // NxN defended by pawn: +300 - 300 = 0
        let b2 = Board::from_fen("4k3/3p4/4n3/8/3N4/8/8/4K3 w - - 0 1").expect("valid");
        let mv2 = find_move(&b2, "d4e6");
        assert!(see_ge(&b2, mv2, 0));
        assert!(!see_ge(&b2, mv2, 1));

        // QxP defended by pawn: +100 - 900 = -800 < 0
        let b3 = Board::from_fen("4k3/3p4/4p3/8/4Q3/8/8/4K3 w - - 0 1").expect("valid");
        let mv3 = find_move(&b3, "e4e6");
        assert!(!see_ge(&b3, mv3, 0));
        assert!(see_ge(&b3, mv3, -800));
        assert!(!see_ge(&b3, mv3, -799));
    }

    #[test]
    fn see_xray_batteries_and_king_legality() {
        bitboard::init();

        // Rook X-ray: White Q on d2 + R on d1; Black R on d7 + R on d8 (Black K on h8).
        // Qxd7: Q(900) takes R(500) -> Rxd7(500) -> Rxd7(500): net = 500 - 900 + 500 = +100!
        let b_ortho = Board::from_fen("3r3k/3r4/8/8/8/8/3Q4/3RK3 w - - 0 1").expect("valid");
        let mv_ortho = find_move(&b_ortho, "d2d7");
        assert!(see_ge(&b_ortho, mv_ortho, 0));
        assert!(see_ge(&b_ortho, mv_ortho, 100));
        assert!(!see_ge(&b_ortho, mv_ortho, 101));

        // Diagonal X-ray: White B on c3 + Q on b2; Black B on f6 + R on g7.
        // Bxf6: B(320) takes B(320), Black cannot profitably recapture on f6 or loses if Rxf6 -> Qxf6!
        // With Black R on g7: Bxf6(+320), Rxf6(-320), Qxf6(+500) => net +500!
        let b_diag = Board::from_fen("6k1/6r1/5b2/8/8/2B5/1Q6/K7 w - - 0 1").expect("valid");
        let mv_diag = find_move(&b_diag, "c3f6");
        assert!(see_ge(&b_diag, mv_diag, 0));
        assert!(see_ge(&b_diag, mv_diag, 320));
        assert!(!see_ge(&b_diag, mv_diag, 321));

        // Illegal King recapture: White R on e1 takes pawn on e7, defended by Black King on f8,
        // while White Bishop on b4 protects e7 => King cannot capture, so Rxe7 is +100!
        let b_king = Board::from_fen("5k2/4p3/8/8/1B6/8/8/4R1K1 w - - 0 1").expect("valid");
        let mv_king = find_move(&b_king, "e1e7");
        assert!(see_ge(&b_king, mv_king, 0));
        assert!(see_ge(&b_king, mv_king, 100));
        assert!(!see_ge(&b_king, mv_king, 101));
    }

    #[test]
    fn see_en_passant() {
        bitboard::init();
        // White pawn d5 captures Black pawn e5 via d5e6, Black pawn f7 defends e6 => net 0
        let b_ep = Board::from_fen("4k3/5p2/8/3Pp3/8/8/8/4K3 w - e6 0 1").expect("valid");
        let mv_ep = find_move(&b_ep, "d5e6");
        assert!(see_ge(&b_ep, mv_ep, 0));
        assert!(!see_ge(&b_ep, mv_ep, 1));
    }
}
