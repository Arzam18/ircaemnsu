//! Move ordering heuristics: MVV-LVA, SEE capture scoring, killer moves, and history tables.

use crate::board::Board;
use crate::params::{
    BAD_CAPTURE_BASE, GOOD_CAPTURE_BASE, HISTORY_BONUS_MAX, HISTORY_BONUS_MULT, KILLER_1_SCORE,
    KILLER_2_SCORE, MAX_SEARCH_PLY, MVV_PROMO_BONUS, MVV_VICTIM_MULT, QSEARCH_QUEEN_PROMO_SCORE,
    QUIET_PROMO_BASE, TT_MOVE_SCORE,
};
pub use crate::params::{MAX_HISTORY, MVV_WEIGHT};
use crate::see::see_ge;
use crate::types::{
    piece_type_from_u8, Color, Move, MoveList, PieceType, MAX_MOVES, MOVE_EP_CAPTURE, NO_PIECE,
};

pub struct MoveHeuristics {
    pub killers: [[Move; 2]; MAX_SEARCH_PLY],
    pub history: Box<[[[i32; 64]; 64]; 2]>,
}

impl Default for MoveHeuristics {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveHeuristics {
    pub fn new() -> Self {
        Self {
            killers: [[Move::NULL; 2]; MAX_SEARCH_PLY],
            history: vec![[[0; 64]; 64]; 2]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NULL; 2]; MAX_SEARCH_PLY];
        self.history.fill([[0; 64]; 64]);
    }

    #[inline(always)]
    pub fn mvv_lva_score(board: &Board, mv: Move) -> i32 {
        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let attacker = piece_type_from_u8(board.mailbox[from]);
        let victim = if mv.flags() == MOVE_EP_CAPTURE {
            PieceType::Pawn
        } else {
            let cap = board.mailbox[to];
            if cap == NO_PIECE {
                PieceType::Pawn
            } else {
                piece_type_from_u8(cap)
            }
        };
        let promo_bonus = if mv.is_promotion() { MVV_PROMO_BONUS } else { 0 };
        MVV_WEIGHT[victim.index()] * MVV_VICTIM_MULT - (attacker.index() as i32) + promo_bonus
    }

    pub fn score_moves(
        &self,
        board: &Board,
        list: &MoveList,
        scores: &mut [i32; MAX_MOVES],
        tt_move: Move,
        ply: usize,
    ) {
        let side = board.side_to_move.index();
        let k1 = if ply < MAX_SEARCH_PLY {
            self.killers[ply][0]
        } else {
            Move::NULL
        };
        let k2 = if ply < MAX_SEARCH_PLY {
            self.killers[ply][1]
        } else {
            Move::NULL
        };

        for (i, &mv) in list.as_slice().iter().enumerate() {
            if mv == tt_move && tt_move != Move::NULL {
                scores[i] = TT_MOVE_SCORE;
            } else if mv.is_capture() {
                let mvv_lva = Self::mvv_lva_score(board, mv);
                if see_ge(board, mv, 0) {
                    scores[i] = GOOD_CAPTURE_BASE + mvv_lva;
                } else {
                    scores[i] = BAD_CAPTURE_BASE + mvv_lva;
                }
            } else if mv.is_promotion() {
                scores[i] = QUIET_PROMO_BASE + MVV_WEIGHT[mv.promotion_piece_type().index()];
            } else if mv == k1 {
                scores[i] = KILLER_1_SCORE;
            } else if mv == k2 {
                scores[i] = KILLER_2_SCORE;
            } else {
                scores[i] = self.history[side][mv.from() as usize][mv.to() as usize];
            }
        }
    }

    pub fn score_qsearch_moves(
        board: &Board,
        list: &MoveList,
        scores: &mut [i32; MAX_MOVES],
        tt_move: Move,
    ) {
        for (i, &mv) in list.as_slice().iter().enumerate() {
            if mv == tt_move && tt_move != Move::NULL {
                scores[i] = TT_MOVE_SCORE;
            } else if mv.is_capture() {
                scores[i] = GOOD_CAPTURE_BASE + Self::mvv_lva_score(board, mv);
            } else if mv.is_promotion() && mv.promotion_piece_type() == PieceType::Queen {
                scores[i] = QSEARCH_QUEEN_PROMO_SCORE;
            } else {
                scores[i] = 0;
            }
        }
    }

    #[inline(always)]
    pub fn pick_next_move(
        slice: &mut [Move],
        scores: &mut [i32; MAX_MOVES],
        start_idx: usize,
    ) -> Move {
        let mut best_idx = start_idx;
        let mut best_score = scores[start_idx];
        for i in (start_idx + 1)..slice.len() {
            if scores[i] > best_score {
                best_score = scores[i];
                best_idx = i;
            }
        }
        if best_idx != start_idx {
            slice.swap(start_idx, best_idx);
            scores.swap(start_idx, best_idx);
        }
        slice[start_idx]
    }

    #[inline(always)]
    fn apply_history_gravity(entry: &mut i32, delta: i32) {
        let clamped = delta.clamp(-MAX_HISTORY, MAX_HISTORY);
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }

    #[inline]
    pub fn record_killer(&mut self, mv: Move, ply: usize) {
        if ply < MAX_SEARCH_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
    }

    #[inline]
    pub fn update_quiet_history(
        &mut self,
        side: Color,
        best_quiet: Move,
        failed_quiets: &[Move],
        depth: u8,
    ) {
        let side_idx = side.index();
        let bonus = ((depth as i32) * (depth as i32) * HISTORY_BONUS_MULT).min(HISTORY_BONUS_MAX);
        Self::apply_history_gravity(
            &mut self.history[side_idx][best_quiet.from() as usize][best_quiet.to() as usize],
            bonus,
        );
        for &mv in failed_quiets {
            Self::apply_history_gravity(
                &mut self.history[side_idx][mv.from() as usize][mv.to() as usize],
                -bonus,
            );
        }
    }

    pub fn age_history(&mut self) {
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                for entry in row.iter_mut() {
                    *entry >>= 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{E2, E4, G1, F3, MOVE_DOUBLE_PAWN_PUSH, MOVE_QUIET};

    #[test]
    fn history_gravity_malus_and_aging() {
        let mut h = MoveHeuristics::new();
        let good = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);
        let bad = Move::new(G1, F3, MOVE_QUIET);

        for _ in 0..40 {
            h.update_quiet_history(Color::White, good, &[bad], 10);
        }
        let good_score = h.history[Color::White.index()][E2 as usize][E4 as usize];
        let bad_score = h.history[Color::White.index()][G1 as usize][F3 as usize];
        assert!(good_score > 0 && good_score <= MAX_HISTORY);
        assert!(bad_score < 0 && bad_score >= -MAX_HISTORY);

        h.age_history();
        assert_eq!(
            h.history[Color::White.index()][E2 as usize][E4 as usize],
            good_score >> 1
        );
        assert_eq!(
            h.history[Color::White.index()][G1 as usize][F3 as usize],
            bad_score >> 1
        );
    }
}
