//! Staged move generation/ordering, MVV-LVA, SEE capture filtering, killer moves,
//! and history/correction-history tables.

use std::mem::MaybeUninit;

use crate::board::Board;
use crate::movegen::{generate_noisy_moves, generate_quiet_moves, is_legal_move};
use crate::params::{
    CAPTURE_MVV_SCALE, CONT_CORR_WEIGHT, CORR_HIST_GRAIN, CORR_HIST_MASK, CORR_HIST_MAX,
    CORR_HIST_SIZE, GOOD_CAPTURE_BASE, HISTORY_BONUS_MAX, HISTORY_BONUS_MULT, MATE_THRESHOLD,
    MAX_SEARCH_PLY, MVV_PROMO_BONUS, MVV_VICTIM_MULT, QSEARCH_CAPTURE_BASE,
    QSEARCH_QUEEN_PROMO_SCORE, QUIET_PROMO_BASE, TT_MOVE_SCORE,
};
pub use crate::params::{MAX_HISTORY, MVV_WEIGHT};
use crate::see::see_ge;
use crate::types::{
    piece_type_from_u8, Color, Move, MoveList, PieceType, MAX_MOVES, MOVE_EP_CAPTURE, NO_PIECE,
};

pub const CONT_HIST_SIZE: usize = 12 * 64 * 12 * 64;
pub const CAPTURE_HIST_SIZE: usize = 12 * 64 * 6;
pub type ContKey = Option<(usize, usize)>; // (piece 0..12, to 0..64)

#[inline(always)]
pub fn corr_index(stm: Color, key: u64) -> usize {
    stm.index() * CORR_HIST_SIZE + ((key as usize) & CORR_HIST_MASK)
}

#[inline(always)]
pub fn cont_index(prev: (usize, usize), piece: usize, to: usize) -> usize {
    ((prev.0 * 64 + prev.1) * 12 + piece) * 64 + to
}

#[inline(always)]
pub fn capture_index(board: &Board, mv: Move) -> usize {
    let from = mv.from() as usize;
    let to = mv.to() as usize;
    let piece = board.mailbox[from] as usize;
    let cap_pt = if mv.flags() == MOVE_EP_CAPTURE {
        PieceType::Pawn.index()
    } else {
        piece_type_from_u8(board.mailbox[to]).index()
    };
    (piece * 64 + to) * 6 + cap_pt
}

pub struct MoveHeuristics {
    pub killers: [[Move; 2]; MAX_SEARCH_PLY],
    pub history: Box<[[[i32; 64]; 64]; 2]>,
    pub cont_history: Vec<i16>,
    pub capture_history: Vec<i16>,
    pub pawn_corr: Vec<i16>,
    pub non_pawn_corr_w: Vec<i16>,
    pub non_pawn_corr_b: Vec<i16>,
    pub cont_corr: Vec<i16>,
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
            cont_history: vec![0i16; CONT_HIST_SIZE],
            capture_history: vec![0i16; CAPTURE_HIST_SIZE],
            pawn_corr: vec![0i16; 2 * CORR_HIST_SIZE],
            non_pawn_corr_w: vec![0i16; 2 * CORR_HIST_SIZE],
            non_pawn_corr_b: vec![0i16; 2 * CORR_HIST_SIZE],
            cont_corr: vec![0i16; CONT_HIST_SIZE],
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NULL; 2]; MAX_SEARCH_PLY];
        self.history.fill([[0; 64]; 64]);
        self.cont_history.fill(0);
        self.capture_history.fill(0);
        self.pawn_corr.fill(0);
        self.non_pawn_corr_w.fill(0);
        self.non_pawn_corr_b.fill(0);
        self.cont_corr.fill(0);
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
                scores[i] = QSEARCH_CAPTURE_BASE + Self::mvv_lva_score(board, mv);
            } else if mv.is_promotion() && mv.promotion_piece_type() == PieceType::Queen {
                scores[i] = QSEARCH_QUEEN_PROMO_SCORE;
            } else {
                scores[i] = 0;
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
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
    pub fn quiet_history_score(
        &self,
        side: usize,
        piece: usize,
        from: usize,
        to: usize,
        cont1: Option<(usize, usize)>,
        cont2: Option<(usize, usize)>,
    ) -> i32 {
        let c1 = cont1.map_or(0, |p| self.cont_history[cont_index(p, piece, to)] as i32);
        let c2 = cont2.map_or(0, |p| self.cont_history[cont_index(p, piece, to)] as i32);
        self.history[side][from][to] + c1 + c2
    }

    #[inline(always)]
    fn apply_history_gravity(entry: &mut i32, delta: i32) {
        let clamped = delta.clamp(-MAX_HISTORY, MAX_HISTORY);
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }

    #[inline(always)]
    fn apply_gravity_i16(entry: &mut i16, delta: i32) {
        let mut e = *entry as i32;
        Self::apply_history_gravity(&mut e, delta);
        *entry = e as i16;
    }

    #[inline(always)]
    pub fn history_bonus(depth: u8) -> i32 {
        ((depth as i32) * (depth as i32) * HISTORY_BONUS_MULT).min(HISTORY_BONUS_MAX)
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
        let bonus = Self::history_bonus(depth);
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

    #[inline]
    pub fn update_quiet_histories(
        &mut self,
        board: &Board,
        best: Move,
        failed: &[Move],
        depth: u8,
        cont1: ContKey,
        cont2: ContKey,
    ) {
        self.update_quiet_history(board.side_to_move, best, failed, depth);
        let bonus = Self::history_bonus(depth);
        for prev in [cont1, cont2].into_iter().flatten() {
            let best_piece = board.mailbox[best.from() as usize] as usize;
            let best_idx = cont_index(prev, best_piece, best.to() as usize);
            Self::apply_gravity_i16(&mut self.cont_history[best_idx], bonus);
            for &mv in failed {
                let piece = board.mailbox[mv.from() as usize] as usize;
                let idx = cont_index(prev, piece, mv.to() as usize);
                Self::apply_gravity_i16(&mut self.cont_history[idx], -bonus);
            }
        }
    }

    #[inline]
    pub fn update_capture_histories(
        &mut self,
        board: &Board,
        best: Option<Move>,
        failed: &[Move],
        depth: u8,
    ) {
        let bonus = Self::history_bonus(depth);
        if let Some(b) = best {
            let idx = capture_index(board, b);
            Self::apply_gravity_i16(&mut self.capture_history[idx], bonus);
        }
        for &mv in failed {
            let idx = capture_index(board, mv);
            Self::apply_gravity_i16(&mut self.capture_history[idx], -bonus);
        }
    }

    #[inline(always)]
    pub fn correct_eval(
        &self,
        board: &Board,
        raw_eval: i32,
        prev1: ContKey,
        prev2: ContKey,
    ) -> i32 {
        let stm = board.side_to_move;
        let pawn_entry = self.pawn_corr[corr_index(stm, board.pawn_key)] as i32;
        let np_w_entry = self.non_pawn_corr_w[corr_index(stm, board.non_pawn_keys[0])] as i32;
        let np_b_entry = self.non_pawn_corr_b[corr_index(stm, board.non_pawn_keys[1])] as i32;
        let cont_entry = match (prev2, prev1) {
            (Some(p2), Some(p1)) => self.cont_corr[cont_index(p2, p1.0, p1.1)] as i32,
            _ => 0,
        };
        let corr = (pawn_entry * 100
            + np_w_entry * 75
            + np_b_entry * 75
            + cont_entry * CONT_CORR_WEIGHT)
            / (CORR_HIST_GRAIN * 100);
        (raw_eval + corr).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
    }

    #[inline]
    pub fn update_corr_history(
        &mut self,
        board: &Board,
        static_eval: i32,
        best_score: i32,
        depth: u8,
        prev1: ContKey,
        prev2: ContKey,
    ) {
        let scaled_bonus = ((best_score - static_eval) * (depth as i32) * 4)
            .clamp(-CORR_HIST_MAX / 4, CORR_HIST_MAX / 4);
        let abs_bonus = scaled_bonus.abs();
        let stm = board.side_to_move;
        let p_idx = corr_index(stm, board.pawn_key);
        let w_idx = corr_index(stm, board.non_pawn_keys[0]);
        let b_idx = corr_index(stm, board.non_pawn_keys[1]);

        let p_old = self.pawn_corr[p_idx] as i32;
        self.pawn_corr[p_idx] =
            (p_old + scaled_bonus - (p_old * abs_bonus) / CORR_HIST_MAX) as i16;

        let w_old = self.non_pawn_corr_w[w_idx] as i32;
        self.non_pawn_corr_w[w_idx] =
            (w_old + scaled_bonus - (w_old * abs_bonus) / CORR_HIST_MAX) as i16;

        let b_old = self.non_pawn_corr_b[b_idx] as i32;
        self.non_pawn_corr_b[b_idx] =
            (b_old + scaled_bonus - (b_old * abs_bonus) / CORR_HIST_MAX) as i16;

        if let (Some(p2), Some(p1)) = (prev2, prev1) {
            let c_idx = cont_index(p2, p1.0, p1.1);
            let c_old = self.cont_corr[c_idx] as i32;
            self.cont_corr[c_idx] =
                (c_old + scaled_bonus - (c_old * abs_bonus) / CORR_HIST_MAX) as i16;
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

#[derive(Copy, Clone, PartialEq, Eq)]
enum Stage {
    TtMove,
    GenNoisy,
    GoodNoisy,
    Killer1,
    Killer2,
    GenQuiets,
    Quiets,
    BadCaptures,
    Done,
}

const BAD_CAPTURES_CAP: usize = 64;

/// Zero-allocation, uninitialized-until-needed staged move picker for `negamax`.
pub struct MovePicker {
    stage: Stage,
    tt_move: Move,
    excluded: Move,
    killer1: Move,
    killer2: Move,
    cont1: ContKey,
    cont2: ContKey,
    list: MaybeUninit<MoveList>,
    scores: [MaybeUninit<i32>; MAX_MOVES],
    idx: usize,
    bad_captures: [MaybeUninit<Move>; BAD_CAPTURES_CAP],
    bad_len: usize,
    bad_idx: usize,
}

impl MovePicker {
    #[inline]
    pub fn new(
        tt_move: Move,
        excluded: Move,
        ply: usize,
        heuristics: &MoveHeuristics,
        cont1: ContKey,
        cont2: ContKey,
    ) -> Self {
        let [killer1, killer2] = if ply < MAX_SEARCH_PLY {
            heuristics.killers[ply]
        } else {
            [Move::NULL, Move::NULL]
        };
        Self {
            stage: Stage::TtMove,
            tt_move,
            excluded,
            killer1,
            killer2,
            cont1,
            cont2,
            list: MaybeUninit::uninit(),
            scores: [const { MaybeUninit::uninit() }; MAX_MOVES],
            idx: 0,
            bad_captures: [const { MaybeUninit::uninit() }; BAD_CAPTURES_CAP],
            bad_len: 0,
            bad_idx: 0,
        }
    }

    #[inline(always)]
    #[allow(unsafe_code, clippy::needless_range_loop)]
    unsafe fn pick_next_move_uninit(
        slice: &mut [Move],
        scores: &mut [MaybeUninit<i32>],
        start_idx: usize,
    ) -> (Move, i32) {
        let mut best_idx = start_idx;
        // SAFETY: caller guarantees `scores[start_idx..slice.len()]` are initialized.
        let mut best_score = unsafe { scores[start_idx].assume_init() };
        for i in (start_idx + 1)..slice.len() {
            // SAFETY: within `0..slice.len()`, initialized by `GenNoisy` / `GenQuiets`.
            let s = unsafe { scores[i].assume_init() };
            if s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        if best_idx != start_idx {
            slice.swap(start_idx, best_idx);
            scores.swap(start_idx, best_idx);
        }
        (slice[start_idx], best_score)
    }

    /// Yields `(mv, is_bad_capture)` in staged priority order without allocating or zeroing arrays on TT cutoffs.
    #[inline]
    #[allow(unsafe_code)]
    pub fn next(&mut self, board: &Board, heuristics: &MoveHeuristics) -> Option<(Move, bool)> {
        loop {
            match self.stage {
                Stage::TtMove => {
                    self.stage = Stage::GenNoisy;
                    if self.tt_move != Move::NULL
                        && self.tt_move != self.excluded
                        && is_legal_move(board, self.tt_move)
                    {
                        return Some((self.tt_move, false));
                    }
                }
                Stage::GenNoisy => {
                    let list = self.list.write(MoveList::new());
                    generate_noisy_moves(board, list);
                    self.idx = 0;
                    for (i, &mv) in list.as_slice().iter().enumerate() {
                        let score = if mv == self.tt_move || mv == self.excluded {
                            i32::MIN
                        } else if mv.is_capture() {
                            let mvv_lva = MoveHeuristics::mvv_lva_score(board, mv);
                            GOOD_CAPTURE_BASE
                                + mvv_lva * CAPTURE_MVV_SCALE
                                + heuristics.capture_history[capture_index(board, mv)] as i32
                        } else {
                            QUIET_PROMO_BASE + MVV_WEIGHT[mv.promotion_piece_type().index()]
                        };
                        self.scores[i].write(score);
                    }
                    self.stage = Stage::GoodNoisy;
                }
                Stage::GoodNoisy => {
                    // SAFETY: `Stage::GenNoisy` always initializes `self.list` and `self.scores[0..len]`.
                    let list = unsafe { self.list.assume_init_mut() };
                    let len = list.len();
                    let slice = list.as_mut_slice();
                    while self.idx < len {
                        // SAFETY: `self.scores[self.idx..len]` are initialized by `GenNoisy`.
                        let (mv, score) =
                            unsafe { Self::pick_next_move_uninit(slice, &mut self.scores, self.idx) };
                        self.idx += 1;
                        if score == i32::MIN {
                            break;
                        }
                        if mv.is_capture() && !see_ge(board, mv, 0) {
                            if self.bad_len < BAD_CAPTURES_CAP {
                                self.bad_captures[self.bad_len].write(mv);
                                self.bad_len += 1;
                            }
                            continue;
                        }
                        return Some((mv, false));
                    }
                    self.stage = Stage::Killer1;
                }
                Stage::Killer1 => {
                    self.stage = Stage::Killer2;
                    let k1 = self.killer1;
                    if k1 != Move::NULL
                        && k1 != self.tt_move
                        && k1 != self.excluded
                        && !k1.is_capture()
                        && !k1.is_promotion()
                        && is_legal_move(board, k1)
                    {
                        return Some((k1, false));
                    }
                }
                Stage::Killer2 => {
                    self.stage = Stage::GenQuiets;
                    let k2 = self.killer2;
                    if k2 != Move::NULL
                        && k2 != self.tt_move
                        && k2 != self.excluded
                        && k2 != self.killer1
                        && !k2.is_capture()
                        && !k2.is_promotion()
                        && is_legal_move(board, k2)
                    {
                        return Some((k2, false));
                    }
                }
                Stage::GenQuiets => {
                    // SAFETY: `Stage::GenNoisy` always runs before `Stage::GenQuiets` and initializes `self.list`.
                    let list = unsafe { self.list.assume_init_mut() };
                    list.clear();
                    generate_quiet_moves(board, list);
                    self.idx = 0;
                    let side = board.side_to_move.index();
                    for (i, &mv) in list.as_slice().iter().enumerate() {
                        let score = if mv == self.tt_move
                            || mv == self.killer1
                            || mv == self.killer2
                            || mv == self.excluded
                        {
                            i32::MIN
                        } else {
                            let from = mv.from() as usize;
                            let to = mv.to() as usize;
                            let piece = board.mailbox[from] as usize;
                            let c1 = self
                                .cont1
                                .map_or(0, |p| heuristics.cont_history[cont_index(p, piece, to)] as i32);
                            let c2 = self
                                .cont2
                                .map_or(0, |p| heuristics.cont_history[cont_index(p, piece, to)] as i32);
                            heuristics.history[side][from][to] + c1 + c2
                        };
                        self.scores[i].write(score);
                    }
                    self.stage = Stage::Quiets;
                }
                Stage::Quiets => {
                    // SAFETY: `Stage::GenQuiets` always initializes `self.list` and `self.scores[0..len]`.
                    let list = unsafe { self.list.assume_init_mut() };
                    let len = list.len();
                    let slice = list.as_mut_slice();
                    if self.idx < len {
                        // SAFETY: `self.scores[self.idx..len]` are initialized by `GenQuiets`.
                        let (mv, score) =
                            unsafe { Self::pick_next_move_uninit(slice, &mut self.scores, self.idx) };
                        self.idx += 1;
                        if score != i32::MIN {
                            return Some((mv, false));
                        }
                    }
                    self.stage = Stage::BadCaptures;
                }
                Stage::BadCaptures => {
                    if self.bad_idx < self.bad_len {
                        // SAFETY: `self.bad_captures[0..self.bad_len]` were initialized in `GoodNoisy`.
                        let mv = unsafe { self.bad_captures[self.bad_idx].assume_init() };
                        self.bad_idx += 1;
                        return Some((mv, true));
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard;
    use crate::types::{
        B1, C3, D5, E2, E4, E6, F3, G1, MOVE_DOUBLE_PAWN_PUSH, MOVE_EP_CAPTURE, MOVE_QUIET,
    };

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
        assert!((-MAX_HISTORY..0).contains(&bad_score));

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

    #[test]
    fn cont_and_capture_history_gravity_bounds() {
        bitboard::init();
        assert_eq!(cont_index((11, 63), 11, 63), CONT_HIST_SIZE - 1);

        let mut h = MoveHeuristics::new();
        let start =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
                .expect("valid fen");
        let prev1 = (10usize, 63usize);
        let prev2 = (6usize, 0usize);
        let cont1 = Some(prev1);
        let cont2 = Some(prev2);
        let best = Move::new(G1, F3, MOVE_QUIET);
        let failed = Move::new(B1, C3, MOVE_QUIET);

        for _ in 0..200 {
            h.update_quiet_histories(&start, best, &[failed], 12, cont1, cont2);
        }

        let best_piece = start.mailbox[G1 as usize] as usize;
        let failed_piece = start.mailbox[B1 as usize] as usize;
        for prev in [prev1, prev2] {
            let b_val = h.cont_history[cont_index(prev, best_piece, F3 as usize)] as i32;
            let f_val = h.cont_history[cont_index(prev, failed_piece, C3 as usize)] as i32;
            assert!(b_val > 0 && b_val <= MAX_HISTORY);
            assert!((-MAX_HISTORY..0).contains(&f_val));
        }

        let ep_board =
            Board::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1").expect("valid fen");
        let ep_mv = Move::new(D5, E6, MOVE_EP_CAPTURE);
        let cap_idx = capture_index(&ep_board, ep_mv);
        assert!(cap_idx < CAPTURE_HIST_SIZE);
        assert_eq!(cap_idx % 6, 0);

        for _ in 0..200 {
            h.update_capture_histories(&ep_board, Some(ep_mv), &[], 12);
        }
        let c_val = h.capture_history[cap_idx] as i32;
        assert!(c_val > 0 && c_val <= MAX_HISTORY);
    }

    #[test]
    fn correction_history_bounds_and_eval_adjustment() {
        bitboard::init();
        crate::nnue::init();

        let mut h = MoveHeuristics::new();
        let board = Board::startpos();
        for _ in 0..200 {
            h.update_corr_history(&board, 0, 500, 12, None, None);
        }

        let stm = board.side_to_move;
        let p = h.pawn_corr[corr_index(stm, board.pawn_key)] as i32;
        let w = h.non_pawn_corr_w[corr_index(stm, board.non_pawn_keys[0])] as i32;
        let b = h.non_pawn_corr_b[corr_index(stm, board.non_pawn_keys[1])] as i32;
        assert!(p > 0 && p <= CORR_HIST_MAX);
        assert!(w > 0 && w <= CORR_HIST_MAX);
        assert!(b > 0 && b <= CORR_HIST_MAX);

        let adjusted = h.correct_eval(&board, 100, None, None);
        assert!(adjusted > 100 && adjusted < MATE_THRESHOLD);
        assert_eq!(
            h.correct_eval(&board, MATE_THRESHOLD, None, None),
            MATE_THRESHOLD - 1
        );

        let prev1 = Some((6, 52));
        let prev2 = Some((0, 12));
        for _ in 0..200 {
            h.update_corr_history(&board, 0, 500, 12, prev1, prev2);
        }
        let c = h.cont_corr[cont_index((0, 12), 6, 52)] as i32;
        assert!(c > 0 && c <= CORR_HIST_MAX);
        let adjusted_with_cont = h.correct_eval(&board, 100, prev1, prev2);
        assert!(adjusted_with_cont > adjusted && adjusted_with_cont < MATE_THRESHOLD);
    }
}
