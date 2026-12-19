//! Negamax + Alpha-Beta (PVS), Aspiration Windows, NMP, LMR, RFP, Check Extensions,
//! Quiescence Search with SEE pruning, SEE-based Move Ordering, and Lockless Lazy SMP.

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use crate::board::Board;
use crate::eval::evaluate;
use crate::movegen::{generate_moves, generate_noisy_moves};
use crate::movepicker::{ContKey, MoveHeuristics, MovePicker};
use crate::params::{
    ASP_INITIAL_DELTA, ASP_MAX_DELTA, ASP_MIN_DEPTH, ASP_THREAD_MOD, ASP_THREAD_STEP,
    CAPTURES_TRIED_CAP, CHECK_EXT_PLY_MARGIN, FP_MARGINS, FP_MAX_DEPTH, FP_NOT_IMPROVING_PENALTY,
    HIST_PRUNE_MARGIN, HIST_PRUNE_MAX_DEPTH, IIR_MIN_DEPTH, LMP_MAX_DEPTH, LMP_QUIET_LIMITS, LMR_BASE, LMR_DIVISOR, LMR_HIST_DIVISOR,
    LMR_MIN_DEPTH, LMR_MIN_MOVE_INDEX, MAX_ITER_DEPTH, NMP_BASE_REDUCTION, NMP_DEPTH_DIVISOR,
    NMP_EVAL_DIVISOR, NMP_EVAL_MAX_BONUS, NMP_MIN_DEPTH, NNUE_PLY_PADDING, NODE_FLUSH_MASK,
    PROBCUT_MARGIN, PROBCUT_MIN_DEPTH,
    QSEARCH_MAX_PLY, QUIETS_TRIED_CAP,
    RAZOR_MARGIN, RAZOR_MAX_DEPTH, RFP_IMPROVING_BONUS, RFP_MARGIN, RFP_MAX_DEPTH, SCORE_NONE, SEE_CAPTURE_MARGIN,
    SEE_PRUNE_MAX_DEPTH, SEE_QUIET_MARGIN, SE_BETA_MUL, SE_DEPTH_MARGIN, SE_DOUBLE_MARGIN,
    SE_DOUBLE_MAX, SE_MIN_DEPTH,
    SMP_SKIP_MIN_DEPTH, SMP_SKIP_MOD, SOFT_LIMIT_STOP_PCT, TIME_CHECK_MASK,
    WINNING_MATE_STREAK_STOP, WORKER_STACK_SIZE,
};
pub use crate::params::{MAX_SEARCH_PLY, MAX_THREADS};
use crate::see::see_ge;
use crate::time::{compute_effective_soft_limit, compute_node_tm_scale};
pub use crate::time::{SearchLimits, DEFAULT_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS};
use crate::tt::{TTFlag, TranspositionTable, DEFAULT_TT_MB, INF, MATE_SCORE, MATE_THRESHOLD};
use crate::types::{Move, MoveList, PieceType, MAX_MOVES};

#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

impl AlignedAtomicU64 {
    fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

struct SearchWorker {
    thread_id: usize,
    nodes: u64,
    stopped: bool,
    completed_depth: u8,
    iter_depth: u8,
    root_history_ply: usize,
    start_time: Instant,
    soft_limit_ms: Option<u128>,
    hard_limit_ms: Option<u128>,
    max_nodes: u64,
    pv_table: Box<[[Move; MAX_SEARCH_PLY]; MAX_SEARCH_PLY]>,
    pv_length: [usize; MAX_SEARCH_PLY],
    heuristics: MoveHeuristics,
    lmr_table: [[u8; 64]; 64],
    eval_stack: [i32; MAX_SEARCH_PLY],
    prev_move_stack: [ContKey; MAX_SEARCH_PLY],
    excluded_move: [Move; MAX_SEARCH_PLY],
    double_extensions: [u8; MAX_SEARCH_PLY],
    root_move_nodes: Vec<u64>,
}

impl SearchWorker {
    fn new(thread_id: usize, lmr_table: [[u8; 64]; 64]) -> Self {
        Self {
            thread_id,
            nodes: 0,
            stopped: false,
            completed_depth: 0,
            iter_depth: 0,
            root_history_ply: 0,
            start_time: Instant::now(),
            soft_limit_ms: None,
            hard_limit_ms: None,
            max_nodes: u64::MAX,
            pv_table: vec![[Move::NULL; MAX_SEARCH_PLY]; MAX_SEARCH_PLY]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            pv_length: [0; MAX_SEARCH_PLY],
            heuristics: MoveHeuristics::new(),
            lmr_table,
            eval_stack: [SCORE_NONE; MAX_SEARCH_PLY],
            prev_move_stack: [None; MAX_SEARCH_PLY],
            excluded_move: [Move::NULL; MAX_SEARCH_PLY],
            double_extensions: [0; MAX_SEARCH_PLY],
            root_move_nodes: vec![0; 4096],
        }
    }

    fn clear_heuristics(&mut self) {
        self.heuristics.clear();
        self.eval_stack.fill(SCORE_NONE);
        self.prev_move_stack.fill(None);
        self.excluded_move.fill(Move::NULL);
        self.double_extensions.fill(0);
        self.root_move_nodes.fill(0);
    }

    #[inline(always)]
    fn root_move_index(mv: Move) -> usize {
        ((mv.from() as usize) << 6) | (mv.to() as usize)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update_cutoff_histories(
        &mut self,
        board: &Board,
        mv: Move,
        is_quiet: bool,
        ply: usize,
        depth: u8,
        quiets_tried: &[Move],
        captures_tried: &[Move],
        cont1: ContKey,
        cont2: ContKey,
    ) {
        if is_quiet {
            self.heuristics.record_killer(mv, ply);
            self.heuristics
                .update_quiet_histories(board, mv, quiets_tried, depth, cont1, cont2);
            self.heuristics
                .update_capture_histories(board, None, captures_tried, depth);
        } else if mv.is_capture() {
            self.heuristics
                .update_capture_histories(board, Some(mv), captures_tried, depth);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn maybe_update_corr_history(
        &mut self,
        board: &Board,
        in_check: bool,
        static_eval: Option<i32>,
        best_score: i32,
        best_move: Move,
        flag: TTFlag,
        depth: u8,
        ply: usize,
    ) {
        if !in_check && best_score.abs() < MATE_THRESHOLD {
            let se = static_eval.unwrap_or_else(|| unreachable!());
            if se.abs() < MATE_THRESHOLD
                && (best_move == Move::NULL
                    || (!best_move.is_capture() && !best_move.is_promotion()))
            {
                let bound_ok = match flag {
                    TTFlag::Exact => true,
                    TTFlag::Beta => best_score > se,
                    TTFlag::Alpha => best_score < se,
                    TTFlag::None => false,
                };
                if bound_ok {
                    let (prev1, prev2) = if ply >= 2 {
                        (self.prev_move_stack[ply - 1], self.prev_move_stack[ply - 2])
                    } else {
                        (None, None)
                    };
                    self.heuristics
                        .update_corr_history(board, se, best_score, depth, prev1, prev2);
                }
            }
        }
    }

    #[inline(always)]
    fn check_limits(&mut self, stop_flag: &AtomicBool, team_stop: &AtomicBool) {
        if self.thread_id == 0 && self.nodes >= self.max_nodes && self.completed_depth >= 1 {
            self.stopped = true;
            return;
        }
        if (self.nodes & TIME_CHECK_MASK) == 0 {
            if stop_flag.load(Ordering::Relaxed) || team_stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return;
            }
            if let Some(hard_ms) = self.hard_limit_ms {
                if (self.thread_id > 0 || self.completed_depth >= 1)
                    && self.start_time.elapsed().as_millis() >= hard_ms
                {
                    self.stopped = true;
                }
            }
        }
    }

    #[inline]
    fn is_repetition(&self, board: &Board) -> bool {
        if board.history_ply < 2 {
            return false;
        }
        let min_ply = board
            .history_ply
            .saturating_sub(board.halfmove_clock as usize);
        let mut pre_root_matches = 0u8;
        let mut idx = board.history_ply as isize - 2;
        while idx >= min_ply as isize {
            let i = idx as usize;
            if board.history[i].hash == board.hash {
                if i >= self.root_history_ply {
                    return true;
                }
                pre_root_matches += 1;
                if pre_root_matches >= 2 {
                    return true;
                }
            }
            idx -= 2;
        }
        false
    }

    #[inline(always)]
    fn bump_node_counter(&mut self, node_counters: &[AlignedAtomicU64]) {
        self.nodes += 1;
        if (self.nodes & NODE_FLUSH_MASK) == 0 {
            node_counters[self.thread_id]
                .0
                .store(self.nodes, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    fn check_draw_or_50move_mate(
        &mut self,
        board: &Board,
        ply: usize,
        stop_flag: &AtomicBool,
        team_stop: &AtomicBool,
    ) -> Result<bool, i32> {
        self.check_limits(stop_flag, team_stop);
        if self.stopped {
            return Err(0);
        }

        if ply > 0 && (self.is_repetition(board) || board.is_insufficient_material()) {
            return Err(0);
        }

        let in_check = board.in_check();
        if ply > 0 && board.halfmove_clock >= 100 {
            if !in_check {
                return Err(0);
            }
            let mut check_list = MoveList::new();
            generate_moves(board, &mut check_list);
            return Err(if check_list.is_empty() {
                -MATE_SCORE + (ply as i32)
            } else {
                0
            });
        }
        Ok(in_check)
    }

    #[inline(always)]
    fn update_pv(&mut self, ply: usize, mv: Move) {
        self.pv_table[ply][ply] = mv;
        let child_len = self.pv_length[ply + 1];
        for j in (ply + 1)..child_len {
            self.pv_table[ply][j] = self.pv_table[ply + 1][j];
        }
        self.pv_length[ply] = child_len;
    }

    #[inline(always)]
    fn refine_eval_with_tt(static_eval: i32, tt_hit: bool, tt_score: i32, tt_flag: TTFlag) -> i32 {
        if tt_hit && tt_score.abs() < MATE_THRESHOLD {
            match tt_flag {
                TTFlag::Exact => tt_score,
                TTFlag::Beta if tt_score > static_eval => tt_score,
                TTFlag::Alpha if tt_score < static_eval => tt_score,
                _ => static_eval,
            }
        } else {
            static_eval
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn quiesce(
        &mut self,
        board: &mut Board,
        tt: &TranspositionTable,
        node_counters: &[AlignedAtomicU64],
        mut alpha: i32,
        beta: i32,
        ply: usize,
        q_ply: usize,
        stop_flag: &AtomicBool,
        team_stop: &AtomicBool,
    ) -> i32 {
        let in_check = match self.check_draw_or_50move_mate(board, ply, stop_flag, team_stop) {
            Ok(c) => c,
            Err(early_score) => return early_score,
        };

        self.bump_node_counter(node_counters);

        let (prev1, prev2) = if q_ply == 0 && ply >= 2 {
            (self.prev_move_stack[ply - 1], self.prev_move_stack[ply - 2])
        } else {
            (None, None)
        };

        if ply >= MAX_SEARCH_PLY - 1 || q_ply >= QSEARCH_MAX_PLY {
            let raw = evaluate(board);
            return self.heuristics.correct_eval(board, raw, prev1, prev2);
        }

        let is_pv = beta - alpha > 1;
        let hit = tt.probe_entry(board.hash, 0, alpha, beta, ply);
        if !is_pv {
            if let Some(score) = hit.cutoff_score {
                return score;
            }
        }
        let tt_move = hit.mv;

        let orig_alpha = alpha;
        let mut best_score = -INF;
        let mut raw_eval: Option<i32> = None;
        if !in_check {
            let raw = hit.raw_eval.unwrap_or_else(|| evaluate(board));
            raw_eval = Some(raw);
            let stand_pat = self.heuristics.correct_eval(board, raw, prev1, prev2);
            let eval = Self::refine_eval_with_tt(stand_pat, hit.hit, hit.score, hit.flag);
            if eval >= beta {
                tt.store(board.hash, 0, eval, TTFlag::Beta, Move::NULL, raw_eval, ply);
                return beta;
            }
            if eval > alpha {
                alpha = eval;
            }
            best_score = eval;
        }

        let mut list = MoveList::new();
        if in_check {
            generate_moves(board, &mut list);
            if list.is_empty() {
                return -MATE_SCORE + (ply as i32);
            }
        } else {
            generate_noisy_moves(board, &mut list);
        }

        let count = list.len();
        let mut scores = [0i32; MAX_MOVES];
        MoveHeuristics::score_qsearch_moves(board, &list, &mut scores, tt_move);

        let mut best_move = Move::NULL;
        let slice = list.as_mut_slice();
        for i in 0..count {
            let mv = MoveHeuristics::pick_next_move(slice, &mut scores, i);

            if !in_check {
                if !mv.is_capture() && mv.promotion_piece_type() != PieceType::Queen {
                    continue;
                }
                // SEE pruning in Quiescence Search: skip losing captures/promotions when not in check
                if !see_ge(board, mv, 0) {
                    continue;
                }
            }

            board.make_move(mv);
            let score = -self.quiesce(
                board,
                tt,
                node_counters,
                -beta,
                -alpha,
                ply + 1,
                q_ply + 1,
                stop_flag,
                team_stop,
            );
            board.unmake_move(mv);

            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        tt.store(
                            board.hash,
                            0,
                            best_score,
                            TTFlag::Beta,
                            best_move,
                            raw_eval,
                            ply,
                        );
                        return beta;
                    }
                }
            }
        }

        if best_score > -INF {
            let flag = if alpha > orig_alpha {
                TTFlag::Exact
            } else {
                TTFlag::Alpha
            };
            tt.store(board.hash, 0, best_score, flag, best_move, raw_eval, ply);
        }

        alpha
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn search_made_move(
        &mut self,
        board: &mut Board,
        tt: &TranspositionTable,
        node_counters: &[AlignedAtomicU64],
        move_idx: usize,
        is_quiet: bool,
        quiet_hist: i32,
        already_gives_check: bool,
        is_pv: bool,
        in_check: bool,
        improving: bool,
        cut_node: bool,
        depth: u8,
        extension: i8,
        alpha: i32,
        beta: i32,
        ply: usize,
        stop_flag: &AtomicBool,
        team_stop: &AtomicBool,
    ) -> i32 {
        let child_depth = ((depth as i32) - 1 + (extension as i32)).max(0) as u8;
        if move_idx == 0 {
            -self.negamax(
                board,
                tt,
                node_counters,
                child_depth,
                -beta,
                -alpha,
                ply + 1,
                true,
                if is_pv { false } else { !cut_node },
                stop_flag,
                team_stop,
            )
        } else {
            let mut zw = if depth >= LMR_MIN_DEPTH
                && move_idx >= LMR_MIN_MOVE_INDEX
                && !in_check
                && is_quiet
                && !already_gives_check
                && !board.in_check()
            {
                let mut r = self.lmr_table[(depth as usize).min(63)][(move_idx + 1).min(63)] as i32;
                if is_pv && r > 1 {
                    r -= 1;
                } else if !is_pv && !improving {
                    r += 1;
                }
                if cut_node {
                    r += 2;
                }
                r -= quiet_hist / LMR_HIST_DIVISOR;
                let r = r.max(0) as u8;
                let new_depth = child_depth.saturating_sub(r).max(1);
                let mut s = -self.negamax(
                    board,
                    tt,
                    node_counters,
                    new_depth,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                    true,
                    stop_flag,
                    team_stop,
                );
                if s > alpha && new_depth < child_depth && !self.stopped {
                    s = -self.negamax(
                        board,
                        tt,
                        node_counters,
                        child_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                        !cut_node,
                        stop_flag,
                        team_stop,
                    );
                }
                s
            } else {
                -self.negamax(
                    board,
                    tt,
                    node_counters,
                    child_depth,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                    !cut_node,
                    stop_flag,
                    team_stop,
                )
            };

            if is_pv && zw > alpha && zw < beta && !self.stopped {
                zw = -self.negamax(
                    board,
                    tt,
                    node_counters,
                    child_depth,
                    -beta,
                    -alpha,
                    ply + 1,
                    true,
                    false,
                    stop_flag,
                    team_stop,
                );
            }
            zw
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        board: &mut Board,
        tt: &TranspositionTable,
        node_counters: &[AlignedAtomicU64],
        mut depth: u8,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        allow_null: bool,
        cut_node: bool,
        stop_flag: &AtomicBool,
        team_stop: &AtomicBool,
    ) -> i32 {
        let excluded = self.excluded_move[ply];
        let is_singular_search = excluded != Move::NULL;
        if !is_singular_search {
            self.pv_length[ply] = ply;
        }

        let in_check = match self.check_draw_or_50move_mate(board, ply, stop_flag, team_stop) {
            Ok(c) => c,
            Err(early_score) => return early_score,
        };

        // Check extension (bounded to prevent search explosion)
        if ply > 0
            && in_check
            && ply < (self.iter_depth as usize) * 2
            && ply < MAX_SEARCH_PLY - CHECK_EXT_PLY_MARGIN
        {
            depth = depth.saturating_add(1);
        }

        if depth == 0 || ply >= MAX_SEARCH_PLY - 1 {
            return self.quiesce(
                board,
                tt,
                node_counters,
                alpha,
                beta,
                ply,
                0,
                stop_flag,
                team_stop,
            );
        }

        self.bump_node_counter(node_counters);

        let is_pv = beta - alpha > 1;
        let orig_alpha = alpha;

        let (tt_move, tt_hit, tt_raw_score, tt_depth, tt_flag, tt_raw_eval) = if is_singular_search
        {
            (Move::NULL, false, 0, 0, TTFlag::None, None)
        } else {
            let hit = tt.probe_entry(board.hash, depth, alpha, beta, ply);
            if !is_pv && ply > 0 {
                if let Some(score) = hit.cutoff_score {
                    return score;
                }
            }
            (hit.mv, hit.hit, hit.score, hit.depth, hit.flag, hit.raw_eval)
        };

        // Internal Iterative Reductions (IIR)
        if !is_singular_search && !in_check && tt_move == Move::NULL && depth >= IIR_MIN_DEPTH {
            depth -= 1;
        }

        // Static evaluation & `improving` heuristic (recorded across all interior nodes to prevent stale stack reads)
        let (raw_eval, static_eval, eval, improving): (Option<i32>, Option<i32>, Option<i32>, bool) =
            if in_check {
                self.eval_stack[ply] = SCORE_NONE;
                (None, None, None, false)
            } else {
                let raw = tt_raw_eval.unwrap_or_else(|| evaluate(board));
                let (prev1, prev2) = if ply >= 2 {
                    (self.prev_move_stack[ply - 1], self.prev_move_stack[ply - 2])
                } else {
                    (None, None)
                };
                let se = self.heuristics.correct_eval(board, raw, prev1, prev2);
                self.eval_stack[ply] = se;
                let imp = if ply >= 2 && self.eval_stack[ply - 2] != SCORE_NONE {
                    se > self.eval_stack[ply - 2]
                } else if ply >= 4 && self.eval_stack[ply - 4] != SCORE_NONE {
                    se > self.eval_stack[ply - 4]
                } else {
                    true
                };
                let refined = Self::refine_eval_with_tt(se, tt_hit, tt_raw_score, tt_flag);
                (Some(raw), Some(se), Some(refined), imp)
            };

        if ply + 1 < MAX_SEARCH_PLY {
            self.double_extensions[ply + 1] = self.double_extensions[ply];
        }

        // Reverse Futility Pruning, Razoring & Null Move Pruning (non-PV, not in check)
        if !is_singular_search && !is_pv && !in_check && ply > 0 {
            let eval = eval.unwrap_or_else(|| unreachable!());

            // Reverse Futility Pruning
            if depth <= RFP_MAX_DEPTH && beta.abs() < MATE_THRESHOLD {
                let rfp_margin = RFP_MARGIN * (depth as i32)
                    - if improving { RFP_IMPROVING_BONUS } else { 0 };
                if eval - rfp_margin >= beta {
                    return eval - rfp_margin;
                }
            }

            // Razoring
            if depth <= RAZOR_MAX_DEPTH
                && alpha.abs() < MATE_THRESHOLD
                && eval + RAZOR_MARGIN * (depth as i32) <= alpha
            {
                let qscore = self.quiesce(
                    board,
                    tt,
                    node_counters,
                    alpha,
                    alpha + 1,
                    ply,
                    0,
                    stop_flag,
                    team_stop,
                );
                if self.stopped {
                    return 0;
                }
                if qscore <= alpha {
                    return qscore;
                }
            }

            // Null Move Pruning
            if allow_null
                && depth >= NMP_MIN_DEPTH
                && beta.abs() < MATE_THRESHOLD
                && eval >= beta
                && board.has_non_pawn_material(board.side_to_move)
            {
                let eval_bonus = ((eval - beta) / NMP_EVAL_DIVISOR).clamp(0, NMP_EVAL_MAX_BONUS) as u8;
                let r = NMP_BASE_REDUCTION + (depth / NMP_DEPTH_DIVISOR) + eval_bonus;
                let reduced_depth = depth.saturating_sub(r);
                self.prev_move_stack[ply] = None;
                board.make_null_move();
                let null_score = -self.negamax(
                    board,
                    tt,
                    node_counters,
                    reduced_depth,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    false,
                    !cut_node,
                    stop_flag,
                    team_stop,
                );
                board.unmake_null_move();

                if self.stopped {
                    return 0;
                }
                if null_score >= beta {
                    return if null_score >= MATE_THRESHOLD {
                        beta
                    } else {
                        null_score
                    };
                }
            }

            // ProbCut
            if depth >= PROBCUT_MIN_DEPTH && beta.abs() < MATE_THRESHOLD {
                let pc_beta = (beta + PROBCUT_MARGIN).min(MATE_THRESHOLD - 1);
                let pc_depth = depth - 4;
                if !(tt_hit
                    && tt_depth >= depth - 3
                    && tt_raw_score < pc_beta
                    && tt_flag != TTFlag::Beta)
                {
                    let pc_see_threshold =
                        (pc_beta - static_eval.unwrap_or_else(|| unreachable!())).max(1);
                    let mut pc_list = MoveList::new();
                    generate_noisy_moves(board, &mut pc_list);
                    let pc_count = pc_list.len();
                    let mut pc_scores = [0i32; MAX_MOVES];
                    MoveHeuristics::score_qsearch_moves(board, &pc_list, &mut pc_scores, tt_move);
                    let pc_slice = pc_list.as_mut_slice();

                    for i in 0..pc_count {
                        let mv = MoveHeuristics::pick_next_move(pc_slice, &mut pc_scores, i);
                        if !see_ge(board, mv, pc_see_threshold) {
                            continue;
                        }
                        self.prev_move_stack[ply] = Some((
                            board.mailbox[mv.from() as usize] as usize,
                            mv.to() as usize,
                        ));
                        board.make_move(mv);
                        let mut score = -self.quiesce(
                            board,
                            tt,
                            node_counters,
                            -pc_beta,
                            -pc_beta + 1,
                            ply + 1,
                            0,
                            stop_flag,
                            team_stop,
                        );
                        if !self.stopped && score >= pc_beta {
                            score = -self.negamax(
                                board,
                                tt,
                                node_counters,
                                pc_depth,
                                -pc_beta,
                                -pc_beta + 1,
                                ply + 1,
                                true,
                                !cut_node,
                                stop_flag,
                                team_stop,
                            );
                        }
                        board.unmake_move(mv);

                        if self.stopped {
                            return 0;
                        }
                        if score >= pc_beta {
                            tt.store(board.hash, depth - 3, score, TTFlag::Beta, mv, raw_eval, ply);
                            return score;
                        }
                    }
                }
            }
        }

        let cont1 = if ply >= 1 {
            self.prev_move_stack[ply - 1]
        } else {
            None
        };
        let cont2 = if ply >= 2 {
            self.prev_move_stack[ply - 2]
        } else {
            None
        };
        let mut picker =
            MovePicker::new(tt_move, excluded, ply, &self.heuristics, cont1, cont2);

        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut quiets_tried = [Move::NULL; QUIETS_TRIED_CAP];
        let mut quiet_count = 0usize;
        let mut captures_tried = [Move::NULL; CAPTURES_TRIED_CAP];
        let mut capture_count = 0usize;
        let mut moves_searched = 0usize;
        let mut quiets_searched = 0usize;
        let can_lmp = !is_pv && !in_check && ply > 0 && depth <= LMP_MAX_DEPTH;
        let lmp_limit = if can_lmp {
            LMP_QUIET_LIMITS[improving as usize][depth as usize]
        } else {
            usize::MAX
        };
        let fp_eval_ceiling = if !is_pv && !in_check && ply > 0 && depth <= FP_MAX_DEPTH {
            let fp_margin = FP_MARGINS[depth as usize]
                - if !improving {
                    FP_NOT_IMPROVING_PENALTY * (depth as i32)
                } else {
                    0
                };
            eval.map(|e| e + fp_margin)
        } else {
            None
        };
        let can_prune = can_lmp || fp_eval_ceiling.is_some();
        let can_see_prune = !in_check && ply > 0 && depth <= SEE_PRUNE_MAX_DEPTH;
        let see_quiet_threshold = SEE_QUIET_MARGIN * (depth as i32) * (depth as i32);
        let see_capture_threshold = SEE_CAPTURE_MARGIN * (depth as i32);
        let [killer_1, killer_2] = if ply < MAX_SEARCH_PLY {
            self.heuristics.killers[ply]
        } else {
            [Move::NULL, Move::NULL]
        };

        let mut move_idx = 0usize;
        while let Some((mv, is_bad_capture)) = picker.next(board, &self.heuristics) {
            let current_move_idx = move_idx;
            move_idx += 1;
            let is_quiet = !mv.is_capture() && !mv.is_promotion();

            let want_lmp_fp = can_prune
                && is_quiet
                && moves_searched > 0
                && best_score > -MATE_THRESHOLD
                && mv != tt_move
                && mv != killer_1
                && mv != killer_2
                && ((can_lmp && quiets_searched >= lmp_limit)
                    || (alpha.abs() < MATE_THRESHOLD
                        && fp_eval_ceiling.is_some_and(|ceil| ceil <= alpha)));

            let want_see_prune = !want_lmp_fp
                && can_see_prune
                && moves_searched > 0
                && best_score > -MATE_THRESHOLD
                && mv != tt_move
                && !mv.is_promotion()
                && if is_quiet {
                    !see_ge(board, mv, see_quiet_threshold)
                } else {
                    is_bad_capture && !see_ge(board, mv, see_capture_threshold)
                };

            let mut extension: i8 = 0;
            if ply > 0
                && !in_check
                && !is_singular_search
                && depth >= SE_MIN_DEPTH
                && mv == tt_move
                && tt_hit
                && tt_depth >= depth.saturating_sub(SE_DEPTH_MARGIN)
                && tt_flag != TTFlag::Alpha
                && tt_raw_score.abs() < MATE_THRESHOLD
                && ply < (self.iter_depth as usize) * 2
                && ply < MAX_SEARCH_PLY - CHECK_EXT_PLY_MARGIN
            {
                let s_beta =
                    (tt_raw_score - (depth as i32) * SE_BETA_MUL).max(-MATE_THRESHOLD + 1);
                let s_depth = (depth - 1) / 2;
                self.excluded_move[ply] = mv;
                let s_score = self.negamax(
                    board,
                    tt,
                    node_counters,
                    s_depth,
                    s_beta - 1,
                    s_beta,
                    ply,
                    false,
                    cut_node,
                    stop_flag,
                    team_stop,
                );
                self.excluded_move[ply] = Move::NULL;

                if self.stopped {
                    return 0;
                }
                if s_score < s_beta {
                    extension = 1;
                    if !is_pv
                        && s_score < s_beta - SE_DOUBLE_MARGIN
                        && self.double_extensions[ply] < SE_DOUBLE_MAX
                    {
                        extension = 2;
                    }
                } else if s_beta >= beta {
                    return s_beta;
                } else if !is_pv && tt_raw_score >= beta {
                    extension = -1;
                }
            }

            let quiet_hist = if is_quiet {
                let from = mv.from() as usize;
                let to = mv.to() as usize;
                let piece = board.mailbox[from] as usize;
                self.heuristics.quiet_history_score(
                    board.side_to_move.index(),
                    piece,
                    from,
                    to,
                    cont1,
                    cont2,
                )
            } else {
                0
            };
            let want_hist_prune = !is_pv
                && !in_check
                && is_quiet
                && depth <= HIST_PRUNE_MAX_DEPTH
                && moves_searched > 0
                && best_score > -MATE_THRESHOLD
                && mv != tt_move
                && mv != killer_1
                && mv != killer_2
                && quiet_hist < -HIST_PRUNE_MARGIN * (depth as i32);
            self.prev_move_stack[ply] =
                Some((board.mailbox[mv.from() as usize] as usize, mv.to() as usize));
            let already_gives_check = if want_lmp_fp || want_see_prune || want_hist_prune {
                board.make_move(mv);
                if !board.in_check() {
                    board.unmake_move(mv);
                    continue;
                }
                true
            } else {
                board.make_move(mv);
                false
            };

            let nodes_before = if ply == 0 { self.nodes } else { 0 };
            let move_idx_for_search = if is_singular_search {
                moves_searched
            } else {
                current_move_idx
            };
            if ply + 1 < MAX_SEARCH_PLY {
                self.double_extensions[ply + 1] =
                    self.double_extensions[ply].saturating_add(u8::from(extension == 2));
            }
            let score = self.search_made_move(
                board,
                tt,
                node_counters,
                move_idx_for_search,
                is_quiet,
                quiet_hist,
                already_gives_check,
                is_pv,
                in_check,
                improving,
                cut_node,
                depth,
                extension,
                alpha,
                beta,
                ply,
                stop_flag,
                team_stop,
            );
            board.unmake_move(mv);
            if ply == 0 {
                let idx = Self::root_move_index(mv);
                self.root_move_nodes[idx] += self.nodes - nodes_before;
            }

            if self.stopped {
                return 0;
            }
            moves_searched += 1;
            if is_quiet {
                quiets_searched += 1;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if !is_singular_search {
                        self.update_pv(ply, mv);
                    }

                    if alpha >= beta {
                        self.update_cutoff_histories(
                            board,
                            mv,
                            is_quiet,
                            ply,
                            depth,
                            &quiets_tried[..quiet_count],
                            &captures_tried[..capture_count],
                            cont1,
                            cont2,
                        );
                        break;
                    }
                }
            }

            if is_quiet && quiet_count < quiets_tried.len() {
                quiets_tried[quiet_count] = mv;
                quiet_count += 1;
            } else if mv.is_capture() && capture_count < captures_tried.len() {
                captures_tried[capture_count] = mv;
                capture_count += 1;
            }
        }

        if moves_searched == 0 {
            return if is_singular_search {
                -INF
            } else if in_check {
                -MATE_SCORE + (ply as i32)
            } else {
                0
            };
        }

        if !is_singular_search {
            let flag = if best_score >= beta {
                TTFlag::Beta
            } else if alpha > orig_alpha {
                TTFlag::Exact
            } else {
                TTFlag::Alpha
            };
            tt.store(board.hash, depth, best_score, flag, best_move, raw_eval, ply);
            self.maybe_update_corr_history(
                board,
                in_check,
                static_eval,
                best_score,
                best_move,
                flag,
                depth,
                ply,
            );
        }

        best_score
    }

    #[allow(clippy::too_many_arguments)]
    fn search_aspiration_window(
        &mut self,
        board: &mut Board,
        tt: &TranspositionTable,
        node_counters: &[AlignedAtomicU64],
        depth: u8,
        prev_best_score: i32,
        stop_flag: &AtomicBool,
        team_stop: &AtomicBool,
    ) -> i32 {
        let mut delta: i32 =
            ASP_INITIAL_DELTA + ((self.thread_id as i32) % ASP_THREAD_MOD) * ASP_THREAD_STEP;
        let mut alpha = (prev_best_score - delta).max(-INF);
        let mut beta = (prev_best_score + delta).min(INF);
        let mut asp_score = prev_best_score;
        loop {
            let s = self.negamax(
                board,
                tt,
                node_counters,
                depth,
                alpha,
                beta,
                0,
                true,
                false,
                stop_flag,
                team_stop,
            );
            if self.stopped {
                break;
            }
            if s <= alpha {
                alpha = if delta > ASP_MAX_DELTA {
                    -INF
                } else {
                    (alpha - delta).max(-INF)
                };
                delta *= 2;
            } else if s >= beta {
                beta = if delta > ASP_MAX_DELTA {
                    INF
                } else {
                    (beta + delta).min(INF)
                };
                delta *= 2;
            } else {
                asp_score = s;
                break;
            }
        }
        asp_score
    }

    fn emit_uci_info(
        &self,
        tt: &TranspositionTable,
        node_counters: &[AlignedAtomicU64],
        depth: u8,
        best_score: i32,
        best_move: Move,
    ) {
        let total_nodes: u64 = node_counters
            .iter()
            .map(|c| c.0.load(Ordering::Relaxed))
            .sum();
        let elapsed_ms = self.start_time.elapsed().as_millis();
        let nps = (total_nodes as u128 * 1000)
            .checked_div(elapsed_ms)
            .unwrap_or(total_nodes as u128 * 1000);

        let score_str = if best_score.abs() >= MATE_THRESHOLD {
            let plies_to_mate = (MATE_SCORE - best_score.abs()).max(1);
            let moves_to_mate = (plies_to_mate + 1) / 2;
            if best_score > 0 {
                format!("mate {}", moves_to_mate)
            } else {
                format!("mate -{}", moves_to_mate)
            }
        } else {
            format!("cp {}", best_score)
        };

        let mut pv_str = String::new();
        for (i, mv) in self.pv_table[0]
            .iter()
            .take(self.pv_length[0])
            .enumerate()
        {
            if i > 0 {
                pv_str.push(' ');
            }
            pv_str.push_str(&mv.to_uci());
        }
        if pv_str.is_empty() {
            pv_str = best_move.to_uci();
        }

        let hashfull = tt.hashfull();
        println!(
            "info depth {} score {} nodes {} nps {} hashfull {} time {} pv {}",
            depth, score_str, total_nodes, nps, hashfull, elapsed_ms, pv_str
        );
        let _ = io::stdout().flush();
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn should_stop_after_iteration(
        &self,
        is_timed_game: bool,
        depth: u8,
        stable_count: u8,
        score_drop: i32,
        node_tm_scale: f64,
        winning_mate_streak: u8,
    ) -> bool {
        if self.nodes >= self.max_nodes {
            return true;
        }
        if let Some(soft_ms) = self.soft_limit_ms {
            if is_timed_game {
                let effective_soft = compute_effective_soft_limit(
                    soft_ms,
                    self.hard_limit_ms,
                    depth,
                    stable_count,
                    score_drop,
                    node_tm_scale,
                );
                if self.start_time.elapsed().as_millis()
                    >= (effective_soft * SOFT_LIMIT_STOP_PCT) / 100
                {
                    return true;
                }
            } else if self.start_time.elapsed().as_millis() >= soft_ms {
                return true;
            }
        }
        is_timed_game && winning_mate_streak >= WINNING_MATE_STREAK_STOP
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        board: &mut Board,
        tt: &TranspositionTable,
        node_counters: &[AlignedAtomicU64],
        limits: &SearchLimits,
        start_time: Instant,
        soft_limit_ms: Option<u128>,
        hard_limit_ms: Option<u128>,
        stop_flag: &AtomicBool,
        team_stop: &AtomicBool,
        emit_info: bool,
    ) -> (Move, i32) {
        self.nodes = 0;
        self.stopped = false;
        self.completed_depth = 0;
        self.root_history_ply = board.history_ply;
        self.start_time = start_time;
        self.soft_limit_ms = soft_limit_ms;
        self.hard_limit_ms = hard_limit_ms;
        self.max_nodes = limits.nodes.unwrap_or(u64::MAX);
        self.eval_stack.fill(SCORE_NONE);
        self.prev_move_stack.fill(None);
        self.excluded_move.fill(Move::NULL);
        self.double_extensions.fill(0);
        self.root_move_nodes.fill(0);
        board.reserve_nnue_capacity(MAX_SEARCH_PLY + NNUE_PLY_PADDING);

        let mut root_moves = MoveList::new();
        generate_moves(board, &mut root_moves);
        if root_moves.is_empty() {
            return (Move::NULL, if board.in_check() { -MATE_SCORE } else { 0 });
        }

        let mut best_move = root_moves.as_slice()[0];
        let mut best_score: i32 = 0;
        let max_depth = limits.depth.unwrap_or(MAX_ITER_DEPTH).clamp(1, MAX_ITER_DEPTH);
        let is_timed_game = self.soft_limit_ms.is_some()
            && limits.movetime.is_none()
            && !limits.infinite
            && limits.depth.is_none()
            && limits.nodes.is_none();
        let mut prev_best_move = Move::NULL;
        let mut stable_count: u8 = 0;
        let mut prev_score: Option<i32> = None;
        let mut winning_mate_streak: u8 = 0;

        for d in 1..=max_depth {
            if self.thread_id > 0
                && d >= SMP_SKIP_MIN_DEPTH
                && (d as usize + self.thread_id).is_multiple_of(SMP_SKIP_MOD)
            {
                continue;
            }

            self.iter_depth = d;
            let score = if d < ASP_MIN_DEPTH || best_score.abs() >= MATE_THRESHOLD {
                self.negamax(board, tt, node_counters, d, -INF, INF, 0, true, false, stop_flag, team_stop)
            } else {
                self.search_aspiration_window(
                    board,
                    tt,
                    node_counters,
                    d,
                    best_score,
                    stop_flag,
                    team_stop,
                )
            };

            if self.stopped && d > 1 {
                break;
            }

            self.completed_depth = d;
            best_score = score;
            if self.pv_length[0] > 0 && self.pv_table[0][0] != Move::NULL {
                best_move = self.pv_table[0][0];
            }

            let score_drop = if let Some(ps) = prev_score {
                if ps.abs() < MATE_THRESHOLD && best_score.abs() < MATE_THRESHOLD {
                    ps.saturating_sub(best_score)
                } else {
                    0
                }
            } else {
                0
            };
            if best_move == prev_best_move {
                stable_count = stable_count.saturating_add(1);
            } else {
                prev_best_move = best_move;
                stable_count = 1;
            }
            prev_score = Some(best_score);
            if best_score >= MATE_THRESHOLD {
                winning_mate_streak = winning_mate_streak.saturating_add(1);
            } else {
                winning_mate_streak = 0;
            }

            node_counters[self.thread_id]
                .0
                .store(self.nodes, Ordering::Relaxed);

            if emit_info && self.thread_id == 0 {
                self.emit_uci_info(tt, node_counters, d, best_score, best_move);
            }

            if self.stopped {
                break;
            }
            let node_tm_scale = if is_timed_game && best_move != Move::NULL {
                let best_idx = Self::root_move_index(best_move);
                compute_node_tm_scale(d, self.root_move_nodes[best_idx], self.nodes)
            } else {
                1.0
            };
            if self.thread_id == 0
                && self.should_stop_after_iteration(
                    is_timed_game,
                    d,
                    stable_count,
                    score_drop,
                    node_tm_scale,
                    winning_mate_streak,
                )
            {
                break;
            }
        }

        node_counters[self.thread_id]
            .0
            .store(self.nodes, Ordering::Relaxed);
        (best_move, best_score)
    }
}

pub struct Searcher {
    pub tt: TranspositionTable,
    pub num_threads: usize,
    pub move_overhead_ms: u64,
    pub nodes: u64,
    lmr_table: [[u8; 64]; 64],
    workers: Vec<SearchWorker>,
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new(DEFAULT_TT_MB)
    }
}

impl Searcher {
    pub fn new(tt_mb: usize) -> Self {
        let mut lmr_table = [[0u8; 64]; 64];
        for (d, row) in lmr_table.iter_mut().enumerate().skip(1) {
            for (m, cell) in row.iter_mut().enumerate().skip(1) {
                let r = LMR_BASE + (d as f64).ln() * (m as f64).ln() / LMR_DIVISOR;
                *cell = (r as u8).max(1);
            }
        }

        let workers = vec![SearchWorker::new(0, lmr_table)];
        Self {
            tt: TranspositionTable::new(tt_mb),
            num_threads: 1,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            nodes: 0,
            lmr_table,
            workers,
        }
    }

    pub fn set_threads(&mut self, threads: usize) {
        let clamped = threads.clamp(1, MAX_THREADS);
        self.num_threads = clamped;
        while self.workers.len() < clamped {
            let id = self.workers.len();
            self.workers.push(SearchWorker::new(id, self.lmr_table));
        }
    }

    pub fn set_move_overhead(&mut self, overhead_ms: u64) {
        self.move_overhead_ms = overhead_ms.min(MAX_MOVE_OVERHEAD_MS);
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        for w in &mut self.workers {
            w.clear_heuristics();
        }
    }

    fn try_trivial_root(
        board: &mut Board,
        limits: &SearchLimits,
        emit_uci: bool,
    ) -> Option<(Move, i32)> {
        let mut root_moves = MoveList::new();
        generate_moves(board, &mut root_moves);
        if root_moves.is_empty() {
            if emit_uci {
                println!("bestmove 0000");
                let _ = io::stdout().flush();
            }
            return Some((Move::NULL, if board.in_check() { -MATE_SCORE } else { 0 }));
        }

        if root_moves.len() == 1
            && limits.depth.is_none()
            && limits.movetime.is_none()
            && limits.nodes.is_none()
            && !limits.infinite
        {
            let only_move = root_moves.as_slice()[0];
            let score = evaluate(board);
            if emit_uci {
                println!(
                    "info depth 1 score cp {} nodes 0 nps 0 time 0 pv {}",
                    score,
                    only_move.to_uci()
                );
                println!("bestmove {}", only_move.to_uci());
                let _ = io::stdout().flush();
            }
            return Some((only_move, score));
        }
        None
    }

    pub fn search(
        &mut self,
        board: &mut Board,
        limits: &SearchLimits,
        stop_flag: &AtomicBool,
        emit_uci: bool,
    ) -> (Move, i32) {
        let n_threads = self.num_threads.clamp(1, MAX_THREADS);
        if self.workers.len() < n_threads {
            self.set_threads(n_threads);
        }

        if let Some(res) = Self::try_trivial_root(board, limits, emit_uci) {
            self.nodes = 0;
            return res;
        }

        self.tt.new_search();
        for w in &mut self.workers[..n_threads] {
            w.heuristics.age_history();
        }

        let start_time = Instant::now();
        let (soft, hard) = limits.compute_time_budget(board.side_to_move, self.move_overhead_ms);
        let node_counters: Vec<AlignedAtomicU64> =
            (0..n_threads).map(|_| AlignedAtomicU64::new(0)).collect();
        let team_stop = AtomicBool::new(false);

        let (best_move, best_score) = if n_threads == 1 {
            self.workers[0].run(
                board,
                &self.tt,
                &node_counters,
                limits,
                start_time,
                soft,
                hard,
                stop_flag,
                &team_stop,
                emit_uci,
            )
        } else {
            let tt_ref = &self.tt;
            let counters_ref = &node_counters;
            let team_stop_ref = &team_stop;
            let (first, helpers) = self.workers[..n_threads].split_at_mut(1);
            let main_worker = &mut first[0];

            let mut helper_boards: Vec<Board> = (0..helpers.len())
                .map(|_| {
                    let mut b = board.clone();
                    b.reserve_nnue_capacity(MAX_SEARCH_PLY + NNUE_PLY_PADDING);
                    b
                })
                .collect();

            thread::scope(|s| {
                for (w, hboard) in helpers.iter_mut().zip(helper_boards.iter_mut()) {
                    let hlimits = limits.clone();
                    let _ = thread::Builder::new()
                        .name(format!("smp-{}", w.thread_id))
                        .stack_size(WORKER_STACK_SIZE)
                        .spawn_scoped(s, move || {
                            w.run(
                                hboard,
                                tt_ref,
                                counters_ref,
                                &hlimits,
                                start_time,
                                None,
                                hard,
                                stop_flag,
                                team_stop_ref,
                                false,
                            );
                        });
                }

                let main_res = main_worker.run(
                    board,
                    tt_ref,
                    counters_ref,
                    limits,
                    start_time,
                    soft,
                    hard,
                    stop_flag,
                    team_stop_ref,
                    emit_uci,
                );
                team_stop_ref.store(true, Ordering::Relaxed);
                main_res
            })
        };

        self.nodes = node_counters
            .iter()
            .map(|c| c.0.load(Ordering::Relaxed))
            .sum();

        if emit_uci {
            println!("bestmove {}", best_move.to_uci());
            let _ = io::stdout().flush();
        }

        (best_move, best_score)
    }

    pub fn search_fixed_nodes(&mut self, board: &mut Board, max_nodes: u64) -> (Move, i32) {
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            nodes: Some(max_nodes),
            ..Default::default()
        };
        self.search(board, &limits, &stop, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bitboard, nnue};

    #[test]
    fn finds_mate_in_3_philidor_smothered_mate() {
        bitboard::init();
        nnue::init();
        // White to move: 1. Nh6+ Kh8 2. Qg8+ Rxg8 3. Nf7#
        let mut board =
            Board::from_fen("r4rk1/5Npp/8/3Q4/8/8/5PPP/6K1 w - - 0 1").expect("valid fen");
        let mut searcher = Searcher::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(6),
            ..Default::default()
        };

        let (best_move, score) = searcher.search(&mut board, &limits, &stop, false);
        assert_eq!(best_move.to_uci(), "f7h6");
        assert_eq!(score, MATE_SCORE - 5);
    }

    #[test]
    fn threefold_repetition_scores_draw() {
        bitboard::init();
        nnue::init();
        let mut board = Board::startpos();
        let moves = [
            "g1f3", "g8f6", "f3g1", "f6g8", // 2nd occurrence at root after 4 plies
            "g1f3", "g8f6", "f3g1", "f6g8", // 3rd occurrence
        ];
        for uci in moves {
            let mut list = MoveList::new();
            generate_moves(&board, &mut list);
            let mv = list
                .as_slice()
                .iter()
                .copied()
                .find(|m| m.to_uci() == uci)
                .expect("legal move");
            board.make_move(mv);
        }

        let mut searcher = Searcher::new(4);
        searcher.workers[0].root_history_ply = 4;
        assert!(searcher.workers[0].is_repetition(&board));
    }

    #[test]
    fn null_move_zobrist_and_unmake_integrity() {
        use crate::types::{Color, NO_SQUARE};
        bitboard::init();
        nnue::init();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
        ];

        for fen in fens {
            let mut board = Board::from_fen(fen).expect("valid fen");
            let snap_fen = board.to_fen();
            let snap_hash = board.hash;
            let snap_ep = board.ep_square;
            let snap_castling = board.castling;
            let snap_halfmove = board.halfmove_clock;
            let snap_fullmove = board.fullmove_number;
            let snap_ply = board.history_ply;
            let snap_side = board.side_to_move;

            board.make_null_move();
            assert_eq!(board.ep_square, NO_SQUARE);
            assert_ne!(board.side_to_move, snap_side);
            assert_eq!(
                board.side_to_move,
                match snap_side {
                    Color::White => Color::Black,
                    Color::Black => Color::White,
                }
            );
            assert!(board.verify_consistency().is_ok());

            board.unmake_null_move();
            assert_eq!(board.to_fen(), snap_fen);
            assert_eq!(board.hash, snap_hash);
            assert_eq!(board.ep_square, snap_ep);
            assert_eq!(board.castling, snap_castling);
            assert_eq!(board.halfmove_clock, snap_halfmove);
            assert_eq!(board.fullmove_number, snap_fullmove);
            assert_eq!(board.history_ply, snap_ply);
            assert_eq!(board.side_to_move, snap_side);
            assert!(board.verify_consistency().is_ok());
        }
    }

    #[test]
    fn finds_anastasia_mate_in_3() {
        bitboard::init();
        nnue::init();
        // White to move: 1. Ne7+ Kh8 2. Qxh7+ Kxh7 3. Rh3#
        let mut board =
            Board::from_fen("r4rk1/pp3ppp/8/3N3Q/8/2R5/PPP2PPP/6K1 w - - 0 1").expect("valid fen");
        let mut searcher = Searcher::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(6),
            ..Default::default()
        };

        let (best_move, score) = searcher.search(&mut board, &limits, &stop, false);
        assert_eq!(best_move.to_uci(), "d5e7");
        assert_eq!(score, MATE_SCORE - 5);
    }

    #[test]
    fn smart_time_management_tweaks() {
        bitboard::init();
        nnue::init();

        // Stability reduction (-20%) only when depth >= 7 and stable_count >= 5
        assert_eq!(
            compute_effective_soft_limit(2_000, Some(6_000), 7, 5, 0, 1.0),
            1_600
        );
        assert_eq!(
            compute_effective_soft_limit(2_000, Some(6_000), 6, 5, 0, 1.0),
            2_000
        );
        assert_eq!(
            compute_effective_soft_limit(2_000, Some(6_000), 7, 4, 0, 1.0),
            2_000
        );

        // Score drop >= 45 cp extends soft limit (1.8x), overrides stability, clamps to hard limit
        assert_eq!(
            compute_effective_soft_limit(2_000, Some(6_000), 8, 5, 45, 1.0),
            3_600
        );
        assert_eq!(
            compute_effective_soft_limit(2_000, Some(2_500), 8, 1, 80, 1.0),
            2_500
        );

        // Single legal move returns immediately without searching
        let mut board = Board::from_fen("7k/8/5N2/8/8/8/8/4K2R b - - 0 1").expect("valid fen");
        let mut searcher = Searcher::new(4);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            wtime: Some(60_000),
            btime: Some(60_000),
            winc: Some(2_000),
            binc: Some(2_000),
            ..Default::default()
        };
        let (mv, _) = searcher.search(&mut board, &limits, &stop, false);
        assert_eq!(mv.to_uci(), "h8g7");
        assert_eq!(searcher.nodes, 0);
    }

    #[test]
    fn node_based_time_management_scaling() {
        // Depth below minimum or zero total nodes returns neutral 1.0
        assert!((compute_node_tm_scale(4, 900, 1000) - 1.0).abs() < 1e-9);
        assert!((compute_node_tm_scale(6, 0, 0) - 1.0).abs() < 1e-9);

        // High best_frac -> scale < 1.0 ((1.50 - 0.90) * 1.35 = 0.81)
        let high = compute_node_tm_scale(6, 900, 1000);
        assert!(high < 1.0 && (high - 0.81).abs() < 1e-9);

        // Low best_frac -> scale > 1.0 ((1.50 - 0.20) * 1.35 = 1.755)
        let low = compute_node_tm_scale(6, 200, 1000);
        assert!(low > 1.0 && (low - 1.755).abs() < 1e-9);

        // Bounds clamped within [0.55, 1.85]
        let min_clamped = compute_node_tm_scale(8, 2000, 1000);
        assert!((min_clamped - 0.55).abs() < 1e-9);
        let max_clamped = compute_node_tm_scale(8, 0, 1000);
        assert!((max_clamped - 1.85).abs() < 1e-9);

        // Effective soft limit never exceeds hard_limit_ms
        assert_eq!(
            compute_effective_soft_limit(2_000, Some(2_500), 6, 1, 0, 1.85),
            2_500
        );
    }

    #[test]
    fn lazy_smp_4_threads_smoke_and_mate() {
        bitboard::init();
        nnue::init();

        let mut searcher = Searcher::new(16);
        searcher.set_threads(4);
        let stop = AtomicBool::new(false);

        let mut start = Board::startpos();
        let limits = SearchLimits {
            depth: Some(7),
            ..Default::default()
        };
        let (mv, _) = searcher.search(&mut start, &limits, &stop, false);
        assert_ne!(mv, Move::NULL);
        assert!(searcher.nodes > 0);

        let mut philidor =
            Board::from_fen("r4rk1/5Npp/8/3Q4/8/8/5PPP/6K1 w - - 0 1").expect("valid fen");
        let mate_limits = SearchLimits {
            depth: Some(6),
            ..Default::default()
        };
        let (mate_mv, score) = searcher.search(&mut philidor, &mate_limits, &stop, false);
        assert_eq!(mate_mv.to_uci(), "f7h6");
        assert_eq!(score, MATE_SCORE - 5);
    }

    #[test]
    fn insufficient_material_and_qsearch_quiet_queen_promo() {
        bitboard::init();
        nnue::init();

        let mut searcher = Searcher::new(8);
        let stop = AtomicBool::new(false);

        // K+B vs K+B on same color squares after capture => exact 0 draw
        let mut draw_board =
            Board::from_fen("5b2/8/4k3/8/8/4K3/8/2B5 w - - 0 1").expect("valid fen");
        let limits = SearchLimits {
            depth: Some(4),
            ..Default::default()
        };
        let (_, draw_score) = searcher.search(&mut draw_board, &limits, &stop, false);
        assert_eq!(draw_score, 0);

        // Quiet queen promotion tactical check at depth 1 (visible only via QSearch quiet queen promo)
        let mut promo_board =
            Board::from_fen("6k1/4P2p/6p1/8/8/6P1/5P1P/6K1 w - - 0 1").expect("valid fen");
        let d1 = SearchLimits {
            depth: Some(1),
            ..Default::default()
        };
        let (promo_mv, promo_score) = searcher.search(&mut promo_board, &d1, &stop, false);
        assert_eq!(promo_mv.to_uci(), "e7e8q");
        assert!(promo_score > 1500, "expected > 1500 cp, got {}", promo_score);

        // 50-move rule at halfmove_clock == 99: any non-pawn, non-capture move reaches clock 100 -> 0 draw
        // (even in a +Queen position at depth 2 where RFP/QSearch previously masked it)
        let mut fifty_board =
            Board::from_fen("6k1/8/8/8/8/8/3Q4/6K1 w - - 99 70").expect("valid fen");
        let d2 = SearchLimits {
            depth: Some(2),
            ..Default::default()
        };
        let (_, fifty_score) = searcher.search(&mut fifty_board, &d2, &stop, false);
        assert_eq!(fifty_score, 0);
    }

    #[test]
    fn singular_extension_depth_10_smoke_and_cleanup() {
        bitboard::init();
        nnue::init();

        let mut board = Board::from_fen(
            "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 8",
        )
        .expect("valid fen");
        let mut searcher = Searcher::new(16);
        let stop = AtomicBool::new(false);
        let limits = SearchLimits {
            depth: Some(10),
            ..Default::default()
        };
        let (mv, _) = searcher.search(&mut board, &limits, &stop, false);
        assert_ne!(mv, Move::NULL);
        assert!(searcher.nodes > 0);
        assert!(searcher.workers[0].excluded_move.iter().all(|&m| m == Move::NULL));
    }
}
