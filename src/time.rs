//! Dual-limit (soft + hard) time management and UCI clock allocation.

use crate::params::{
    HARD_LIMIT_MULT, INC_MOVES_DIVISOR, INC_WEIGHT_DEN, INC_WEIGHT_NUM, LOW_TIME_HARD_DIV,
    LOW_TIME_THRESHOLD_MS, MOVETIME_OVERHEAD_MS, NODE_TM_BASE, NODE_TM_MAX_SCALE,
    NODE_TM_MIN_DEPTH, NODE_TM_MIN_SCALE, NODE_TM_MULT, NORMAL_TIME_HARD_DIV,
    NO_INC_MOVES_DIVISOR, SCORE_DROP_EXT_DEN, SCORE_DROP_EXT_NUM, SCORE_DROP_PANIC_CP,
    SOFT_LIMIT_PCT, STABILITY_MIN_COUNT, STABILITY_MIN_DEPTH, STABILITY_SCALE_PCT,
};
pub use crate::params::{DEFAULT_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS};
use crate::types::Color;

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u8>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u32>,
    pub nodes: Option<u64>,
    pub infinite: bool,
}

impl SearchLimits {
    pub fn compute_time_budget(
        &self,
        side_to_move: Color,
        move_overhead_ms: u64,
    ) -> (Option<u128>, Option<u128>) {
        if self.infinite {
            return (None, None);
        }
        if let Some(mt) = self.movetime {
            let hard = mt.saturating_sub(MOVETIME_OVERHEAD_MS).max(1) as u128;
            return (Some(hard), Some(hard));
        }
        let (time_opt, inc_opt) = match side_to_move {
            Color::White => (self.wtime, self.winc),
            Color::Black => (self.btime, self.binc),
        };
        if let Some(time_ms) = time_opt {
            let inc = inc_opt.unwrap_or(0);
            let overhead = move_overhead_ms.min(MAX_MOVE_OVERHEAD_MS);
            let usable_time = time_ms.saturating_sub(overhead);
            let divisor: u64 = match self.movestogo {
                Some(mtg) => mtg.max(1) as u64,
                None => {
                    if inc > 0 {
                        INC_MOVES_DIVISOR
                    } else {
                        NO_INC_MOVES_DIVISOR
                    }
                }
            };
            let base_time = (usable_time / divisor) + (inc * INC_WEIGHT_NUM) / INC_WEIGHT_DEN;
            let hard_cap = if usable_time < LOW_TIME_THRESHOLD_MS {
                (usable_time / LOW_TIME_HARD_DIV).max(1)
            } else {
                (usable_time / NORMAL_TIME_HARD_DIV).max(1)
            };
            let hard_limit = base_time.saturating_mul(HARD_LIMIT_MULT).min(hard_cap).max(1);
            let soft_limit = (base_time.saturating_mul(SOFT_LIMIT_PCT) / 100).min(hard_limit).max(1);
            return (Some(soft_limit as u128), Some(hard_limit as u128));
        }
        (None, None)
    }
}

#[inline]
pub fn compute_node_tm_scale(depth: u8, best_move_nodes: u64, total_nodes: u64) -> f64 {
    if depth < NODE_TM_MIN_DEPTH || total_nodes == 0 {
        return 1.0;
    }
    let best_frac = (best_move_nodes as f64) / (total_nodes as f64);
    ((NODE_TM_BASE - best_frac) * NODE_TM_MULT).clamp(NODE_TM_MIN_SCALE, NODE_TM_MAX_SCALE)
}

#[inline]
pub fn compute_effective_soft_limit(
    base_soft_ms: u128,
    hard_limit_ms: Option<u128>,
    depth: u8,
    stable_count: u8,
    score_drop: i32,
    node_tm_scale: f64,
) -> u128 {
    let base_eff = if score_drop >= SCORE_DROP_PANIC_CP {
        (base_soft_ms * SCORE_DROP_EXT_NUM) / SCORE_DROP_EXT_DEN
    } else if depth >= STABILITY_MIN_DEPTH && stable_count >= STABILITY_MIN_COUNT {
        (base_soft_ms * STABILITY_SCALE_PCT) / 100
    } else {
        base_soft_ms
    };
    let mut eff = ((base_eff as f64) * node_tm_scale).round() as u128;
    if let Some(hard_ms) = hard_limit_ms {
        eff = eff.min(hard_ms);
    }
    eff.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_budget_respects_soft_and_hard_caps() {
        let bullet = SearchLimits {
            wtime: Some(60_000),
            winc: Some(2_000),
            ..Default::default()
        };
        let (soft_60, hard_60) = bullet.compute_time_budget(Color::White, 80);
        // usable = 59920, base = 59920/28 + 1500 = 3640, soft = 2548, hard = 10920
        assert_eq!(soft_60, Some(2_548));
        assert_eq!(hard_60, Some(10_920));

        let rapid = SearchLimits {
            wtime: Some(111_000),
            winc: Some(2_000),
            ..Default::default()
        };
        let (soft_111, hard_111) = rapid.compute_time_budget(Color::White, 80);
        assert_eq!(soft_111, Some(3_822));
        assert_eq!(hard_111, Some(16_383));

        let no_inc = SearchLimits {
            wtime: Some(180_000),
            winc: Some(0),
            ..Default::default()
        };
        let (soft_180, hard_180) = no_inc.compute_time_budget(Color::White, 80);
        assert_eq!(soft_180, Some(2_998));
        assert_eq!(hard_180, Some(12_849));

        let scramble = SearchLimits {
            wtime: Some(8_000),
            winc: Some(2_000),
            ..Default::default()
        };
        let (soft_8, hard_8) = scramble.compute_time_budget(Color::White, 80);
        // usable = 7920, base = 7920/28 + 1500 = 1782, soft = 1247, hard = min(5346, 7920/6) = 1320
        assert_eq!(soft_8, Some(1_247));
        assert_eq!(hard_8, Some(1_320));

        let tight = SearchLimits {
            wtime: Some(1_000),
            winc: Some(5_000),
            ..Default::default()
        };
        let (soft_tight, hard_tight) = tight.compute_time_budget(Color::White, 80);
        assert_eq!(soft_tight, Some(153));
        assert_eq!(hard_tight, Some(153));

        let mtg = SearchLimits {
            wtime: Some(30_080),
            winc: Some(0),
            movestogo: Some(10),
            ..Default::default()
        };
        let (soft_mtg, hard_mtg) = mtg.compute_time_budget(Color::White, 80);
        assert_eq!(soft_mtg, Some(2_100));
        assert_eq!(hard_mtg, Some(6_000));

        let movetime = SearchLimits {
            movetime: Some(1_000),
            ..Default::default()
        };
        assert_eq!(
            movetime.compute_time_budget(Color::White, 80),
            (Some(990), Some(990))
        );

        let infinite = SearchLimits {
            infinite: true,
            wtime: Some(60_000),
            ..Default::default()
        };
        assert_eq!(infinite.compute_time_budget(Color::White, 80), (None, None));
    }
}
