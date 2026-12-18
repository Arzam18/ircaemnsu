//! Centralized engine constants and tuning parameters (`v0.7.3` zero-behavior-change layout).

// === Search & Pruning ===
pub const MAX_SEARCH_PLY: usize = 128;
pub const MAX_THREADS: usize = 64;
pub(crate) const MAX_ITER_DEPTH: u8 = 64;
pub(crate) const NNUE_PLY_PADDING: usize = 16;
pub(crate) const WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;
pub(crate) const TIME_CHECK_MASK: u64 = 2047;
pub(crate) const NODE_FLUSH_MASK: u64 = 1023;
pub(crate) const QSEARCH_MAX_PLY: usize = 32;
pub(crate) const CHECK_EXT_PLY_MARGIN: usize = 4;
pub(crate) const SE_MIN_DEPTH: u8 = 8;
pub(crate) const SE_DEPTH_MARGIN: u8 = 3;
pub(crate) const SE_BETA_MUL: i32 = 2;
pub(crate) const IIR_MIN_DEPTH: u8 = 4;
pub(crate) const RFP_MAX_DEPTH: u8 = 7;
pub(crate) const RFP_MARGIN: i32 = 85;
pub(crate) const RFP_IMPROVING_BONUS: i32 = 45;
pub(crate) const RAZOR_MAX_DEPTH: u8 = 2;
pub(crate) const RAZOR_MARGIN: i32 = 300;
pub(crate) const NMP_MIN_DEPTH: u8 = 3;
pub(crate) const NMP_DEEP_DEPTH: u8 = 6;
pub(crate) const NMP_DEEP_REDUCTION: u8 = 3;
pub(crate) const NMP_BASE_REDUCTION: u8 = 2;
pub(crate) const LMR_MIN_DEPTH: u8 = 3;
pub(crate) const LMR_MIN_MOVE_INDEX: usize = 3;
pub(crate) const LMR_BASE: f64 = 0.75;
pub(crate) const LMR_DIVISOR: f64 = 2.25;
pub(crate) const LMP_MAX_DEPTH: u8 = 6;
pub(crate) const LMP_QUIET_LIMITS: [[usize; 7]; 2] = [
    [0, 3, 6, 10, 15, 21, 28],
    [0, 5, 9, 15, 23, 33, 45],
];
pub(crate) const FP_MAX_DEPTH: u8 = 3;
pub(crate) const FP_MARGINS: [i32; 4] = [0, 180, 320, 480];
pub(crate) const FP_NOT_IMPROVING_PENALTY: i32 = 40;
pub(crate) const SEE_PRUNE_MAX_DEPTH: u8 = 8;
pub(crate) const SEE_QUIET_MARGIN: i32 = -20;
pub(crate) const SEE_CAPTURE_MARGIN: i32 = -90;
pub(crate) const QUIETS_TRIED_CAP: usize = 64;
pub(crate) const SMP_SKIP_MIN_DEPTH: u8 = 5;
pub(crate) const SMP_SKIP_MOD: usize = 4;
pub(crate) const ASP_MIN_DEPTH: u8 = 4;
pub(crate) const ASP_INITIAL_DELTA: i32 = 30;
pub(crate) const ASP_THREAD_MOD: i32 = 4;
pub(crate) const ASP_THREAD_STEP: i32 = 5;
pub(crate) const ASP_MAX_DELTA: i32 = 500;
pub(crate) const SOFT_LIMIT_STOP_PCT: u128 = 80;
pub(crate) const WINNING_MATE_STREAK_STOP: u8 = 3;

// === Move Ordering & SEE ===
pub const MVV_WEIGHT: [i32; 6] = [100, 300, 320, 500, 900, 1000];
pub const SEE_VALUE: [i32; 6] = [100, 300, 320, 500, 900, 20_000];
pub(crate) const MVV_VICTIM_MULT: i32 = 10;
pub(crate) const MVV_PROMO_BONUS: i32 = 500;
pub(crate) const TT_MOVE_SCORE: i32 = 1_000_000;
// Capture scoring: MVV-LVA (<= 9500) * 4 <= 38000, cap_hist in [-16384, 16384].
// Good captures land in [~187k, ~254k] (below TT 1M, above killer/quiet-promo <= 60.9k);
// bad captures land in [~-212k, ~-145k] (below all quiet moves: main+cont1+cont2 >= -49152).
// Thus good captures are always > 0 and bad captures are always < 0.
pub(crate) const GOOD_CAPTURE_BASE: i32 = 200_000;
pub(crate) const BAD_CAPTURE_BASE: i32 = -200_000;
pub(crate) const QSEARCH_CAPTURE_BASE: i32 = 100_000; // qsearch ordering unchanged vs v0.8.4
pub(crate) const CAPTURE_MVV_SCALE: i32 = 4;
pub(crate) const CAPTURES_TRIED_CAP: usize = 32;
pub(crate) const QSEARCH_QUEEN_PROMO_SCORE: i32 = 108_500;
pub(crate) const QUIET_PROMO_BASE: i32 = 60_000;
pub(crate) const KILLER_1_SCORE: i32 = 50_000;
pub(crate) const KILLER_2_SCORE: i32 = 49_000;
pub const MAX_HISTORY: i32 = 16_384;
pub(crate) const HISTORY_BONUS_MULT: i32 = 16;
pub(crate) const HISTORY_BONUS_MAX: i32 = 1_600;
pub const CORR_HIST_SIZE: usize = 16_384;
pub const CORR_HIST_MASK: usize = CORR_HIST_SIZE - 1;
pub const CORR_HIST_GRAIN: i32 = 256;
pub const CORR_HIST_MAX: i32 = 16_384;

// === Time Management ===
pub const DEFAULT_MOVE_OVERHEAD_MS: u64 = 80;
pub const MAX_MOVE_OVERHEAD_MS: u64 = 1000;
pub(crate) const MOVETIME_OVERHEAD_MS: u64 = 10;
pub(crate) const INC_MOVES_DIVISOR: u64 = 28;
pub(crate) const NO_INC_MOVES_DIVISOR: u64 = 42;
pub(crate) const INC_WEIGHT_NUM: u64 = 3;
pub(crate) const INC_WEIGHT_DEN: u64 = 4;
pub(crate) const LOW_TIME_THRESHOLD_MS: u64 = 10_000;
pub(crate) const LOW_TIME_HARD_DIV: u64 = 6;
pub(crate) const NORMAL_TIME_HARD_DIV: u64 = 5;
pub(crate) const HARD_LIMIT_MULT: u64 = 3;
pub(crate) const SOFT_LIMIT_PCT: u64 = 70;
pub(crate) const SCORE_DROP_PANIC_CP: i32 = 45;
pub(crate) const SCORE_DROP_EXT_NUM: u128 = 18;
pub(crate) const SCORE_DROP_EXT_DEN: u128 = 10;
pub(crate) const STABILITY_MIN_DEPTH: u8 = 7;
pub(crate) const STABILITY_MIN_COUNT: u8 = 5;
pub(crate) const STABILITY_SCALE_PCT: u128 = 80;
pub(crate) const NODE_TM_MIN_DEPTH: u8 = 5;
pub(crate) const NODE_TM_BASE: f64 = 1.50;
pub(crate) const NODE_TM_MULT: f64 = 1.35;
pub(crate) const NODE_TM_MIN_SCALE: f64 = 0.55;
pub(crate) const NODE_TM_MAX_SCALE: f64 = 1.85;

// === Transposition Table ===
pub const INF: i32 = 32_000;
pub(crate) const SCORE_NONE: i32 = INF + 1;
pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = 29_000;
pub const DEFAULT_TT_MB: usize = 64;
pub(crate) const MIN_TT_MB: usize = 1;
pub(crate) const MAX_TT_MB: usize = 4096;
pub(crate) const TT_BUCKET_SLOTS: usize = 4;
pub(crate) const TT_GEN_MASK: u8 = 0x3F;
pub(crate) const TT_SAME_KEY_DEPTH_MARGIN: u8 = 4;
pub(crate) const TT_AGE_WEIGHT: i32 = 8;
