//! Lockless 4-slot cache-line-aligned transposition table with generation aging.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::params::{
    MAX_TT_MB, MIN_TT_MB, TT_AGE_WEIGHT, TT_BUCKET_SLOTS, TT_GEN_MASK,
    TT_SAME_KEY_DEPTH_MARGIN,
};
pub use crate::params::{DEFAULT_TT_MB, INF, MATE_SCORE, MATE_THRESHOLD};
use crate::types::Move;

const HASHFULL_SAMPLE_BUCKETS: usize = 250;
pub const TT_EVAL_NONE: i16 = i16::MIN;

#[inline]
fn raw_eval_to_tt(raw_eval: Option<i32>) -> i16 {
    match raw_eval {
        Some(e) => e.clamp(-INF, INF) as i16,
        None => TT_EVAL_NONE,
    }
}

#[inline]
fn raw_eval_from_tt(eval: i16) -> Option<i32> {
    if eval == TT_EVAL_NONE {
        None
    } else {
        Some(eval as i32)
    }
}

/// Normalizes a search score for TT storage (converting root-relative mate scores to ply-independent).
#[inline]
fn score_to_tt(score: i32, ply: usize) -> i16 {
    if score >= MATE_THRESHOLD {
        (score + ply as i32) as i16
    } else if score <= -MATE_THRESHOLD {
        (score - ply as i32) as i16
    } else {
        score.clamp(-INF, INF) as i16
    }
}

/// Restores a ply-independent TT score back to a root-relative search score.
#[inline]
fn score_from_tt(score: i16, ply: usize) -> i32 {
    let s = score as i32;
    if s >= MATE_THRESHOLD {
        s - ply as i32
    } else if s <= -MATE_THRESHOLD {
        s + ply as i32
    } else {
        s
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TTFlag {
    None = 0,
    Exact = 1,
    Alpha = 2,
    Beta = 3,
}

impl TTFlag {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => TTFlag::Exact,
            2 => TTFlag::Alpha,
            3 => TTFlag::Beta,
            _ => TTFlag::None,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct TTHit {
    pub hit: bool,
    pub mv: Move,
    pub score: i32,
    pub raw_eval: Option<i32>,
    pub depth: u8,
    pub flag: TTFlag,
    pub cutoff_score: Option<i32>,
}

/// Packs 64 bits of TT entry payload into `data: u64`:
/// `[0..16] move | [16..32] score | [32..40] depth | [40..42] flag | [42..48] gen | [48..64] static_eval`.
#[inline]
fn pack_data(
    best_move: Move,
    score: i16,
    depth: u8,
    flag: TTFlag,
    generation: u8,
    static_eval: i16,
) -> u64 {
    (best_move.raw() as u64)
        | (((score as u16) as u64) << 16)
        | ((depth as u64) << 32)
        | (((flag as u8 as u64) & 0x03) << 40)
        | (((generation & TT_GEN_MASK) as u64) << 42)
        | (((static_eval as u16) as u64) << 48)
}

#[inline]
fn unpack_data(data: u64) -> (Move, i16, u8, TTFlag, u8, i16) {
    let best_move = Move::from_raw((data & 0xFFFF) as u16);
    let score = ((data >> 16) & 0xFFFF) as u16 as i16;
    let depth = ((data >> 32) & 0xFF) as u8;
    let flag = TTFlag::from_u8(((data >> 40) & 0x03) as u8);
    let generation = ((data >> 42) & (TT_GEN_MASK as u64)) as u8;
    let static_eval = ((data >> 48) & 0xFFFF) as u16 as i16;
    (best_move, score, depth, flag, generation, static_eval)
}

#[derive(Default)]
struct TTSlot {
    key: AtomicU64,
    data: AtomicU64,
}

/// Four-slot TT bucket aligned to a single 64-byte CPU cache line.
#[repr(align(64))]
#[derive(Default)]
struct TTBucket {
    slots: [TTSlot; TT_BUCKET_SLOTS],
}

pub struct TranspositionTable {
    buckets: Vec<TTBucket>,
    mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    #[inline]
    fn bucket_count_for_mb(mb: usize) -> usize {
        let bytes = mb.clamp(MIN_TT_MB, MAX_TT_MB) * 1024 * 1024;
        let max_buckets = (bytes / std::mem::size_of::<TTBucket>()).max(1);
        1usize << (usize::BITS - 1 - max_buckets.leading_zeros())
    }

    pub fn new(mb: usize) -> Self {
        let bucket_count = Self::bucket_count_for_mb(mb);
        let mut buckets = Vec::with_capacity(bucket_count);
        buckets.resize_with(bucket_count, TTBucket::default);
        Self {
            buckets,
            mask: bucket_count - 1,
            generation: AtomicU8::new(0),
        }
    }

    pub fn resize(&mut self, mb: usize) {
        let bucket_count = Self::bucket_count_for_mb(mb);
        self.buckets.clear();
        self.buckets.resize_with(bucket_count, TTBucket::default);
        self.mask = bucket_count - 1;
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for bucket in &self.buckets {
            for slot in &bucket.slots {
                slot.key.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    /// Advances the 6-bit search generation counter at the start of each root search.
    #[inline]
    pub fn new_search(&self) {
        let prev = self.generation.load(Ordering::Relaxed);
        self.generation
            .store(prev.wrapping_add(1) & TT_GEN_MASK, Ordering::Relaxed);
    }

    /// Scans all 4 slots in the target bucket and verifies lockless `key ^ data == hash`.
    #[inline]
    pub fn probe_entry(
        &self,
        hash: u64,
        depth: u8,
        alpha: i32,
        beta: i32,
        ply: usize,
    ) -> TTHit {
        let idx = (hash as usize) & self.mask;
        let bucket = &self.buckets[idx];

        for slot in &bucket.slots {
            let loaded_data = slot.data.load(Ordering::Relaxed);
            if loaded_data == 0 {
                continue;
            }
            let loaded_key = slot.key.load(Ordering::Relaxed);
            if (loaded_key ^ loaded_data) != hash {
                continue;
            }

            let (mv, raw_score, entry_depth, flag, _slot_gen, packed_eval) =
                unpack_data(loaded_data);
            if flag == TTFlag::None {
                continue;
            }

            let score = score_from_tt(raw_score, ply);
            let cutoff_score = if entry_depth >= depth {
                match flag {
                    TTFlag::Exact => Some(score),
                    TTFlag::Beta if score >= beta => Some(score),
                    TTFlag::Alpha if score <= alpha => Some(score),
                    _ => None,
                }
            } else {
                None
            };

            return TTHit {
                hit: true,
                mv,
                score,
                raw_eval: raw_eval_from_tt(packed_eval),
                depth: entry_depth,
                flag,
                cutoff_score,
            };
        }

        TTHit {
            hit: false,
            mv: Move::NULL,
            score: 0,
            raw_eval: None,
            depth: 0,
            flag: TTFlag::None,
            cutoff_score: None,
        }
    }

    #[inline]
    pub fn probe(
        &self,
        hash: u64,
        depth: u8,
        alpha: i32,
        beta: i32,
        ply: usize,
    ) -> (Option<i32>, Move) {
        let hit = self.probe_entry(hash, depth, alpha, beta, ply);
        (hit.cutoff_score, hit.mv)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &self,
        hash: u64,
        depth: u8,
        score: i32,
        flag: TTFlag,
        best_move: Move,
        raw_eval: Option<i32>,
        ply: usize,
    ) {
        let curr_gen = self.generation.load(Ordering::Relaxed) & TT_GEN_MASK;
        let eval_i16 = raw_eval_to_tt(raw_eval);
        let idx = (hash as usize) & self.mask;
        let bucket = &self.buckets[idx];

        let mut empty_idx: Option<usize> = None;
        let mut replace_idx: usize = 0;
        let mut lowest_replace_score: i32 = i32::MAX;

        for (i, slot) in bucket.slots.iter().enumerate() {
            let loaded_data = slot.data.load(Ordering::Relaxed);
            if loaded_data == 0 {
                if empty_idx.is_none() {
                    empty_idx = Some(i);
                }
                continue;
            }

            let loaded_key = slot.key.load(Ordering::Relaxed);
            let (old_move, _, old_depth, old_flag, slot_gen, old_eval) = unpack_data(loaded_data);

            if (loaded_key ^ loaded_data) == hash {
                let should_overwrite = flag == TTFlag::Exact
                    || slot_gen != curr_gen
                    || depth.saturating_add(TT_SAME_KEY_DEPTH_MARGIN) >= old_depth;
                if !should_overwrite {
                    return;
                }
                let final_move = if best_move == Move::NULL {
                    old_move
                } else {
                    best_move
                };
                let final_eval = if eval_i16 == TT_EVAL_NONE {
                    old_eval
                } else {
                    eval_i16
                };
                let norm_score = score_to_tt(score, ply);
                let new_data = pack_data(final_move, norm_score, depth, flag, curr_gen, final_eval);
                slot.key.store(hash ^ new_data, Ordering::Relaxed);
                slot.data.store(new_data, Ordering::Relaxed);
                return;
            }

            if old_flag == TTFlag::None && empty_idx.is_none() {
                empty_idx = Some(i);
                continue;
            }

            let age_diff = curr_gen.wrapping_sub(slot_gen) & TT_GEN_MASK;
            let replace_score = (old_depth as i32) - TT_AGE_WEIGHT * (age_diff as i32);
            if replace_score < lowest_replace_score {
                lowest_replace_score = replace_score;
                replace_idx = i;
            }
        }

        let target_idx = empty_idx.unwrap_or(replace_idx);
        let target_slot = &bucket.slots[target_idx];
        let norm_score = score_to_tt(score, ply);
        let new_data = pack_data(best_move, norm_score, depth, flag, curr_gen, eval_i16);
        target_slot.key.store(hash ^ new_data, Ordering::Relaxed);
        target_slot.data.store(new_data, Ordering::Relaxed);
    }

    /// Returns current-generation TT occupancy in per mille (`0..=1000`).
    pub fn hashfull(&self) -> usize {
        let sample_buckets = HASHFULL_SAMPLE_BUCKETS.min(self.buckets.len());
        if sample_buckets == 0 {
            return 0;
        }
        let curr_gen = self.generation.load(Ordering::Relaxed) & TT_GEN_MASK;
        let mut occupied = 0usize;
        for bucket in &self.buckets[..sample_buckets] {
            for slot in &bucket.slots {
                let data = slot.data.load(Ordering::Relaxed);
                if data != 0 {
                    let (_, _, _, flag, slot_gen, _) = unpack_data(data);
                    if flag != TTFlag::None && slot_gen == curr_gen {
                        occupied += 1;
                    }
                }
            }
        }
        (occupied * 1000) / (sample_buckets * TT_BUCKET_SLOTS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{D2, D4, E2, E4, G1, F3, B1, C3, MOVE_DOUBLE_PAWN_PUSH, MOVE_QUIET};

    #[test]
    fn tt_bucket_layout_is_64_byte_cache_line() {
        assert_eq!(std::mem::size_of::<TTSlot>(), 16);
        assert_eq!(std::mem::size_of::<TTBucket>(), 64);
        assert_eq!(std::mem::align_of::<TTBucket>(), 64);
    }

    #[test]
    fn tt_store_probe_and_mate_normalization() {
        let tt = TranspositionTable::new(1);
        let key: u64 = 0x1234_5678_9ABC_DEF0;
        let mv = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);

        let raw_mate = MATE_SCORE - 4;
        tt.store(key, 6, raw_mate, TTFlag::Exact, mv, Some(123), 4);

        let (hit, best) = tt.probe(key, 5, -INF, INF, 2);
        assert_eq!(hit, Some(MATE_SCORE - 2));
        assert_eq!(best, mv);

        let col_key: u64 = 0xCAFE_BABE_1234_5678;
        tt.store(col_key, 3, 42, TTFlag::Beta, Move::NULL, None, 0);
        let (col_hit, _) = tt.probe(col_key, 3, -INF, 30, 0);
        assert_eq!(col_hit, Some(42));

        tt.new_search();
        tt.store(key, 1, 77, TTFlag::Beta, Move::NULL, Some(-45), 0);
        let (gen_hit, gen_mv) = tt.probe(key, 1, -INF, 50, 0);
        assert_eq!(gen_hit, Some(77));
        assert_eq!(gen_mv, mv);
    }

    #[test]
    fn tt_stores_and_restores_raw_eval_and_sentinel() {
        let tt = TranspositionTable::new(1);
        let k_pos = 0x1111_2222_3333_4444u64;
        let k_neg = 0x5555_6666_7777_8888u64;
        let k_none = 0x9999_AAAA_BBBB_CCCCu64;
        let mv = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);

        tt.store(k_pos, 5, 250, TTFlag::Exact, mv, Some(312), 0);
        tt.store(k_neg, 5, -180, TTFlag::Alpha, mv, Some(-1540), 0);
        tt.store(k_none, 5, 0, TTFlag::Beta, mv, None, 0);

        assert_eq!(tt.probe_entry(k_pos, 5, -INF, INF, 0).raw_eval, Some(312));
        assert_eq!(tt.probe_entry(k_neg, 5, -INF, INF, 0).raw_eval, Some(-1540));
        assert_eq!(tt.probe_entry(k_none, 5, -INF, INF, 0).raw_eval, None);

        // Overwriting same key with raw_eval = None preserves previous valid raw_eval.
        tt.store(k_pos, 6, 260, TTFlag::Beta, Move::NULL, None, 0);
        let updated = tt.probe_entry(k_pos, 0, -INF, INF, 0);
        assert_eq!(updated.raw_eval, Some(312));
        assert_eq!(updated.mv, mv);
    }

    #[test]
    fn tt_four_way_coexistence_and_eviction_by_depth_and_age() {
        let tt = TranspositionTable::new(1);
        // Bucket mask for 1 MiB (16384 buckets) is 0x3FFF; stride by 1 << 20 hits the same bucket.
        let base: u64 = 42;
        let k0 = base;
        let k1 = base | (1 << 20);
        let k2 = base | (2 << 20);
        let k3 = base | (3 << 20);
        let k4 = base | (4 << 20);
        let k5 = base | (5 << 20);

        let m0 = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);
        let m1 = Move::new(D2, D4, MOVE_DOUBLE_PAWN_PUSH);
        let m2 = Move::new(G1, F3, MOVE_QUIET);
        let m3 = Move::new(B1, C3, MOVE_QUIET);

        tt.store(k0, 10, 100, TTFlag::Exact, m0, Some(10), 0);
        tt.store(k1, 6, 60, TTFlag::Beta, m1, Some(20), 0);
        tt.store(k2, 8, 80, TTFlag::Alpha, m2, Some(30), 0);
        tt.store(k3, 12, 120, TTFlag::Exact, m3, Some(40), 0);

        assert!(tt.probe_entry(k0, 10, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k1, 6, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k2, 8, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k3, 12, -INF, INF, 0).hit);

        // Fifth key into same bucket evicts lowest replace_score (k1 at depth 6).
        tt.store(k4, 4, 40, TTFlag::Beta, Move::NULL, None, 0);
        assert!(!tt.probe_entry(k1, 0, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k0, 10, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k2, 8, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k3, 12, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k4, 4, -INF, INF, 0).hit);

        // Advance generation twice: old k4 has replace_score = 4 - 8*2 = -12, oldest shallowest.
        tt.new_search();
        tt.new_search();
        tt.store(k5, 2, 20, TTFlag::Beta, Move::NULL, None, 0);
        assert!(!tt.probe_entry(k4, 0, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k5, 2, -INF, INF, 0).hit);
        assert!(tt.probe_entry(k0, 10, -INF, INF, 0).hit);
    }

    #[test]
    fn tt_same_key_preserves_move_on_null_and_respects_depth_guard() {
        let tt = TranspositionTable::new(1);
        let key: u64 = 0; // Bucket 0 (within hashfull sample window)
        let mv = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);

        tt.store(key, 10, 150, TTFlag::Beta, mv, Some(80), 0);
        assert!(tt.hashfull() > 0);

        // Shallower non-Exact write in same gen within margin (< old_depth - 4) is ignored.
        tt.store(key, 5, 99, TTFlag::Alpha, Move::NULL, Some(50), 0);
        let hit1 = tt.probe_entry(key, 0, -INF, INF, 0);
        assert_eq!(hit1.depth, 10);
        assert_eq!(hit1.score, 150);
        assert_eq!(hit1.flag, TTFlag::Beta);
        assert_eq!(hit1.mv, mv);

        // Within depth + 4 >= old_depth (6 + 4 >= 10) overwrites value while keeping previous move.
        tt.store(key, 6, 200, TTFlag::Beta, Move::NULL, Some(90), 0);
        let hit2 = tt.probe_entry(key, 0, -INF, INF, 0);
        assert_eq!(hit2.depth, 6);
        assert_eq!(hit2.score, 200);
        assert_eq!(hit2.raw_eval, Some(90));
        assert_eq!(hit2.mv, mv);

        tt.clear();
        assert_eq!(tt.hashfull(), 0);
    }

    #[test]
    fn concurrent_lockless_tt_stress() {
        use std::sync::Arc;
        use std::thread;

        let tt = Arc::new(TranspositionTable::new(2));
        let mut handles = Vec::new();

        for tid in 0..4u64 {
            let tt_ref = Arc::clone(&tt);
            handles.push(thread::spawn(move || {
                let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (tid + 1);
                for iter in 0..20_000u64 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;

                    let key = state;
                    let score = ((iter % 500) as i32) - 250;
                    let depth = (iter % 16) as u8;
                    let mv = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);

                    tt_ref.store(key, depth, score, TTFlag::Exact, mv, Some(score), 1);
                    let hit = tt_ref.probe_entry(key, depth, -INF, INF, 1);
                    if hit.hit {
                        assert_ne!(hit.flag, TTFlag::None);
                    }
                }
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked");
        }
    }
}
