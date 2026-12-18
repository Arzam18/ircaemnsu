//! Lockless, thread-safe Zobrist Transposition Table using `AtomicU64`
//! Hyatt XOR key verification (`key ^ data`) with configurable MB sizing.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use crate::params::{
    MIN_TT_ENTRIES, MAX_TT_MB, MIN_TT_MB, TT_COLLISION_DEPTH_MARGIN, TT_EXACT_DEPTH_MARGIN,
};
pub use crate::params::{DEFAULT_TT_MB, INF, MATE_SCORE, MATE_THRESHOLD};
use crate::types::Move;

#[inline(always)]
pub fn score_to_tt(score: i32, ply: usize) -> i16 {
    if score >= MATE_THRESHOLD {
        (score + ply as i32) as i16
    } else if score <= -MATE_THRESHOLD {
        (score - ply as i32) as i16
    } else {
        score as i16
    }
}

#[inline(always)]
pub fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD {
        score - ply as i32
    } else if score <= -MATE_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}

#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum TTFlag {
    #[default]
    None = 0,
    Exact = 1,
    Alpha = 2,
    Beta = 3,
}

impl TTFlag {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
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
    pub cutoff_score: Option<i32>,
    pub mv: Move,
    pub score: i32,
    pub depth: u8,
    pub flag: TTFlag,
    pub hit: bool,
}

#[derive(Default)]
struct AtomicTTEntry {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

#[inline(always)]
fn pack_data(best_move: Move, score: i16, depth: u8, flag: TTFlag, generation: u8) -> u64 {
    (best_move.raw() as u64)
        | (((score as u16) as u64) << 16)
        | ((depth as u64) << 32)
        | (((flag as u8) as u64) << 40)
        | ((generation as u64) << 48)
}

#[inline(always)]
fn unpack_data(data: u64) -> (Move, i16, u8, TTFlag, u8) {
    let mv = Move::from_raw((data & 0xFFFF) as u16);
    let score = ((data >> 16) & 0xFFFF) as u16 as i16;
    let depth = ((data >> 32) & 0xFF) as u8;
    let flag = TTFlag::from_u8(((data >> 40) & 0xFF) as u8);
    let generation = ((data >> 48) & 0xFF) as u8;
    (mv, score, depth, flag, generation)
}

pub struct TranspositionTable {
    entries: Vec<AtomicTTEntry>,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let count = Self::calc_entry_count(mb);
        let mut entries = Vec::with_capacity(count);
        entries.resize_with(count, AtomicTTEntry::default);
        Self {
            entries,
            generation: AtomicU8::new(0),
        }
    }

    fn calc_entry_count(mb: usize) -> usize {
        let clamped_mb = mb.clamp(MIN_TT_MB, MAX_TT_MB);
        let bytes = clamped_mb * 1024 * 1024;
        (bytes / std::mem::size_of::<AtomicTTEntry>()).max(MIN_TT_ENTRIES)
    }

    pub fn resize(&mut self, mb: usize) {
        let count = Self::calc_entry_count(mb);
        self.entries.clear();
        self.entries.resize_with(count, AtomicTTEntry::default);
        self.generation.store(0, Ordering::Relaxed);
    }

    pub fn clear(&self) {
        for slot in &self.entries {
            slot.key_xor_data.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn bump_generation(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        (((key as u128) * (self.entries.len() as u128)) >> 64) as usize
    }

    #[inline(always)]
    pub fn probe_entry(
        &self,
        key: u64,
        depth: u8,
        alpha: i32,
        beta: i32,
        ply: usize,
    ) -> TTHit {
        let idx = self.index(key);
        let slot = &self.entries[idx];
        let data = slot.data.load(Ordering::Relaxed);
        if data == 0 {
            return TTHit {
                cutoff_score: None,
                mv: Move::NULL,
                score: 0,
                depth: 0,
                flag: TTFlag::None,
                hit: false,
            };
        }
        let kx = slot.key_xor_data.load(Ordering::Relaxed);
        if (kx ^ data) != key {
            return TTHit {
                cutoff_score: None,
                mv: Move::NULL,
                score: 0,
                depth: 0,
                flag: TTFlag::None,
                hit: false,
            };
        }

        let (best_move, raw_score, entry_depth, flag, _) = unpack_data(data);
        if flag == TTFlag::None {
            return TTHit {
                cutoff_score: None,
                mv: Move::NULL,
                score: 0,
                depth: 0,
                flag: TTFlag::None,
                hit: false,
            };
        }

        let score = score_from_tt(raw_score as i32, ply);
        let cutoff_score = if entry_depth >= depth {
            match flag {
                TTFlag::Exact => Some(score),
                TTFlag::Alpha if score <= alpha => Some(alpha),
                TTFlag::Beta if score >= beta => Some(beta),
                _ => None,
            }
        } else {
            None
        };

        TTHit {
            cutoff_score,
            mv: best_move,
            score,
            depth: entry_depth,
            flag,
            hit: true,
        }
    }

    #[inline(always)]
    pub fn probe(&self, key: u64, depth: u8, alpha: i32, beta: i32, ply: usize) -> (Option<i32>, Move) {
        let h = self.probe_entry(key, depth, alpha, beta, ply);
        (h.cutoff_score, h.mv)
    }

    #[inline(always)]
    pub fn store(
        &self,
        key: u64,
        depth: u8,
        score: i32,
        flag: TTFlag,
        best_move: Move,
        ply: usize,
    ) {
        let idx = self.index(key);
        let slot = &self.entries[idx];

        let old_data = slot.data.load(Ordering::Relaxed);
        let old_kx = slot.key_xor_data.load(Ordering::Relaxed);
        let old_key = old_kx ^ old_data;
        let (old_move, _, old_depth, old_flag, old_gen) = unpack_data(old_data);
        let cur_gen = self.generation.load(Ordering::Relaxed);

        let preserved_move =
            if best_move == Move::NULL && old_data != 0 && old_flag != TTFlag::None && old_key == key
            {
                old_move
            } else {
                best_move
            };

        let should_replace = old_data == 0
            || old_flag == TTFlag::None
            || old_gen != cur_gen
            || depth >= old_depth
            || (depth > 0 && old_key != key && depth.saturating_add(TT_COLLISION_DEPTH_MARGIN) >= old_depth)
            || (flag == TTFlag::Exact
                && old_flag != TTFlag::Exact
                && depth.saturating_add(TT_EXACT_DEPTH_MARGIN) >= old_depth);

        if should_replace {
            let adj_score = score_to_tt(score, ply);
            let new_data = pack_data(preserved_move, adj_score, depth, flag, cur_gen);
            slot.key_xor_data.store(key ^ new_data, Ordering::Relaxed);
            slot.data.store(new_data, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{E2, E4, MOVE_DOUBLE_PAWN_PUSH};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn tt_store_probe_and_mate_normalization() {
        let tt = TranspositionTable::new(1);
        let mv = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);
        let key = 0x1234_5678_9ABC_DEF0;

        // Mate in 3 from ply 4 => score = MATE_SCORE - 4
        let raw_mate = MATE_SCORE - 4;
        tt.store(key, 6, raw_mate, TTFlag::Exact, mv, 4);

        // Probing same position at ply 2 should yield MATE_SCORE - 2
        let (hit, best) = tt.probe(key, 5, -INF, INF, 2);
        assert_eq!(best, mv);
        assert_eq!(hit, Some(MATE_SCORE - 2));

        // Same generation: shallow non-Exact entry must not overwrite deep entry (even on collision)
        tt.store(key ^ 0x1000, 1, 10, TTFlag::Alpha, Move::NULL, 0);
        let (hit_after, best_after) = tt.probe(key, 5, -INF, INF, 2);
        assert_eq!(best_after, mv);
        assert_eq!(hit_after, Some(MATE_SCORE - 2));

        // Same generation collision within 3 plies (depth > 0 and depth + 3 >= old_depth) CAN reclaim slot
        let col_key = key ^ 0x1000;
        tt.store(col_key, 3, 42, TTFlag::Beta, Move::NULL, 0);
        let (col_hit, _) = tt.probe(col_key, 3, -INF, 30, 0);
        assert_eq!(col_hit, Some(30));

        // Colliding depth=0 QSearch store must NOT overwrite same-generation depth=3 entry
        tt.store(key ^ 0x2000, 0, 5, TTFlag::Beta, Move::NULL, 0);
        let (col_hit_after_qs, _) = tt.probe(col_key, 3, -INF, 30, 0);
        assert_eq!(col_hit_after_qs, Some(30));

        // After bump_generation, new search entries can replace old generation entries
        tt.bump_generation();
        tt.store(key, 1, 77, TTFlag::Beta, Move::NULL, 0);
        let (gen_hit, _) = tt.probe(key, 1, -INF, 50, 0);
        assert_eq!(gen_hit, Some(50));
    }

    #[test]
    fn concurrent_lockless_tt_stress() {
        let tt = Arc::new(TranspositionTable::new(1));
        let mv = Move::new(E2, E4, MOVE_DOUBLE_PAWN_PUSH);

        thread::scope(|s| {
            for tid in 0..4u64 {
                let tt_ref = Arc::clone(&tt);
                s.spawn(move || {
                    for iter in 0..25_000u64 {
                        let key = 0x9E37_79B9_7F4A_7C15u64
                            .wrapping_mul((iter & 63) + 1)
                            ^ (tid << 56);
                        tt_ref.store(key, 5, 42, TTFlag::Exact, mv, 0);
                        let _ = tt_ref.probe(key, 5, -INF, INF, 0);
                    }
                });
            }
        });
    }
}
