//! Runtime-loaded `(768 x 8 king buckets, horizontally mirrored -> 512)x2 -> 1x8` SCReLU NNUE
//! (Bullet binary contract `ircaemnsu_v010_1024_kb10_b8.bin`) with 8 material-count output
//! buckets, per-perspective lazy accumulator materialization and Finny (accumulator cache) tables
//! for king bucket / mirror transitions.
//!
//! Weight loading: the network is looked up at run time (`ANTIGRAVITY_NNUE_PATH`, the executable
//! directory, the working directory, then the crate root). If no valid file is found the engine
//! prints a warning to stderr and falls back to an all-zero network instead of panicking.

use std::path::PathBuf;
use std::sync::OnceLock;

use crate::bitboard::pop_lsb;
use crate::board::Board;
use crate::types::{Bitboard, Color};

pub const FEATURES_PER_BUCKET: usize = 768;
pub const NUM_INPUT_BUCKETS: usize = 10;
pub const NUM_FEATURES: usize = FEATURES_PER_BUCKET * NUM_INPUT_BUCKETS; // 7680
pub const HIDDEN_SIZE: usize = 1024;
pub const NUM_OUTPUT_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;

pub const NET_FILE_NAME: &str = "ircaemnsu_v010_1024_kb10_b8.bin";

/// Raw weight payload: `l0w + l0b + l1w + l1b` (little-endian `i16`, headerless).
const WEIGHT_BYTES: usize = (NUM_FEATURES * HIDDEN_SIZE
    + HIDDEN_SIZE
    + NUM_OUTPUT_BUCKETS * HIDDEN_SIZE * 2
    + NUM_OUTPUT_BUCKETS)
    * 2; // 6,308,880 bytes

/// King-square -> input bucket (`ChessBucketsMirrored`, indexed by `4 * rank + (file & 3)`).
pub const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

const MAX_NNUE_EVAL: i32 = 28_000;

#[repr(C, align(64))]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct AccVec(pub [i16; HIDDEN_SIZE]);

impl AccVec {
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self([0; HIDDEN_SIZE])
    }
}

#[repr(C, align(64))]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Accumulator {
    pub white: AccVec,
    pub black: AccVec,
}

impl Accumulator {
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self {
            white: AccVec::zeroed(),
            black: AccVec::zeroed(),
        }
    }

    #[inline(always)]
    pub fn side(&self, persp: usize) -> &AccVec {
        if persp == 0 {
            &self.white
        } else {
            &self.black
        }
    }

    #[inline(always)]
    pub fn side_mut(&mut self, persp: usize) -> &mut AccVec {
        if persp == 0 {
            &mut self.white
        } else {
            &mut self.black
        }
    }

    /// Full from-scratch refresh of both perspectives (king buckets derived from `pieces`).
    pub fn from_pieces(pieces: &[Bitboard; 12]) -> Self {
        let net = network();
        let keys = king_keys(pieces);
        let mut acc = Self::zeroed();
        for (persp, &key) in keys.iter().enumerate() {
            let (bucket, mirror) = decode_key(key);
            let dst = acc.side_mut(persp);
            *dst = net.ft_biases;
            for (piece, &bb_init) in pieces.iter().enumerate() {
                let mut bb = bb_init;
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    add_row(
                        &mut dst.0,
                        &net.ft_weights[feature_index(persp, bucket, mirror, piece, sq)].0,
                    );
                }
            }
        }
        acc
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub enum DirtyPiece {
    #[default]
    None,
    Add1Sub1 {
        add1: (u8, u8),
        sub1: (u8, u8),
    },
    Add1Sub2 {
        add1: (u8, u8),
        sub1: (u8, u8),
        sub2: (u8, u8),
    },
    Add2Sub2 {
        add1: (u8, u8),
        sub1: (u8, u8),
        add2: (u8, u8),
        sub2: (u8, u8),
    },
}

/// Per-ply accumulator metadata.
/// `computed[persp]` tracks each perspective independently; `keys[persp]` is
/// `bucket * 2 + mirror` of that perspective's king after the move leading to this ply.
#[derive(Copy, Clone, Debug, Default)]
pub struct AccMeta {
    pub dirty: DirtyPiece,
    pub computed: [bool; 2],
    pub keys: [u8; 2],
}

// ---------------------------------------------------------------------------------------------
// King buckets, mirroring and feature indexing
// ---------------------------------------------------------------------------------------------

/// `ksq` is the king square in the perspective's own frame (Black: `black_king_sq ^ 56`).
#[inline(always)]
const fn king_key_from_sq(ksq: usize) -> u8 {
    let mirror = (ksq & 4) != 0;
    let m_ksq = if mirror { ksq ^ 7 } else { ksq };
    let bucket = BUCKET_LAYOUT[4 * (m_ksq >> 3) + (m_ksq & 3)];
    ((bucket << 1) | (mirror as usize)) as u8
}

#[inline(always)]
pub const fn decode_key(key: u8) -> (usize, usize) {
    ((key >> 1) as usize, (key & 1) as usize)
}

/// `[white_key, black_key]` from the king bitboards (`pieces[5]` / `pieces[11]`).
#[inline(always)]
pub fn king_keys(pieces: &[Bitboard; 12]) -> [u8; 2] {
    let w = pieces[5];
    let b = pieces[11];
    let wsq = if w == 0 { 0 } else { w.trailing_zeros() as usize };
    let bsq = (if b == 0 { 0 } else { b.trailing_zeros() as usize }) ^ 56;
    [king_key_from_sq(wsq), king_key_from_sq(bsq)]
}

/// `piece`: 0..6 white P,N,B,R,Q,K, 6..12 black. `persp`: 0 = White, 1 = Black.
#[inline(always)]
pub const fn feature_index(
    persp: usize,
    bucket: usize,
    mirror: usize,
    piece: usize,
    sq: usize,
) -> usize {
    let piece_color = piece / 6;
    let piece_type = piece % 6;
    let color_offset = if piece_color == persp { 0 } else { 384 };
    let mut s = if persp == 0 { sq } else { sq ^ 56 };
    if mirror == 1 {
        s ^= 7;
    }
    bucket * FEATURES_PER_BUCKET + color_offset + piece_type * 64 + s
}

// ---------------------------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------------------------

pub struct Network {
    pub ft_weights: Box<[AccVec; NUM_FEATURES]>,
    pub ft_biases: AccVec,
    pub out_weights_stm: [AccVec; NUM_OUTPUT_BUCKETS],
    pub out_weights_nstm: [AccVec; NUM_OUTPUT_BUCKETS],
    pub out_biases: [i16; NUM_OUTPUT_BUCKETS],
    /// `true` when loaded from a real weight file (tests gate strength assertions on this).
    #[cfg_attr(not(test), allow(dead_code))]
    pub trained: bool,
}

impl Network {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < WEIGHT_BYTES {
            return None;
        }
        let mut vals = bytes[..WEIGHT_BYTES]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c));
        let mut next = || vals.next().unwrap_or(0);

        let mut ft_vec = vec![AccVec::zeroed(); NUM_FEATURES];
        for row in ft_vec.iter_mut() {
            for v in row.0.iter_mut() {
                *v = next();
            }
        }
        let ft_weights: Box<[AccVec; NUM_FEATURES]> = ft_vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());

        let mut ft_biases = AccVec::zeroed();
        for v in ft_biases.0.iter_mut() {
            *v = next();
        }

        let mut out_weights_stm = [AccVec::zeroed(); NUM_OUTPUT_BUCKETS];
        let mut out_weights_nstm = [AccVec::zeroed(); NUM_OUTPUT_BUCKETS];
        for (ws, wn) in out_weights_stm.iter_mut().zip(out_weights_nstm.iter_mut()) {
            for v in ws.0.iter_mut() {
                *v = next();
            }
            for v in wn.0.iter_mut() {
                *v = next();
            }
        }

        let mut out_biases = [0i16; NUM_OUTPUT_BUCKETS];
        for slot in out_biases.iter_mut() {
            *slot = next();
        }

        Some(Self {
            ft_weights,
            ft_biases,
            out_weights_stm,
            out_weights_nstm,
            out_biases,
            trained: true,
        })
    }

    /// Release fallback: all-zero network (evaluates to 0 everywhere).
    #[cfg(not(test))]
    fn fallback() -> Self {
        let ft_weights: Box<[AccVec; NUM_FEATURES]> = vec![AccVec::zeroed(); NUM_FEATURES]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self {
            ft_weights,
            ft_biases: AccVec::zeroed(),
            out_weights_stm: [AccVec::zeroed(); NUM_OUTPUT_BUCKETS],
            out_weights_nstm: [AccVec::zeroed(); NUM_OUTPUT_BUCKETS],
            out_biases: [0; NUM_OUTPUT_BUCKETS],
            trained: false,
        }
    }

    /// Test fallback: deterministic tiny pseudo-random weights so that accumulator equality
    /// tests are meaningful without a trained network (evaluations stay near zero).
    #[cfg(test)]
    fn fallback() -> Self {
        let mut seed: u64 = 0xA076_1D64_78BD_642F;
        let mut rnd = |range: i64| -> i16 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed % (2 * range as u64 + 1)) as i64 - range) as i16
        };
        const MAT: [i16; 6] = [4, 12, 13, 20, 36, 0];
        let mut ft_vec = vec![AccVec::zeroed(); NUM_FEATURES];
        for (feat_idx, row) in ft_vec.iter_mut().enumerate() {
            for v in row.0.iter_mut() {
                *v = rnd(16);
            }
            let in_bucket = feat_idx % FEATURES_PER_BUCKET;
            row.0[0] = if in_bucket < 384 {
                MAT[in_bucket / 64]
            } else {
                0
            };
        }
        let ft_weights: Box<[AccVec; NUM_FEATURES]> = ft_vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let mut ft_biases = AccVec::zeroed();
        for v in ft_biases.0.iter_mut() {
            *v = rnd(8);
        }
        ft_biases.0[0] = 0;
        let mut out_weights_stm = [AccVec::zeroed(); NUM_OUTPUT_BUCKETS];
        let mut out_weights_nstm = [AccVec::zeroed(); NUM_OUTPUT_BUCKETS];
        for (ws, wn) in out_weights_stm.iter_mut().zip(out_weights_nstm.iter_mut()) {
            for v in ws.0.iter_mut() {
                *v = rnd(1);
            }
            for v in wn.0.iter_mut() {
                *v = rnd(1);
            }
            ws.0[0] = 10000;
            wn.0[0] = -10000;
        }
        let mut out_biases = [0i16; NUM_OUTPUT_BUCKETS];
        for slot in out_biases.iter_mut() {
            *slot = rnd(5);
        }
        Self {
            ft_weights,
            ft_biases,
            out_weights_stm,
            out_weights_nstm,
            out_biases,
            trained: false,
        }
    }

    fn candidate_paths() -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if let Some(p) = std::env::var_os("ANTIGRAVITY_NNUE_PATH") {
            paths.push(PathBuf::from(p));
        }
        if let Some(dir) = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(PathBuf::from))
        {
            paths.push(dir.join(NET_FILE_NAME));
        }
        paths.push(PathBuf::from(NET_FILE_NAME));
        paths.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(NET_FILE_NAME));
        paths
    }

    fn load() -> Self {
        for path in Self::candidate_paths() {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            match Self::parse(&bytes) {
                Some(net) => return net,
                None => eprintln!(
                    "warning: NNUE file {} is too small ({} < {} bytes), ignoring",
                    path.display(),
                    bytes.len(),
                    WEIGHT_BYTES
                ),
            }
        }
        eprintln!(
            "warning: {} not found; falling back to a zero-weight NNUE (evaluation will be 0)",
            NET_FILE_NAME
        );
        Self::fallback()
    }
}

static NETWORK: OnceLock<Network> = OnceLock::new();

pub fn init() {
    let _ = network();
}

#[inline(always)]
pub fn network() -> &'static Network {
    NETWORK.get_or_init(Network::load)
}

// ---------------------------------------------------------------------------------------------
// Accumulator kernels (auto-vectorized i16 loops)
// ---------------------------------------------------------------------------------------------

#[inline(always)]
fn add_row(dst: &mut [i16; HIDDEN_SIZE], row: &[i16; HIDDEN_SIZE]) {
    for (d, &r) in dst.iter_mut().zip(row.iter()) {
        *d = d.wrapping_add(r);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn sub_row(dst: &mut [i16; HIDDEN_SIZE], row: &[i16; HIDDEN_SIZE]) {
    for (d, &r) in dst.iter_mut().zip(row.iter()) {
        *d = d.wrapping_sub(r);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[allow(unsafe_code)]
fn add1_sub1_slice(src: &AccVec, dst: &mut AccVec, a1: &AccVec, s1: &AccVec) {
    // SAFETY: `#[cfg(target_feature = "avx2")]` guarantees AVX2, `AccVec` is 64-byte aligned,
    // and `HIDDEN_SIZE` is a multiple of 64.
    unsafe { add1_sub1_avx2(src, dst, a1, s1) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn add1_sub1_avx2(src: &AccVec, dst: &mut AccVec, a1: &AccVec, s1: &AccVec) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_load_si256, _mm256_store_si256, _mm256_sub_epi16,
    };

    const { assert!(HIDDEN_SIZE.is_multiple_of(64)) };
    let sp = src.0.as_ptr();
    let dp = dst.0.as_mut_ptr();
    let a1p = a1.0.as_ptr();
    let s1p = s1.0.as_ptr();
    let mut i = 0usize;
    while i < HIDDEN_SIZE {
        for lane in 0..4 {
            let off = i + lane * 16;
            // SAFETY: `off + 16 <= HIDDEN_SIZE` and all `AccVec` pointers are 64-byte aligned.
            unsafe {
                let s = _mm256_load_si256(sp.add(off).cast::<__m256i>());
                let a = _mm256_load_si256(a1p.add(off).cast::<__m256i>());
                let sub = _mm256_load_si256(s1p.add(off).cast::<__m256i>());
                let res = _mm256_sub_epi16(_mm256_add_epi16(s, a), sub);
                _mm256_store_si256(dp.add(off).cast::<__m256i>(), res);
            }
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[allow(unsafe_code)]
fn add1_sub2_slice(src: &AccVec, dst: &mut AccVec, a1: &AccVec, s1: &AccVec, s2: &AccVec) {
    // SAFETY: `#[cfg(target_feature = "avx2")]` guarantees AVX2, `AccVec` is 64-byte aligned,
    // and `HIDDEN_SIZE` is a multiple of 64.
    unsafe { add1_sub2_avx2(src, dst, a1, s1, s2) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn add1_sub2_avx2(src: &AccVec, dst: &mut AccVec, a1: &AccVec, s1: &AccVec, s2: &AccVec) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_load_si256, _mm256_store_si256, _mm256_sub_epi16,
    };

    const { assert!(HIDDEN_SIZE.is_multiple_of(64)) };
    let sp = src.0.as_ptr();
    let dp = dst.0.as_mut_ptr();
    let a1p = a1.0.as_ptr();
    let s1p = s1.0.as_ptr();
    let s2p = s2.0.as_ptr();
    let mut i = 0usize;
    while i < HIDDEN_SIZE {
        for lane in 0..4 {
            let off = i + lane * 16;
            // SAFETY: `off + 16 <= HIDDEN_SIZE` and all `AccVec` pointers are 64-byte aligned.
            unsafe {
                let s = _mm256_load_si256(sp.add(off).cast::<__m256i>());
                let a = _mm256_load_si256(a1p.add(off).cast::<__m256i>());
                let sub1 = _mm256_load_si256(s1p.add(off).cast::<__m256i>());
                let sub2 = _mm256_load_si256(s2p.add(off).cast::<__m256i>());
                let res = _mm256_sub_epi16(_mm256_sub_epi16(_mm256_add_epi16(s, a), sub1), sub2);
                _mm256_store_si256(dp.add(off).cast::<__m256i>(), res);
            }
        }
        i += 64;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[allow(unsafe_code)]
fn add2_sub2_slice(
    src: &AccVec,
    dst: &mut AccVec,
    a1: &AccVec,
    s1: &AccVec,
    a2: &AccVec,
    s2: &AccVec,
) {
    // SAFETY: `#[cfg(target_feature = "avx2")]` guarantees AVX2, `AccVec` is 64-byte aligned,
    // and `HIDDEN_SIZE` is a multiple of 64.
    unsafe { add2_sub2_avx2(src, dst, a1, s1, a2, s2) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn add2_sub2_avx2(
    src: &AccVec,
    dst: &mut AccVec,
    a1: &AccVec,
    s1: &AccVec,
    a2: &AccVec,
    s2: &AccVec,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_load_si256, _mm256_store_si256, _mm256_sub_epi16,
    };

    const { assert!(HIDDEN_SIZE.is_multiple_of(64)) };
    let sp = src.0.as_ptr();
    let dp = dst.0.as_mut_ptr();
    let a1p = a1.0.as_ptr();
    let s1p = s1.0.as_ptr();
    let a2p = a2.0.as_ptr();
    let s2p = s2.0.as_ptr();
    let mut i = 0usize;
    while i < HIDDEN_SIZE {
        for lane in 0..4 {
            let off = i + lane * 16;
            // SAFETY: `off + 16 <= HIDDEN_SIZE` and all `AccVec` pointers are 64-byte aligned.
            unsafe {
                let s = _mm256_load_si256(sp.add(off).cast::<__m256i>());
                let add1 = _mm256_load_si256(a1p.add(off).cast::<__m256i>());
                let sub1 = _mm256_load_si256(s1p.add(off).cast::<__m256i>());
                let add2 = _mm256_load_si256(a2p.add(off).cast::<__m256i>());
                let sub2 = _mm256_load_si256(s2p.add(off).cast::<__m256i>());
                let res = _mm256_sub_epi16(
                    _mm256_add_epi16(_mm256_sub_epi16(_mm256_add_epi16(s, add1), sub1), add2),
                    sub2,
                );
                _mm256_store_si256(dp.add(off).cast::<__m256i>(), res);
            }
        }
        i += 64;
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn add1_sub1_slice(src: &AccVec, dst: &mut AccVec, a1: &AccVec, s1: &AccVec) {
    for ((d, &s), (&a1, &s1)) in dst
        .0
        .iter_mut()
        .zip(src.0.iter())
        .zip(a1.0.iter().zip(s1.0.iter()))
    {
        *d = s.wrapping_add(a1).wrapping_sub(s1);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn add1_sub2_slice(src: &AccVec, dst: &mut AccVec, a1: &AccVec, s1: &AccVec, s2: &AccVec) {
    for (((d, &s), &a1), (&s1, &s2)) in dst
        .0
        .iter_mut()
        .zip(src.0.iter())
        .zip(a1.0.iter())
        .zip(s1.0.iter().zip(s2.0.iter()))
    {
        *d = s.wrapping_add(a1).wrapping_sub(s1).wrapping_sub(s2);
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn add2_sub2_slice(
    src: &AccVec,
    dst: &mut AccVec,
    a1: &AccVec,
    s1: &AccVec,
    a2: &AccVec,
    s2: &AccVec,
) {
    for (((d, &s), (&a1, &s1)), (&a2, &s2)) in dst
        .0
        .iter_mut()
        .zip(src.0.iter())
        .zip(a1.0.iter().zip(s1.0.iter()))
        .zip(a2.0.iter().zip(s2.0.iter()))
    {
        *d = s
            .wrapping_add(a1)
            .wrapping_sub(s1)
            .wrapping_add(a2)
            .wrapping_sub(s2);
    }
}

/// Incremental update of one perspective using that perspective's (constant) bucket/mirror.
#[inline]
fn apply_dirty_persp(
    src: &AccVec,
    dst: &mut AccVec,
    dirty: DirtyPiece,
    persp: usize,
    bucket: usize,
    mirror: usize,
) {
    let net = network();
    let row = |piece: u8, sq: u8| -> &'static AccVec {
        &net.ft_weights[feature_index(persp, bucket, mirror, piece as usize, sq as usize)]
    };
    match dirty {
        DirtyPiece::None => *dst = *src,
        DirtyPiece::Add1Sub1 { add1, sub1 } => {
            add1_sub1_slice(src, dst, row(add1.0, add1.1), row(sub1.0, sub1.1));
        }
        DirtyPiece::Add1Sub2 { add1, sub1, sub2 } => add1_sub2_slice(
            src,
            dst,
            row(add1.0, add1.1),
            row(sub1.0, sub1.1),
            row(sub2.0, sub2.1),
        ),
        DirtyPiece::Add2Sub2 {
            add1,
            sub1,
            add2,
            sub2,
        } => add2_sub2_slice(
            src,
            dst,
            row(add1.0, add1.1),
            row(sub1.0, sub1.1),
            row(add2.0, add2.1),
            row(sub2.0, sub2.1),
        ),
    }
}

// ---------------------------------------------------------------------------------------------
// Finny tables (per perspective / mirror / king bucket accumulator cache)
// ---------------------------------------------------------------------------------------------

#[derive(Copy, Clone)]
pub struct FinnyEntry {
    acc: AccVec,
    bbs: [Bitboard; 12],
    valid: bool,
}

impl FinnyEntry {
    const EMPTY: Self = Self {
        acc: AccVec::zeroed(),
        bbs: [0; 12],
        valid: false,
    };
}

/// Indexed `[perspective][mirror][king_bucket]`.
#[derive(Clone)]
pub struct FinnyTable {
    entries: [[[FinnyEntry; NUM_INPUT_BUCKETS]; 2]; 2],
}

impl FinnyTable {
    pub fn boxed() -> Box<Self> {
        Box::new(Self {
            entries: [[[FinnyEntry::EMPTY; NUM_INPUT_BUCKETS]; 2]; 2],
        })
    }
}

/// Rebuilds one perspective from the cached entry using 8-register AVX2 tiling (128 `i16`/tile)
/// and writes directly to both `entry.acc` and `dst` in a single pass.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
fn refresh_perspective(
    finny: &mut FinnyTable,
    pieces: &[Bitboard; 12],
    dst: &mut AccVec,
    persp: usize,
    bucket: usize,
    mirror: usize,
) {
    let net = network();
    let entry = &mut finny.entries[persp][mirror][bucket];
    let init_from = if !entry.valid {
        entry.bbs = [0; 12];
        entry.valid = true;
        Some(&net.ft_biases)
    } else {
        None
    };

    let dummy = &net.ft_biases;
    let mut adds: [&'static AccVec; 64] = [dummy; 64];
    let mut subs: [&'static AccVec; 64] = [dummy; 64];
    let mut add_len = 0usize;
    let mut sub_len = 0usize;

    for (piece, (&cur, old)) in pieces.iter().zip(entry.bbs.iter_mut()).enumerate() {
        let mut removed = *old & !cur;
        let mut added = cur & !*old;
        while removed != 0 {
            let sq = pop_lsb(&mut removed);
            subs[sub_len] = &net.ft_weights[feature_index(persp, bucket, mirror, piece, sq)];
            sub_len += 1;
        }
        while added != 0 {
            let sq = pop_lsb(&mut added);
            adds[add_len] = &net.ft_weights[feature_index(persp, bucket, mirror, piece, sq)];
            add_len += 1;
        }
        *old = cur;
    }

    // SAFETY: `#[cfg(target_feature = "avx2")]` guarantees AVX2, `AccVec` is 64-byte aligned,
    // and `HIDDEN_SIZE` is a multiple of 128.
    unsafe {
        refresh_tiles_avx2(
            &mut entry.acc,
            init_from,
            dst,
            &adds[..add_len],
            &subs[..sub_len],
        );
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn refresh_tiles_avx2(
    entry_acc: &mut AccVec,
    init_from: Option<&AccVec>,
    dst: &mut AccVec,
    adds: &[&AccVec],
    subs: &[&AccVec],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_load_si256, _mm256_store_si256, _mm256_sub_epi16,
    };

    const { assert!(HIDDEN_SIZE.is_multiple_of(128)) };
    let entry_ptr = entry_acc.0.as_mut_ptr();
    let dst_ptr = dst.0.as_mut_ptr();
    let src_ptr = init_from.map_or(entry_ptr as *const i16, |b| b.0.as_ptr());

    let mut offset = 0usize;
    while offset < HIDDEN_SIZE {
        // SAFETY: `offset + 128 <= HIDDEN_SIZE` and all `AccVec` pointers are 64-byte aligned.
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7) = unsafe {
            (
                _mm256_load_si256(src_ptr.add(offset).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 16).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 32).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 48).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 64).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 80).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 96).cast::<__m256i>()),
                _mm256_load_si256(src_ptr.add(offset + 112).cast::<__m256i>()),
            )
        };

        for &row in adds {
            let rp = row.0.as_ptr();
            // SAFETY: `offset + 128 <= HIDDEN_SIZE` and `rp` is 64-byte aligned.
            unsafe {
                r0 = _mm256_add_epi16(r0, _mm256_load_si256(rp.add(offset).cast::<__m256i>()));
                r1 = _mm256_add_epi16(r1, _mm256_load_si256(rp.add(offset + 16).cast::<__m256i>()));
                r2 = _mm256_add_epi16(r2, _mm256_load_si256(rp.add(offset + 32).cast::<__m256i>()));
                r3 = _mm256_add_epi16(r3, _mm256_load_si256(rp.add(offset + 48).cast::<__m256i>()));
                r4 = _mm256_add_epi16(r4, _mm256_load_si256(rp.add(offset + 64).cast::<__m256i>()));
                r5 = _mm256_add_epi16(r5, _mm256_load_si256(rp.add(offset + 80).cast::<__m256i>()));
                r6 = _mm256_add_epi16(r6, _mm256_load_si256(rp.add(offset + 96).cast::<__m256i>()));
                r7 = _mm256_add_epi16(
                    r7,
                    _mm256_load_si256(rp.add(offset + 112).cast::<__m256i>()),
                );
            }
        }

        for &row in subs {
            let rp = row.0.as_ptr();
            // SAFETY: `offset + 128 <= HIDDEN_SIZE` and `rp` is 64-byte aligned.
            unsafe {
                r0 = _mm256_sub_epi16(r0, _mm256_load_si256(rp.add(offset).cast::<__m256i>()));
                r1 = _mm256_sub_epi16(r1, _mm256_load_si256(rp.add(offset + 16).cast::<__m256i>()));
                r2 = _mm256_sub_epi16(r2, _mm256_load_si256(rp.add(offset + 32).cast::<__m256i>()));
                r3 = _mm256_sub_epi16(r3, _mm256_load_si256(rp.add(offset + 48).cast::<__m256i>()));
                r4 = _mm256_sub_epi16(r4, _mm256_load_si256(rp.add(offset + 64).cast::<__m256i>()));
                r5 = _mm256_sub_epi16(r5, _mm256_load_si256(rp.add(offset + 80).cast::<__m256i>()));
                r6 = _mm256_sub_epi16(r6, _mm256_load_si256(rp.add(offset + 96).cast::<__m256i>()));
                r7 = _mm256_sub_epi16(
                    r7,
                    _mm256_load_si256(rp.add(offset + 112).cast::<__m256i>()),
                );
            }
        }

        // SAFETY: `offset + 128 <= HIDDEN_SIZE`; `entry_ptr` and `dst_ptr` are distinct and 64-byte aligned.
        unsafe {
            _mm256_store_si256(entry_ptr.add(offset).cast::<__m256i>(), r0);
            _mm256_store_si256(dst_ptr.add(offset).cast::<__m256i>(), r0);
            _mm256_store_si256(entry_ptr.add(offset + 16).cast::<__m256i>(), r1);
            _mm256_store_si256(dst_ptr.add(offset + 16).cast::<__m256i>(), r1);
            _mm256_store_si256(entry_ptr.add(offset + 32).cast::<__m256i>(), r2);
            _mm256_store_si256(dst_ptr.add(offset + 32).cast::<__m256i>(), r2);
            _mm256_store_si256(entry_ptr.add(offset + 48).cast::<__m256i>(), r3);
            _mm256_store_si256(dst_ptr.add(offset + 48).cast::<__m256i>(), r3);
            _mm256_store_si256(entry_ptr.add(offset + 64).cast::<__m256i>(), r4);
            _mm256_store_si256(dst_ptr.add(offset + 64).cast::<__m256i>(), r4);
            _mm256_store_si256(entry_ptr.add(offset + 80).cast::<__m256i>(), r5);
            _mm256_store_si256(dst_ptr.add(offset + 80).cast::<__m256i>(), r5);
            _mm256_store_si256(entry_ptr.add(offset + 96).cast::<__m256i>(), r6);
            _mm256_store_si256(dst_ptr.add(offset + 96).cast::<__m256i>(), r6);
            _mm256_store_si256(entry_ptr.add(offset + 112).cast::<__m256i>(), r7);
            _mm256_store_si256(dst_ptr.add(offset + 112).cast::<__m256i>(), r7);
        }

        offset += 128;
    }
}

/// Rebuilds one perspective from the cached entry by applying only the bitboard XOR difference.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn refresh_perspective(
    finny: &mut FinnyTable,
    pieces: &[Bitboard; 12],
    dst: &mut AccVec,
    persp: usize,
    bucket: usize,
    mirror: usize,
) {
    let net = network();
    let entry = &mut finny.entries[persp][mirror][bucket];
    if !entry.valid {
        entry.acc = net.ft_biases;
        entry.bbs = [0; 12];
        entry.valid = true;
    }
    for (piece, (&cur, old)) in pieces.iter().zip(entry.bbs.iter_mut()).enumerate() {
        let mut removed = *old & !cur;
        let mut added = cur & !*old;
        while removed != 0 {
            let sq = pop_lsb(&mut removed);
            sub_row(
                &mut entry.acc.0,
                &net.ft_weights[feature_index(persp, bucket, mirror, piece, sq)].0,
            );
        }
        while added != 0 {
            let sq = pop_lsb(&mut added);
            add_row(
                &mut entry.acc.0,
                &net.ft_weights[feature_index(persp, bucket, mirror, piece, sq)].0,
            );
        }
        *old = cur;
    }
    *dst = entry.acc;
}

// ---------------------------------------------------------------------------------------------
// Lazy materialization
// ---------------------------------------------------------------------------------------------

#[inline]
pub fn materialize_accumulator(board: &mut Board) {
    let target = board.acc_ply;
    if board.acc_meta[target].computed == [true, true] {
        return;
    }
    if board.acc_stack.len() <= target {
        board.acc_stack.resize(target + 1, Accumulator::zeroed());
    }

    for persp in 0..2 {
        if board.acc_meta[target].computed[persp] {
            continue;
        }
        let target_key = board.acc_meta[target].keys[persp];
        let (bucket, mirror) = decode_key(target_key);

        let mut base = target;
        let mut key_changed = false;
        while !board.acc_meta[base].computed[persp] {
            base -= 1;
            if board.acc_meta[base].keys[persp] != target_key {
                key_changed = true;
            }
        }

        if key_changed {
            // King bucket / mirror changed somewhere on the path: refresh the target only.
            let b = &mut *board;
            refresh_perspective(
                &mut b.finny,
                &b.pieces,
                b.acc_stack[target].side_mut(persp),
                persp,
                bucket,
                mirror,
            );
            board.acc_meta[target].computed[persp] = true;
        } else {
            for p in base..target {
                let dirty = board.acc_meta[p + 1].dirty;
                let (left, right) = board.acc_stack.split_at_mut(p + 1);
                apply_dirty_persp(
                    left[p].side(persp),
                    right[0].side_mut(persp),
                    dirty,
                    persp,
                    bucket,
                    mirror,
                );
                board.acc_meta[p + 1].computed[persp] = true;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[allow(unsafe_code)]
fn screlu_dot_pair(stm: &AccVec, nstm: &AccVec, w_stm: &AccVec, w_nstm: &AccVec) -> i64 {
    // SAFETY: `#[cfg(target_feature = "avx2")]` guarantees AVX2 support at compile time,
    // `AccVec` is `#[repr(C, align(64))]` (32-byte aligned for all 16-i16 chunks), and
    // `HIDDEN_SIZE` is a multiple of 32.
    unsafe { screlu_dot_pair_avx2(stm, nstm, w_stm, w_nstm) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(unsafe_code)]
unsafe fn screlu_dot_pair_avx2(
    stm: &AccVec,
    nstm: &AccVec,
    w_stm: &AccVec,
    w_nstm: &AccVec,
) -> i64 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi32_epi64,
        _mm256_extracti128_si256, _mm256_load_si256, _mm256_madd_epi16, _mm256_max_epi16,
        _mm256_min_epi16, _mm256_mullo_epi16, _mm256_set1_epi16, _mm256_setzero_si256,
        _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64,
    };

    const { assert!(HIDDEN_SIZE.is_multiple_of(32)) };
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let mut sum0 = _mm256_setzero_si256();
    let mut sum1 = _mm256_setzero_si256();
    let mut sum2 = _mm256_setzero_si256();
    let mut sum3 = _mm256_setzero_si256();

    let s_ptr = stm.0.as_ptr();
    let n_ptr = nstm.0.as_ptr();
    let ws_ptr = w_stm.0.as_ptr();
    let wn_ptr = w_nstm.0.as_ptr();
    let mut i = 0usize;
    while i < HIDDEN_SIZE {
        // SAFETY: `i + 32 <= HIDDEN_SIZE` and all `AccVec` pointers are 64-byte aligned.
        let (s0, ws0, s1, ws1, n0, wn0, n1, wn1) = unsafe {
            (
                _mm256_load_si256(s_ptr.add(i).cast::<__m256i>()),
                _mm256_load_si256(ws_ptr.add(i).cast::<__m256i>()),
                _mm256_load_si256(s_ptr.add(i + 16).cast::<__m256i>()),
                _mm256_load_si256(ws_ptr.add(i + 16).cast::<__m256i>()),
                _mm256_load_si256(n_ptr.add(i).cast::<__m256i>()),
                _mm256_load_si256(wn_ptr.add(i).cast::<__m256i>()),
                _mm256_load_si256(n_ptr.add(i + 16).cast::<__m256i>()),
                _mm256_load_si256(wn_ptr.add(i + 16).cast::<__m256i>()),
            )
        };
        let vs0 = _mm256_min_epi16(_mm256_max_epi16(s0, zero), qa);
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(vs0, ws0), vs0));

        let vs1 = _mm256_min_epi16(_mm256_max_epi16(s1, zero), qa);
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(vs1, ws1), vs1));

        let vn0 = _mm256_min_epi16(_mm256_max_epi16(n0, zero), qa);
        sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(vn0, wn0), vn0));

        let vn1 = _mm256_min_epi16(_mm256_max_epi16(n1, zero), qa);
        sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(vn1, wn1), vn1));

        i += 32;
    }

    let total = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3));
    let lo128 = _mm256_castsi256_si128(total);
    let hi128 = _mm256_extracti128_si256::<1>(total);
    let sum64_256 = _mm256_add_epi64(_mm256_cvtepi32_epi64(lo128), _mm256_cvtepi32_epi64(hi128));
    let s128 = _mm_add_epi64(
        _mm256_castsi256_si128(sum64_256),
        _mm256_extracti128_si256::<1>(sum64_256),
    );
    let final64 = _mm_add_epi64(s128, _mm_unpackhi_epi64(s128, s128));
    _mm_cvtsi128_si64(final64)
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn screlu_dot_pair(stm: &AccVec, nstm: &AccVec, w_stm: &AccVec, w_nstm: &AccVec) -> i64 {
    screlu_dot(stm, w_stm) + screlu_dot(nstm, w_nstm)
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn screlu_dot(acc: &AccVec, weights: &AccVec) -> i64 {
    let mut sum: i64 = 0;
    for (a_chunk, w_chunk) in acc
        .0
        .as_chunks::<16>()
        .0
        .iter()
        .zip(weights.0.as_chunks::<16>().0.iter())
    {
        let mut lane: i64 = 0;
        for (&a, &w) in a_chunk.iter().zip(w_chunk.iter()) {
            let v = (a as i32).clamp(0, QA);
            lane += ((v * (w as i32)) as i64) * (v as i64);
        }
        sum += lane;
    }
    sum
}

#[inline(always)]
pub fn output_bucket(all_occupied: Bitboard) -> usize {
    let piece_count = all_occupied.count_ones() as usize;
    (piece_count.saturating_sub(2) / 4).min(NUM_OUTPUT_BUCKETS - 1)
}

#[inline]
pub fn evaluate_accumulator(acc: &Accumulator, side_to_move: Color, bucket: usize) -> i32 {
    let net = network();
    let (stm, nstm) = match side_to_move {
        Color::White => (&acc.white, &acc.black),
        Color::Black => (&acc.black, &acc.white),
    };
    let sum = screlu_dot_pair(
        stm,
        nstm,
        &net.out_weights_stm[bucket],
        &net.out_weights_nstm[bucket],
    );
    let cp = ((sum / QA as i64 + net.out_biases[bucket] as i64) * SCALE as i64)
        / (QA as i64 * QB as i64);
    (cp as i32).clamp(-MAX_NNUE_EVAL, MAX_NNUE_EVAL)
}

#[inline(always)]
pub fn evaluate_board(board: &mut Board) -> i32 {
    if board.acc_meta[board.acc_ply].computed != [true, true] {
        materialize_accumulator(board);
    }
    let bucket = output_bucket(board.all_occupied);
    evaluate_accumulator(&board.acc_stack[board.acc_ply], board.side_to_move, bucket)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard;
    use crate::movegen::generate_moves;
    use crate::types::MoveList;

    fn trained() -> bool {
        network().trained
    }

    fn dot_ref_i64(acc: &AccVec, weights: &AccVec) -> i64 {
        acc.0
            .iter()
            .zip(weights.0.iter())
            .map(|(&a, &w)| {
                let v = (a as i64).clamp(0, QA as i64);
                v * v * (w as i64)
            })
            .sum()
    }

    fn evaluate_accumulator_ref_i64(acc: &Accumulator, side_to_move: Color, bucket: usize) -> i32 {
        let net = network();
        let (stm, nstm) = match side_to_move {
            Color::White => (&acc.white, &acc.black),
            Color::Black => (&acc.black, &acc.white),
        };
        let sum = dot_ref_i64(stm, &net.out_weights_stm[bucket])
            + dot_ref_i64(nstm, &net.out_weights_nstm[bucket]);
        let cp = ((sum / 255 + net.out_biases[bucket] as i64) * 400) / (255 * 64);
        (cp as i32).clamp(-MAX_NNUE_EVAL, MAX_NNUE_EVAL)
    }

    fn play(board: &mut Board, uci: &str) -> crate::types::Move {
        let mut list = MoveList::new();
        generate_moves(board, &mut list);
        let mv = list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == uci)
            .unwrap_or_else(|| panic!("move {} not legal in {}", uci, board.to_fen()));
        board.make_move(mv);
        mv
    }

    fn assert_matches_refresh(board: &mut Board) {
        let eval = evaluate_board(board);
        let fresh = Accumulator::from_pieces(&board.pieces);
        let bucket = output_bucket(board.all_occupied);
        assert_eq!(board.acc_meta[board.acc_ply].computed, [true, true]);
        assert_eq!(
            board.acc_stack[board.acc_ply],
            fresh,
            "accumulator mismatch at FEN {}",
            board.to_fen()
        );
        assert_eq!(
            eval,
            evaluate_accumulator_ref_i64(&fresh, board.side_to_move, bucket)
        );
    }

    #[test]
    fn feature_index_and_bucket_contract() {
        // Layout / file-size contract
        assert_eq!(NUM_FEATURES, 7680);
        assert_eq!(WEIGHT_BYTES, 15_763_472);
        assert_eq!(BUCKET_LAYOUT.len(), 32);

        // d1 vs e1: identical bucket, but the mirror flag flips
        let d1 = king_key_from_sq(3);
        let e1 = king_key_from_sq(4);
        assert_eq!(decode_key(d1), (3, 0));
        assert_eq!(decode_key(e1), (3, 1));
        // a1 -> bucket 0, h1 mirrors onto a1; h8 (sq 63) mirrors onto 56 -> bucket 7
        assert_eq!(decode_key(king_key_from_sq(0)), (0, 0));
        assert_eq!(decode_key(king_key_from_sq(7)), (0, 1));
        assert_eq!(decode_key(king_key_from_sq(63)), (9, 1));
        assert_eq!(decode_key(king_key_from_sq(16)), (6, 0));

        // Feature index: own pawn on e2 (sq 12), white perspective, no mirror
        assert_eq!(feature_index(0, 0, 0, 0, 12), 12);
        // Enemy (black) pawn from white perspective: +384 color offset, pawn type 0
        assert_eq!(feature_index(0, 0, 0, 6, 12), 384 + 12);
        // Black perspective flips squares vertically; black pieces are "own"
        assert_eq!(feature_index(1, 0, 0, 6, 12), 12 ^ 56);
        assert_eq!(feature_index(1, 0, 0, 0, 12), 384 + (12 ^ 56));
        // Mirror flips files; bucket stride is 768; queen type is 4
        assert_eq!(feature_index(0, 3, 1, 4, 12), 3 * 768 + 4 * 64 + (12 ^ 7));
        assert_eq!(feature_index(1, 7, 1, 11, 59), 7 * 768 + 5 * 64 + ((59 ^ 56) ^ 7));
    }

    #[test]
    fn nnue_startpos_and_material_sanity() {
        bitboard::init();
        init();

        assert_eq!(HIDDEN_SIZE, 1024);
        assert_eq!(NUM_OUTPUT_BUCKETS, 8);
        assert_eq!(NUM_INPUT_BUCKETS, 10);

        let mut start = Board::startpos();
        assert_matches_refresh(&mut start);

        if !trained() {
            eprintln!("skipping trained-network strength assertions (no v010 weights found)");
            return;
        }

        let start_eval = evaluate_board(&mut start);
        assert!(
            (-150..=150).contains(&start_eval),
            "unexpected startpos NNUE eval: {}",
            start_eval
        );

        let mut sym_w =
            Board::from_fen("r2q1rk1/pp2bppp/2n1bn2/3pp3/3PP3/2N1BN2/PP2BPPP/R2Q1RK1 w - - 0 1")
                .expect("valid fen");
        let mut sym_b =
            Board::from_fen("r2q1rk1/pp2bppp/2n1bn2/3pp3/3PP3/2N1BN2/PP2BPPP/R2Q1RK1 b - - 0 1")
                .expect("valid fen");
        assert_eq!(evaluate_board(&mut sym_w), evaluate_board(&mut sym_b));

        let mut up_queen =
            Board::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
                .expect("valid fen");
        let up_queen_eval = evaluate_board(&mut up_queen);
        assert!(
            up_queen_eval > 600,
            "expected >600 cp when up a queen, got {}",
            up_queen_eval
        );
    }

    #[test]
    fn screlu_i32_matches_i64_reference_100_percent() {
        bitboard::init();
        init();

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "r4rk1/pp3ppp/8/3N3Q/8/2R5/PPP2PPP/6K1 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        ];

        for fen in fens {
            let board = Board::from_fen(fen).expect("valid fen");
            let acc = Accumulator::from_pieces(&board.pieces);
            let bucket = output_bucket(board.all_occupied);
            assert_eq!(
                evaluate_accumulator(&acc, board.side_to_move, bucket),
                evaluate_accumulator_ref_i64(&acc, board.side_to_move, bucket)
            );
        }

        // Synthetic extremes and pseudo-random accumulators across all 8 buckets
        let extremes = [0i16, 255, -1000, 5000, i16::MAX, i16::MIN];
        for val in extremes {
            let acc = Accumulator {
                white: AccVec([val; HIDDEN_SIZE]),
                black: AccVec([val; HIDDEN_SIZE]),
            };
            for bucket in 0..NUM_OUTPUT_BUCKETS {
                for stm in [Color::White, Color::Black] {
                    assert_eq!(
                        evaluate_accumulator(&acc, stm, bucket),
                        evaluate_accumulator_ref_i64(&acc, stm, bucket)
                    );
                }
            }
        }

        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        for iter in 0..500 {
            let mut acc = Accumulator::zeroed();
            for v in acc.white.0.iter_mut().chain(acc.black.0.iter_mut()) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *v = ((seed % 4001) as i32 - 2000) as i16;
            }
            let bucket = iter % NUM_OUTPUT_BUCKETS;
            for stm in [Color::White, Color::Black] {
                assert_eq!(
                    evaluate_accumulator(&acc, stm, bucket),
                    evaluate_accumulator_ref_i64(&acc, stm, bucket)
                );
            }
        }
    }

    fn verify_lazy_tree(board: &mut Board, depth: u8, eval_at_interior: bool) {
        if depth == 0 || eval_at_interior {
            assert_matches_refresh(board);
        }

        if depth == 0 {
            return;
        }

        if !board.in_check() {
            board.make_null_move();
            let null_eval = evaluate_board(board);
            let fresh = Accumulator::from_pieces(&board.pieces);
            let bucket = output_bucket(board.all_occupied);
            assert_eq!(
                null_eval,
                evaluate_accumulator_ref_i64(&fresh, board.side_to_move, bucket)
            );
            board.unmake_null_move();
        }

        let snap_ply = board.acc_ply;
        let mut list = MoveList::new();
        generate_moves(board, &mut list);
        for (idx, &mv) in list.as_slice().iter().enumerate() {
            board.make_move(mv);
            assert_eq!(board.acc_meta[board.acc_ply].computed, [false, false]);
            // Alternate evaluating interior nodes vs deferring all the way to leaves
            verify_lazy_tree(board, depth - 1, idx % 7 == 0);
            board.unmake_move(mv);
            assert_eq!(board.acc_ply, snap_ply);
        }
    }

    #[test]
    fn lazy_accumulator_matches_full_refresh_100_percent() {
        bitboard::init();
        init();

        let cases = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2),
            // Kings on the d/e files with castling: exercises d1<->e1 mirror transitions
            ("r2k3r/8/8/8/8/8/8/R2K3R w - - 0 1", 3),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 3),
        ];

        for (fen, depth) in cases {
            let mut board = Board::from_fen(fen).expect("valid fen");
            verify_lazy_tree(&mut board, depth, false);
        }
    }

    #[test]
    fn finny_table_and_king_mirror_transitions_match_full_refresh() {
        bitboard::init();
        init();

        // 1. Direct Finny refreshes (including stale-entry reuse) equal full refreshes.
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/pppppppp/8/8/8/8/PPPPPPPP/3K4 w - - 0 1",
            "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        let mut finny = FinnyTable::boxed();
        for fen in fens.iter().chain(fens.iter().rev()).chain(fens.iter()) {
            let board = Board::from_fen(fen).expect("valid fen");
            let fresh = Accumulator::from_pieces(&board.pieces);
            let keys = king_keys(&board.pieces);
            for (persp, &key) in keys.iter().enumerate() {
                let (bucket, mirror) = decode_key(key);
                let mut dst = AccVec::zeroed();
                refresh_perspective(&mut finny, &board.pieces, &mut dst, persp, bucket, mirror);
                assert_eq!(dst, *fresh.side(persp), "finny mismatch at {}", fen);
            }
        }

        // 2. King walk d1<->e1 / e8<->d8 evaluated lazily after several plies.
        let mut board =
            Board::from_fen("4k3/pppppppp/8/8/8/8/PPPPPPPP/3K4 w - - 0 1").expect("valid fen");
        let keys_start = king_keys(&board.pieces);
        let walk = ["d1e1", "e8d8", "e1d1", "d8e8", "d1c1", "e8f8", "c1d1", "f8e8"];
        let mut played = Vec::new();
        for (i, uci) in walk.iter().enumerate() {
            played.push(play(&mut board, uci));
            if i == 1 {
                // Mid-walk evaluation: both kings changed mirror state
                assert_ne!(board.acc_meta[board.acc_ply].keys, keys_start);
                assert_matches_refresh(&mut board);
            }
        }
        // Deferred evaluation across the remaining 6 plies
        assert_matches_refresh(&mut board);
        // Walk back, evaluating every intermediate ply (they were never materialized)
        while let Some(mv) = played.pop() {
            board.unmake_move(mv);
            assert_matches_refresh(&mut board);
        }
        assert_eq!(board.acc_meta[0].keys, keys_start);
    }

    #[test]
    fn python_contract_and_special_moves_accumulator_integrity() {
        use crate::types::{Piece, A1, A8, H1, H8};

        bitboard::init();
        init();

        // 1. Piece & Square index contract matching the Bullet training script
        assert_eq!(Piece::WhitePawn as usize, 0);
        assert_eq!(Piece::WhiteKnight as usize, 1);
        assert_eq!(Piece::WhiteBishop as usize, 2);
        assert_eq!(Piece::WhiteRook as usize, 3);
        assert_eq!(Piece::WhiteQueen as usize, 4);
        assert_eq!(Piece::WhiteKing as usize, 5);
        assert_eq!(Piece::BlackPawn as usize, 6);
        assert_eq!(Piece::BlackKnight as usize, 7);
        assert_eq!(Piece::BlackBishop as usize, 8);
        assert_eq!(Piece::BlackRook as usize, 9);
        assert_eq!(Piece::BlackQueen as usize, 10);
        assert_eq!(Piece::BlackKing as usize, 11);

        assert_eq!(A1, 0);
        assert_eq!(H1, 7);
        assert_eq!(A8, 56);
        assert_eq!(H8, 63);

        // 2. Color-flipped vertical-mirror symmetry & Black STM sign (trained nets only)
        if trained() {
            let mut asym_w = Board::from_fen(
                "2krr3/p1p1bpp1/b1n1pn1p/7P/2pP3R/P1N1PN2/3BBPP1/2R1K3 w - - 6 17",
            )
            .expect("valid fen");
            let mut asym_b = Board::from_fen(
                "2r1k3/3bbpp1/p1n1pn2/2Pp3r/7p/B1N1PN1P/P1P1BPP1/2KRR3 b - - 6 17",
            )
            .expect("valid fen");
            assert_eq!(evaluate_board(&mut asym_w), evaluate_board(&mut asym_b));

            let mut black_up_queen =
                Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQkq - 0 1")
                    .expect("valid fen");
            let buq_eval = evaluate_board(&mut black_up_queen);
            assert!(
                buq_eval > 600,
                "expected >600 cp when Black is up a queen and to move, got {}",
                buq_eval
            );
        }

        // 3. O-O, O-O-O, EP, quiet promotion, capture promotion, null move
        let mut oo_board =
            Board::from_fen("r3k2r/8/8/5p2/8/8/8/R3K2R w KQkq - 0 1").expect("valid fen");
        let mut oo_moves = Vec::new();
        for uci in ["e1g1", "e8g8"] {
            oo_moves.push(play(&mut oo_board, uci));
            assert_matches_refresh(&mut oo_board);
        }
        for mv in oo_moves.into_iter().rev() {
            oo_board.unmake_move(mv);
        }
        assert_matches_refresh(&mut oo_board);

        let mut special =
            Board::from_fen("r3k2r/P7/8/8/3P4/8/p7/R3K2R w KQkq - 0 1").expect("valid fen");
        let mut played = Vec::new();
        for uci in ["e1c1", "e8c8", "a7a8n", "a2a1q"] {
            played.push(play(&mut special, uci));
            assert_matches_refresh(&mut special);
        }
        for mv in played.into_iter().rev() {
            special.unmake_move(mv);
        }
        assert_matches_refresh(&mut special);

        // En-passant + null move
        let mut ep_board = Board::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1").expect("valid");
        let ep_mv = play(&mut ep_board, "d5e6");
        assert_matches_refresh(&mut ep_board);
        ep_board.make_null_move();
        let null_eval = evaluate_board(&mut ep_board);
        let fresh = Accumulator::from_pieces(&ep_board.pieces);
        assert_eq!(
            null_eval,
            evaluate_accumulator(
                &fresh,
                ep_board.side_to_move,
                output_bucket(ep_board.all_occupied)
            )
        );
        ep_board.unmake_null_move();
        ep_board.unmake_move(ep_mv);
        assert_matches_refresh(&mut ep_board);

        // Capture-promotion
        let mut cp_board = Board::from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1").expect("valid");
        let cp_mv = play(&mut cp_board, "a7b8q");
        assert_matches_refresh(&mut cp_board);
        cp_board.unmake_move(cp_mv);
        assert_matches_refresh(&mut cp_board);
    }

    #[test]
    fn output_buckets_and_endgame_sanity() {
        bitboard::init();
        init();

        // 1. Verify MaterialCount::<8> bucket mapping
        for piece_count in 0..=32usize {
            let expected = (piece_count.saturating_sub(2) / 4).min(7);
            let occ = if piece_count == 0 {
                0u64
            } else if piece_count == 32 {
                u64::MAX >> 32
            } else {
                (1u64 << piece_count) - 1
            };
            assert_eq!(output_bucket(occ), expected);
        }

        let mut kqk_w = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").expect("valid fen");
        let mut krk_w = Board::from_fen("4k3/8/8/8/8/8/8/3RK3 w - - 0 1").expect("valid fen");
        assert_eq!(output_bucket(kqk_w.all_occupied), 0);
        assert_eq!(output_bucket(krk_w.all_occupied), 0);
        assert_matches_refresh(&mut kqk_w);
        assert_matches_refresh(&mut krk_w);

        // Bare e7 -> e8=Q promotion: incremental == refresh (bucket 0, king-bucket stable)
        let mut bare_promo = Board::from_fen("8/4P2k/8/8/8/8/8/4K3 w - - 0 1").expect("valid fen");
        let mv = play(&mut bare_promo, "e7e8q");
        assert_matches_refresh(&mut bare_promo);
        bare_promo.unmake_move(mv);
        assert_matches_refresh(&mut bare_promo);

        // Pawn endgame promotion (bucket 1)
        let mut pawn_eg =
            Board::from_fen("6k1/4P2p/6p1/8/8/6P1/5P1P/6K1 w - - 0 1").expect("valid fen");
        assert_eq!(output_bucket(pawn_eg.all_occupied), 1);
        play(&mut pawn_eg, "e7e8q");
        assert_matches_refresh(&mut pawn_eg);

        if !trained() {
            eprintln!("skipping trained-network endgame assertions (no v010 weights found)");
            return;
        }

        let mut kqk_b = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1").expect("valid fen");
        let mut krk_b = Board::from_fen("4k3/8/8/8/8/8/8/3RK3 b - - 0 1").expect("valid fen");
        assert!(evaluate_board(&mut kqk_w) > 700);
        assert!(evaluate_board(&mut kqk_b) < -700);
        assert!(evaluate_board(&mut krk_w) > 500);
        assert!(evaluate_board(&mut krk_b) < -500);

        let mut bare_after_w_board =
            Board::from_fen("4Q3/7k/8/8/8/8/8/4K3 w - - 0 1").expect("valid fen");
        assert!(evaluate_board(&mut bare_after_w_board) > 800);
        assert!(-evaluate_board(&mut pawn_eg) > 1500);
    }
}
