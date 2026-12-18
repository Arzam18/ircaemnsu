//! Embedded `(768 -> 256)x2 -> 1x8` SCReLU NNUE network with 8 material-count output buckets,
//! 64-byte alignment, lazy accumulator materialization, and auto-vectorized i16/i32 SIMD loops.

use std::sync::OnceLock;

use crate::bitboard::pop_lsb;
use crate::board::Board;
use crate::types::{Bitboard, Color};

pub const NUM_FEATURES: usize = 768;
pub const HIDDEN: usize = 256;
pub const NUM_BUCKETS: usize = 8;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i64 = 400;

const WEIGHT_BYTES: usize =
    (NUM_FEATURES * HIDDEN + HIDDEN + NUM_BUCKETS * HIDDEN * 2 + NUM_BUCKETS) * 2; // 401,936 bytes
const PADDING_BYTES: usize = 48;
const EXPECTED_BIN_BYTES: usize = WEIGHT_BYTES + PADDING_BYTES; // 401,984 bytes

const RAW_NNUE: &[u8] = include_bytes!("../antigravity_nnue_v06_256_b8.bin");

#[repr(C, align(64))]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Aligned256(pub [i16; HIDDEN]);

impl Aligned256 {
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self([0; HIDDEN])
    }
}

#[repr(C, align(64))]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Accumulator {
    pub white: Aligned256,
    pub black: Aligned256,
}

impl Accumulator {
    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self {
            white: Aligned256::zeroed(),
            black: Aligned256::zeroed(),
        }
    }

    pub fn from_pieces(pieces: &[Bitboard; 12]) -> Self {
        let net = network();
        let mut acc = Self {
            white: net.ft_biases,
            black: net.ft_biases,
        };

        for (piece, &bb_init) in pieces.iter().enumerate() {
            let mut bb = bb_init;
            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let wf = white_feature(piece, sq);
                let bf = black_feature(piece, sq);
                let w_row = &net.ft_weights[wf].0;
                let b_row = &net.ft_weights[bf].0;
                for (dst_w, &w) in acc.white.0.iter_mut().zip(w_row.iter()) {
                    *dst_w = dst_w.wrapping_add(w);
                }
                for (dst_b, &b) in acc.black.0.iter_mut().zip(b_row.iter()) {
                    *dst_b = dst_b.wrapping_add(b);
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

#[derive(Copy, Clone, Debug, Default)]
pub struct AccMeta {
    pub dirty: DirtyPiece,
    pub computed: bool,
}

pub struct Network {
    pub ft_weights: Box<[Aligned256; NUM_FEATURES]>,
    pub ft_biases: Aligned256,
    pub out_weights_stm: [Aligned256; NUM_BUCKETS],
    pub out_weights_nstm: [Aligned256; NUM_BUCKETS],
    pub out_biases: [i16; NUM_BUCKETS],
}

impl Network {
    fn load() -> Self {
        assert_eq!(
            RAW_NNUE.len(),
            EXPECTED_BIN_BYTES,
            "antigravity_nnue_v06_256_b8.bin size mismatch"
        );

        let mut offset = 0usize;

        #[inline(always)]
        fn read_i16(bytes: &[u8], off: &mut usize) -> i16 {
            let v = i16::from_le_bytes([bytes[*off], bytes[*off + 1]]);
            *off += 2;
            v
        }

        let mut ft_vec = Vec::with_capacity(NUM_FEATURES);
        for _ in 0..NUM_FEATURES {
            let mut row = Aligned256::zeroed();
            for v in row.0.iter_mut() {
                *v = read_i16(RAW_NNUE, &mut offset);
            }
            ft_vec.push(row);
        }
        let ft_weights: Box<[Aligned256; NUM_FEATURES]> = ft_vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());

        let mut ft_biases = Aligned256::zeroed();
        for v in ft_biases.0.iter_mut() {
            *v = read_i16(RAW_NNUE, &mut offset);
        }

        let mut out_weights_stm = [Aligned256::zeroed(); NUM_BUCKETS];
        let mut out_weights_nstm = [Aligned256::zeroed(); NUM_BUCKETS];
        for (ws, wn) in out_weights_stm.iter_mut().zip(out_weights_nstm.iter_mut()) {
            for v in ws.0.iter_mut() {
                *v = read_i16(RAW_NNUE, &mut offset);
            }
            for v in wn.0.iter_mut() {
                *v = read_i16(RAW_NNUE, &mut offset);
            }
        }

        let mut out_biases = [0i16; NUM_BUCKETS];
        for slot in &mut out_biases {
            *slot = read_i16(RAW_NNUE, &mut offset);
        }

        assert_eq!(offset, WEIGHT_BYTES);
        let padding = &RAW_NNUE[offset..EXPECTED_BIN_BYTES];
        assert_eq!(padding.len(), PADDING_BYTES);
        assert!(
            padding.iter().all(|&b| b == 0)
                || padding
                    .iter()
                    .enumerate()
                    .all(|(i, &b)| b == b"bullet"[i % 6]),
            "invalid 48-byte alignment padding in antigravity_nnue_v06_256_b8.bin"
        );

        Self {
            ft_weights,
            ft_biases,
            out_weights_stm,
            out_weights_nstm,
            out_biases,
        }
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

#[inline(always)]
pub const fn white_feature(piece: usize, sq: usize) -> usize {
    piece * 64 + sq
}

#[inline(always)]
pub const fn black_feature(piece: usize, sq: usize) -> usize {
    let flipped_piece = if piece < 6 { piece + 6 } else { piece - 6 };
    flipped_piece * 64 + (sq ^ 56)
}

#[inline(always)]
fn add1_sub1_slice(
    src: &[i16; HIDDEN],
    dst: &mut [i16; HIDDEN],
    a1: &[i16; HIDDEN],
    s1: &[i16; HIDDEN],
) {
    for ((d, &s), (&a1, &s1)) in dst
        .iter_mut()
        .zip(src.iter())
        .zip(a1.iter().zip(s1.iter()))
    {
        *d = s.wrapping_add(a1).wrapping_sub(s1);
    }
}

#[inline(always)]
fn add1_sub2_slice(
    src: &[i16; HIDDEN],
    dst: &mut [i16; HIDDEN],
    a1: &[i16; HIDDEN],
    s1: &[i16; HIDDEN],
    s2: &[i16; HIDDEN],
) {
    for (((d, &s), &a1), (&s1, &s2)) in dst
        .iter_mut()
        .zip(src.iter())
        .zip(a1.iter())
        .zip(s1.iter().zip(s2.iter()))
    {
        *d = s.wrapping_add(a1).wrapping_sub(s1).wrapping_sub(s2);
    }
}

#[inline(always)]
fn add2_sub2_slice(
    src: &[i16; HIDDEN],
    dst: &mut [i16; HIDDEN],
    a1: &[i16; HIDDEN],
    s1: &[i16; HIDDEN],
    a2: &[i16; HIDDEN],
    s2: &[i16; HIDDEN],
) {
    for (((d, &s), (&a1, &s1)), (&a2, &s2)) in dst
        .iter_mut()
        .zip(src.iter())
        .zip(a1.iter().zip(s1.iter()))
        .zip(a2.iter().zip(s2.iter()))
    {
        *d = s
            .wrapping_add(a1)
            .wrapping_sub(s1)
            .wrapping_add(a2)
            .wrapping_sub(s2);
    }
}

#[inline]
pub fn update_add1_sub1(
    src: &Accumulator,
    dst: &mut Accumulator,
    add1: (usize, usize),
    sub1: (usize, usize),
) {
    let net = network();
    add1_sub1_slice(
        &src.white.0,
        &mut dst.white.0,
        &net.ft_weights[white_feature(add1.0, add1.1)].0,
        &net.ft_weights[white_feature(sub1.0, sub1.1)].0,
    );
    add1_sub1_slice(
        &src.black.0,
        &mut dst.black.0,
        &net.ft_weights[black_feature(add1.0, add1.1)].0,
        &net.ft_weights[black_feature(sub1.0, sub1.1)].0,
    );
}

#[inline]
pub fn update_add1_sub2(
    src: &Accumulator,
    dst: &mut Accumulator,
    add1: (usize, usize),
    sub1: (usize, usize),
    sub2: (usize, usize),
) {
    let net = network();
    add1_sub2_slice(
        &src.white.0,
        &mut dst.white.0,
        &net.ft_weights[white_feature(add1.0, add1.1)].0,
        &net.ft_weights[white_feature(sub1.0, sub1.1)].0,
        &net.ft_weights[white_feature(sub2.0, sub2.1)].0,
    );
    add1_sub2_slice(
        &src.black.0,
        &mut dst.black.0,
        &net.ft_weights[black_feature(add1.0, add1.1)].0,
        &net.ft_weights[black_feature(sub1.0, sub1.1)].0,
        &net.ft_weights[black_feature(sub2.0, sub2.1)].0,
    );
}

#[inline]
pub fn update_add2_sub2(
    src: &Accumulator,
    dst: &mut Accumulator,
    add1: (usize, usize),
    sub1: (usize, usize),
    add2: (usize, usize),
    sub2: (usize, usize),
) {
    let net = network();
    add2_sub2_slice(
        &src.white.0,
        &mut dst.white.0,
        &net.ft_weights[white_feature(add1.0, add1.1)].0,
        &net.ft_weights[white_feature(sub1.0, sub1.1)].0,
        &net.ft_weights[white_feature(add2.0, add2.1)].0,
        &net.ft_weights[white_feature(sub2.0, sub2.1)].0,
    );
    add2_sub2_slice(
        &src.black.0,
        &mut dst.black.0,
        &net.ft_weights[black_feature(add1.0, add1.1)].0,
        &net.ft_weights[black_feature(sub1.0, sub1.1)].0,
        &net.ft_weights[black_feature(add2.0, add2.1)].0,
        &net.ft_weights[black_feature(sub2.0, sub2.1)].0,
    );
}

#[inline]
pub fn apply_dirty(src: &Accumulator, dst: &mut Accumulator, dirty: DirtyPiece) {
    match dirty {
        DirtyPiece::None => {
            *dst = *src;
        }
        DirtyPiece::Add1Sub1 { add1, sub1 } => {
            update_add1_sub1(
                src,
                dst,
                (add1.0 as usize, add1.1 as usize),
                (sub1.0 as usize, sub1.1 as usize),
            );
        }
        DirtyPiece::Add1Sub2 { add1, sub1, sub2 } => {
            update_add1_sub2(
                src,
                dst,
                (add1.0 as usize, add1.1 as usize),
                (sub1.0 as usize, sub1.1 as usize),
                (sub2.0 as usize, sub2.1 as usize),
            );
        }
        DirtyPiece::Add2Sub2 {
            add1,
            sub1,
            add2,
            sub2,
        } => {
            update_add2_sub2(
                src,
                dst,
                (add1.0 as usize, add1.1 as usize),
                (sub1.0 as usize, sub1.1 as usize),
                (add2.0 as usize, add2.1 as usize),
                (sub2.0 as usize, sub2.1 as usize),
            );
        }
    }
}

const QA_I64: i64 = QA as i64;
const QB_I64: i64 = QB as i64;
const OUTPUT_DENOM: i64 = QA_I64 * QA_I64 * QB_I64;
const MAX_NNUE_EVAL: i64 = 28_000;

#[inline]
fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i64 {
    let mut sum: i64 = 0;
    for (&a, &w) in acc.iter().zip(weights.iter()) {
        let v = a.clamp(0, QA as i16) as i32;
        sum += ((v * v) * (w as i32)) as i64;
    }
    sum
}

#[inline(always)]
pub fn output_bucket(all_occupied: Bitboard) -> usize {
    let piece_count = all_occupied.count_ones() as usize;
    (piece_count.saturating_sub(2) / 4).min(NUM_BUCKETS - 1)
}

#[inline]
pub fn evaluate_accumulator(acc: &Accumulator, side_to_move: Color, bucket: usize) -> i32 {
    let net = network();
    let (stm, nstm) = match side_to_move {
        Color::White => (&acc.white.0, &acc.black.0),
        Color::Black => (&acc.black.0, &acc.white.0),
    };
    let sum = screlu_dot(stm, &net.out_weights_stm[bucket].0)
        + screlu_dot(nstm, &net.out_weights_nstm[bucket].0);
    let nnue_cp = ((sum + (net.out_biases[bucket] as i64) * QA_I64) * SCALE / OUTPUT_DENOM) as i32;
    nnue_cp.clamp(-(MAX_NNUE_EVAL as i32), MAX_NNUE_EVAL as i32)
}

#[inline]
pub fn materialize_accumulator(board: &mut Board) {
    let target = board.acc_ply;
    if board.acc_meta[target].computed {
        return;
    }

    let mut base = target;
    while !board.acc_meta[base].computed {
        base -= 1;
    }

    if board.acc_stack.len() <= target {
        board.acc_stack.resize(target + 1, Accumulator::zeroed());
    }

    for p in base..target {
        let dirty = board.acc_meta[p + 1].dirty;
        let (left, right) = board.acc_stack.split_at_mut(p + 1);
        apply_dirty(&left[p], &mut right[0], dirty);
        board.acc_meta[p + 1].computed = true;
    }
}

#[inline(always)]
pub fn evaluate_board(board: &mut Board) -> i32 {
    if !board.acc_meta[board.acc_ply].computed {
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

    fn screlu_dot_ref_i64(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i64 {
        let mut sum: i64 = 0;
        for i in 0..HIDDEN {
            let v = (acc[i] as i32).clamp(0, QA);
            let sq = (v * v) as i64;
            sum += sq * (weights[i] as i64);
        }
        sum
    }

    fn evaluate_accumulator_ref_i64(acc: &Accumulator, side_to_move: Color, bucket: usize) -> i32 {
        let net = network();
        let (stm, nstm) = match side_to_move {
            Color::White => (&acc.white.0, &acc.black.0),
            Color::Black => (&acc.black.0, &acc.white.0),
        };
        let sum = screlu_dot_ref_i64(stm, &net.out_weights_stm[bucket].0)
            + screlu_dot_ref_i64(nstm, &net.out_weights_nstm[bucket].0);
        let nnue_cp =
            ((sum + (net.out_biases[bucket] as i64) * QA_I64) * SCALE / OUTPUT_DENOM) as i32;
        nnue_cp.clamp(-(MAX_NNUE_EVAL as i32), MAX_NNUE_EVAL as i32)
    }

    #[test]
    fn nnue_startpos_and_material_sanity() {
        bitboard::init();
        init();

        assert_eq!(HIDDEN, 256);
        assert_eq!(NUM_BUCKETS, 8);
        assert_eq!(RAW_NNUE.len(), 401_984);

        let mut start = Board::startpos();
        let start_eval = evaluate_board(&mut start);
        assert!(
            (-50..=50).contains(&start_eval),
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
        let extremes = [0i16, 255, -1000, 5000];
        for val in extremes {
            let acc = Accumulator {
                white: Aligned256([val; HIDDEN]),
                black: Aligned256([val; HIDDEN]),
            };
            for bucket in 0..NUM_BUCKETS {
                assert_eq!(
                    evaluate_accumulator(&acc, Color::White, bucket),
                    evaluate_accumulator_ref_i64(&acc, Color::White, bucket)
                );
                assert_eq!(
                    evaluate_accumulator(&acc, Color::Black, bucket),
                    evaluate_accumulator_ref_i64(&acc, Color::Black, bucket)
                );
            }
        }

        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        for iter in 0..500 {
            let mut acc = Accumulator::zeroed();
            for i in 0..HIDDEN {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                acc.white.0[i] = ((seed % 4001) as i32 - 2000) as i16;
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                acc.black.0[i] = ((seed % 4001) as i32 - 2000) as i16;
            }
            let bucket = iter % NUM_BUCKETS;
            assert_eq!(
                evaluate_accumulator(&acc, Color::White, bucket),
                evaluate_accumulator_ref_i64(&acc, Color::White, bucket)
            );
            assert_eq!(
                evaluate_accumulator(&acc, Color::Black, bucket),
                evaluate_accumulator_ref_i64(&acc, Color::Black, bucket)
            );
        }
    }

    fn verify_lazy_tree(board: &mut Board, depth: u8, eval_at_interior: bool) {
        if depth == 0 || eval_at_interior {
            let eval = evaluate_board(board);
            let fresh = Accumulator::from_pieces(&board.pieces);
            let bucket = output_bucket(board.all_occupied);
            assert!(board.acc_meta[board.acc_ply].computed);
            assert_eq!(
                board.acc_stack[board.acc_ply], fresh,
                "lazy accumulator mismatch at FEN {}",
                board.to_fen()
            );
            assert_eq!(
                eval,
                evaluate_accumulator_ref_i64(&fresh, board.side_to_move, bucket)
            );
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
            assert!(!board.acc_meta[board.acc_ply].computed);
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
        ];

        for (fen, depth) in cases {
            let mut board = Board::from_fen(fen).expect("valid fen");
            verify_lazy_tree(&mut board, depth, false);
        }
    }

    #[test]
    fn python_contract_and_special_moves_accumulator_integrity() {
        use crate::types::{Piece, A1, A8, H1, H8};

        bitboard::init();
        init();

        // 1. Piece & Square index contract matching Python training script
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
        assert_eq!(white_feature(Piece::WhitePawn as usize, 12), 12);
        assert_eq!(black_feature(Piece::WhitePawn as usize, 12), 6 * 64 + (12 ^ 56));
        assert_eq!(black_feature(Piece::BlackQueen as usize, 59), 4 * 64 + (59 ^ 56));

        // 2. Color-flipped vertical-mirror symmetry & Black STM positive Queen-up sign
        let mut asym_w =
            Board::from_fen("2krr3/p1p1bpp1/b1n1pn1p/7P/2pP3R/P1N1PN2/3BBPP1/2R1K3 w - - 6 17")
                .expect("valid fen");
        let mut asym_b =
            Board::from_fen("2r1k3/3bbpp1/p1n1pn2/2Pp3r/7p/B1N1PN1P/P1P1BPP1/2KRR3 b - - 6 17")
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

        // 3. Explicit sequence exercising O-O, O-O-O, EP, quiet promotion, capture promotion, null move
        let mut oo_board =
            Board::from_fen("r3k2r/8/8/5p2/8/8/8/R3K2R w KQkq - 0 1").expect("valid fen");
        let mut oo_moves = Vec::new();
        for uci in ["e1g1", "e8g8"] {
            let mut list = MoveList::new();
            generate_moves(&oo_board, &mut list);
            let mv = list
                .as_slice()
                .iter()
                .copied()
                .find(|m| m.to_uci() == uci)
                .unwrap_or_else(|| panic!("move {} not legal", uci));
            oo_board.make_move(mv);
            oo_moves.push(mv);
            let eval = evaluate_board(&mut oo_board);
            let fresh = Accumulator::from_pieces(&oo_board.pieces);
            let bucket = output_bucket(oo_board.all_occupied);
            assert_eq!(oo_board.acc_stack[oo_board.acc_ply], fresh);
            assert_eq!(eval, evaluate_accumulator(&fresh, oo_board.side_to_move, bucket));
        }
        for mv in oo_moves.into_iter().rev() {
            oo_board.unmake_move(mv);
        }
        assert_eq!(
            oo_board.acc_stack[oo_board.acc_ply],
            Accumulator::from_pieces(&oo_board.pieces)
        );

        let mut special =
            Board::from_fen("r3k2r/P7/8/8/3P4/8/p7/R3K2R w KQkq - 0 1").expect("valid fen");
        let mut played = Vec::new();
        for uci in ["e1c1", "e8c8", "a7a8n", "a2a1q"] {
            let mut list = MoveList::new();
            generate_moves(&special, &mut list);
            let mv = list
                .as_slice()
                .iter()
                .copied()
                .find(|m| m.to_uci() == uci)
                .unwrap_or_else(|| panic!("move {} not legal", uci));
            special.make_move(mv);
            played.push(mv);
            let eval = evaluate_board(&mut special);
            let fresh = Accumulator::from_pieces(&special.pieces);
            let bucket = output_bucket(special.all_occupied);
            assert_eq!(special.acc_stack[special.acc_ply], fresh);
            assert_eq!(eval, evaluate_accumulator(&fresh, special.side_to_move, bucket));
        }
        for mv in played.into_iter().rev() {
            special.unmake_move(mv);
        }
        assert_eq!(
            special.acc_stack[special.acc_ply],
            Accumulator::from_pieces(&special.pieces)
        );

        // En-passant + Null move test
        let mut ep_board = Board::from_fen("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1").expect("valid");
        let mut l_ep = MoveList::new();
        generate_moves(&ep_board, &mut l_ep);
        let ep_mv = l_ep
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "d5e6")
            .expect("d5e6 legal");
        ep_board.make_move(ep_mv);
        assert_eq!(
            evaluate_board(&mut ep_board),
            evaluate_accumulator(
                &Accumulator::from_pieces(&ep_board.pieces),
                ep_board.side_to_move,
                output_bucket(ep_board.all_occupied)
            )
        );
        ep_board.make_null_move();
        assert_eq!(
            evaluate_board(&mut ep_board),
            evaluate_accumulator(
                &Accumulator::from_pieces(&ep_board.pieces),
                ep_board.side_to_move,
                output_bucket(ep_board.all_occupied)
            )
        );
        ep_board.unmake_null_move();
        ep_board.unmake_move(ep_mv);
        assert_eq!(
            ep_board.acc_stack[ep_board.acc_ply],
            Accumulator::from_pieces(&ep_board.pieces)
        );

        // Capture-promotion test
        let mut cp_board = Board::from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1").expect("valid");
        let mut l_cp = MoveList::new();
        generate_moves(&cp_board, &mut l_cp);
        let cp_mv = l_cp
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "a7b8q")
            .expect("a7b8q legal");
        cp_board.make_move(cp_mv);
        assert_eq!(
            evaluate_board(&mut cp_board),
            evaluate_accumulator(
                &Accumulator::from_pieces(&cp_board.pieces),
                cp_board.side_to_move,
                output_bucket(cp_board.all_occupied)
            )
        );
        cp_board.unmake_move(cp_mv);
        assert_eq!(
            cp_board.acc_stack[cp_board.acc_ply],
            Accumulator::from_pieces(&cp_board.pieces)
        );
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

        // 2. K+Q vs K and K+R vs K (bucket 0)
        let mut kqk_w = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").expect("valid fen");
        let mut kqk_b = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1").expect("valid fen");
        assert_eq!(output_bucket(kqk_w.all_occupied), 0);
        let kqk_w_eval = evaluate_board(&mut kqk_w);
        let kqk_b_eval = evaluate_board(&mut kqk_b);
        assert!(kqk_w_eval > 700, "expected K+Q vs K (w) > 700, got {}", kqk_w_eval);
        assert!(kqk_b_eval < -700, "expected K+Q vs K (b) < -700, got {}", kqk_b_eval);

        let mut krk_w = Board::from_fen("4k3/8/8/8/8/8/8/3RK3 w - - 0 1").expect("valid fen");
        let mut krk_b = Board::from_fen("4k3/8/8/8/8/8/8/3RK3 b - - 0 1").expect("valid fen");
        assert_eq!(output_bucket(krk_w.all_occupied), 0);
        let krk_w_eval = evaluate_board(&mut krk_w);
        let krk_b_eval = evaluate_board(&mut krk_b);
        assert!(krk_w_eval > 500, "expected K+R vs K (w) > 500, got {}", krk_w_eval);
        assert!(krk_b_eval < -500, "expected K+R vs K (b) < -500, got {}", krk_b_eval);

        // 3. Bare 3-piece e7 -> e8=Q promotion (bucket 0)
        let mut bare_promo =
            Board::from_fen("8/4P2k/8/8/8/8/8/4K3 w - - 0 1").expect("valid fen");
        let bare_before = evaluate_board(&mut bare_promo);
        assert!(bare_before > 400, "expected bare e7 > 400, got {}", bare_before);

        let mut list = MoveList::new();
        generate_moves(&bare_promo, &mut list);
        let mv = list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "e7e8q")
            .expect("e7e8q legal");
        bare_promo.make_move(mv);
        let bare_after_b = evaluate_board(&mut bare_promo);
        assert_eq!(
            bare_promo.acc_stack[bare_promo.acc_ply],
            Accumulator::from_pieces(&bare_promo.pieces)
        );
        assert!(
            bare_after_b < -700 && -bare_after_b > bare_before,
            "expected winning e8=Q (b) < -700 and stronger than e7 ({}), got {}",
            bare_before,
            bare_after_b
        );
        bare_promo.unmake_move(mv);
        assert_eq!(
            bare_promo.acc_stack[bare_promo.acc_ply],
            Accumulator::from_pieces(&bare_promo.pieces)
        );

        let mut bare_after_w_board =
            Board::from_fen("4Q3/7k/8/8/8/8/8/4K3 w - - 0 1").expect("valid fen");
        let bare_after_w = evaluate_board(&mut bare_after_w_board);
        assert!(bare_after_w > 800, "expected e8=Q (w) > 800, got {}", bare_after_w);

        // 4. Pawn endgame e7 -> e8=Q promotion (bucket 1)
        let mut pawn_eg =
            Board::from_fen("6k1/4P2p/6p1/8/8/6P1/5P1P/6K1 w - - 0 1").expect("valid fen");
        assert_eq!(output_bucket(pawn_eg.all_occupied), 1);
        let mut eg_list = MoveList::new();
        generate_moves(&pawn_eg, &mut eg_list);
        let eg_mv = eg_list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.to_uci() == "e7e8q")
            .expect("e7e8q legal");
        pawn_eg.make_move(eg_mv);
        let eg_after_b = evaluate_board(&mut pawn_eg);
        assert!(
            -eg_after_b > 1500,
            "expected winning White advantage after pawn-endgame e7e8q, got {}",
            -eg_after_b
        );
    }
}
