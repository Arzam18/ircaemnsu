//! Perft, Divide, Zobrist incremental verification, and standard benchmark suite.

use std::time::Instant;

use crate::board::Board;
use crate::movegen::generate_moves;
use crate::types::MoveList;

pub fn perft(board: &mut Board, depth: u8) -> u64 {
    if depth == 0 {
        return 1;
    }

    let mut list = MoveList::new();
    generate_moves(board, &mut list);

    if depth == 1 {
        return list.len() as u64;
    }

    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        board.make_move(mv);
        nodes += perft(board, depth - 1);
        board.unmake_move(mv);
    }
    nodes
}

pub fn divide(board: &mut Board, depth: u8) -> u64 {
    let mut list = MoveList::new();
    generate_moves(board, &mut list);

    let mut entries: Vec<(String, u64)> = Vec::with_capacity(list.len());
    let mut total = 0u64;

    for &mv in list.as_slice() {
        let count = if depth <= 1 {
            1
        } else {
            board.make_move(mv);
            let c = perft(board, depth - 1);
            board.unmake_move(mv);
            c
        };
        total += count;
        entries.push((mv.to_uci(), count));
    }

    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (uci, count) in &entries {
        println!("{}: {}", uci, count);
    }
    println!("\nMoves: {} | Nodes: {}", entries.len(), total);
    total
}

/// Recursively verifies incremental Zobrist hashing, bitboard/mailbox consistency,
/// and exact `make_move` / `unmake_move` round-trip restoration at every node.
pub fn verify_zobrist_and_unmake(board: &mut Board, depth: u8) -> u64 {
    board
        .verify_consistency()
        .expect("board consistency failed");

    if depth == 0 {
        return 1;
    }

    let snapshot_fen = board.to_fen();
    let snapshot_hash = board.hash;
    let snapshot_pieces = board.pieces;
    let snapshot_occ = board.occupancies;
    let snapshot_mailbox = board.mailbox;

    let mut list = MoveList::new();
    generate_moves(board, &mut list);

    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        board.make_move(mv);
        nodes += verify_zobrist_and_unmake(board, depth - 1);
        board.unmake_move(mv);

        assert_eq!(board.hash, snapshot_hash, "hash not restored after unmake of {}", mv.to_uci());
        assert_eq!(board.pieces, snapshot_pieces, "pieces not restored after unmake of {}", mv.to_uci());
        assert_eq!(board.occupancies, snapshot_occ, "occupancies not restored after unmake of {}", mv.to_uci());
        assert_eq!(board.mailbox, snapshot_mailbox, "mailbox not restored after unmake of {}", mv.to_uci());
        assert_eq!(board.to_fen(), snapshot_fen, "FEN not restored after unmake of {}", mv.to_uci());
    }
    nodes
}

pub struct PerftCase {
    pub name: &'static str,
    pub fen: &'static str,
    pub depth: u8,
    pub expected: u64,
}

pub const PERFT_SUITE: &[PerftCase] = &[
    PerftCase {
        name: "Startpos (Depth 1)",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        depth: 1,
        expected: 20,
    },
    PerftCase {
        name: "Startpos (Depth 2)",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        depth: 2,
        expected: 400,
    },
    PerftCase {
        name: "Startpos (Depth 3)",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        depth: 3,
        expected: 8_902,
    },
    PerftCase {
        name: "Startpos (Depth 4)",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        depth: 4,
        expected: 197_281,
    },
    PerftCase {
        name: "Startpos (Depth 5)",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        depth: 5,
        expected: 4_865_609,
    },
    PerftCase {
        name: "Startpos (Depth 6)",
        fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        depth: 6,
        expected: 119_060_324,
    },
    PerftCase {
        name: "Kiwipete (Depth 4)",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        depth: 4,
        expected: 4_085_603,
    },
    PerftCase {
        name: "Kiwipete (Depth 5)",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        depth: 5,
        expected: 193_690_690,
    },
    PerftCase {
        name: "Position 3 - EP & Pin (Depth 6)",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        depth: 6,
        expected: 11_030_083,
    },
    PerftCase {
        name: "Position 3 - EP & Pin (Depth 7)",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        depth: 7,
        expected: 178_633_661,
    },
    PerftCase {
        name: "Position 4 - Promo & Castle (Depth 5)",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        depth: 5,
        expected: 15_833_292,
    },
    PerftCase {
        name: "Position 4 Mirrored (Depth 5)",
        fen: "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        depth: 5,
        expected: 15_833_292,
    },
    PerftCase {
        name: "Position 5 - Edwards (Depth 5)",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        depth: 5,
        expected: 89_941_194,
    },
    PerftCase {
        name: "Position 6 - Edwards Alt (Depth 5)",
        fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        depth: 5,
        expected: 164_075_551,
    },
];

pub fn run_perft_suite() -> bool {
    println!("================================================================================");
    println!("{:<36} | {:>13} | {:>13} | {:>9} | {}", "Test Case", "Nodes", "Expected", "Time(ms)", "Status");
    println!("--------------------------------------------------------------------------------");

    let mut all_passed = true;
    let mut total_nodes: u64 = 0;
    let suite_start = Instant::now();

    for case in PERFT_SUITE {
        let mut board = Board::from_fen(case.fen).expect("valid test FEN");
        let start = Instant::now();
        let nodes = perft(&mut board, case.depth);
        let elapsed = start.elapsed();
        let ms = elapsed.as_secs_f64() * 1000.0;

        total_nodes += nodes;
        let ok = nodes == case.expected;
        if !ok {
            all_passed = false;
        }
        let status = if ok { "PASS" } else { "FAIL" };
        println!(
            "{:<36} | {:>13} | {:>13} | {:>9.2} | {}",
            case.name, nodes, case.expected, ms, status
        );
    }

    let total_secs = suite_start.elapsed().as_secs_f64();
    let nps = if total_secs > 0.0 {
        (total_nodes as f64) / total_secs
    } else {
        0.0
    };
    let mnps = nps / 1_000_000.0;

    println!("================================================================================");
    println!(
        "Total Nodes: {} | Elapsed: {:.3}s | Speed: {:.0} NPS ({:.2} MNPS)",
        total_nodes, total_secs, nps, mnps
    );
    println!(
        "Result: {}",
        if all_passed {
            "ALL TESTS PASSED (100% MATCH)"
        } else {
            "SOME TESTS FAILED"
        }
    );
    all_passed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::{
        bishop_attacks, bishop_attacks_slow, init, rook_attacks, rook_attacks_slow,
    };

    #[test]
    fn magic_bitboards_match_slow_reference() {
        init();
        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        for sq in 0..64 {
            assert_eq!(rook_attacks(sq, 0), rook_attacks_slow(sq, 0));
            assert_eq!(bishop_attacks(sq, 0), bishop_attacks_slow(sq, 0));
            assert_eq!(rook_attacks(sq, !0u64), rook_attacks_slow(sq, !0u64));
            assert_eq!(bishop_attacks(sq, !0u64), bishop_attacks_slow(sq, !0u64));

            for _ in 0..200 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let occ = state;
                assert_eq!(
                    rook_attacks(sq, occ),
                    rook_attacks_slow(sq, occ),
                    "rook mismatch at sq {}",
                    sq
                );
                assert_eq!(
                    bishop_attacks(sq, occ),
                    bishop_attacks_slow(sq, occ),
                    "bishop mismatch at sq {}",
                    sq
                );
            }
        }
    }

    #[test]
    fn fen_round_trip_and_zobrist_invariance() {
        init();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];

        for fen in fens {
            let mut board = Board::from_fen(fen).expect("valid FEN");
            assert_eq!(board.to_fen(), fen);
            verify_zobrist_and_unmake(&mut board, 3);
        }
    }

    #[test]
    fn perft_quick_accuracy() {
        init();
        let quick_cases = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197_281),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97_862),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43_238),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333),
            ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 4, 422_333),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
            ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89_890),
        ];

        for (fen, depth, expected) in quick_cases {
            let mut board = Board::from_fen(fen).expect("valid FEN");
            assert_eq!(perft(&mut board, depth), expected, "failed for {}", fen);
        }
    }
}
