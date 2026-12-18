//! Built-in fixed-depth benchmark suite across openings, middlegames, and endgames.

use std::io::{self, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::board::Board;
use crate::search::{SearchLimits, Searcher};

pub const BENCH_DEPTH: u8 = 10;

pub const BENCH_FENS: [&str; 18] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r1bqk2r/pp2bppp/2n1pn2/2pp4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w kq - 0 7",
    "rnbq1rk1/pp2ppbp/3p1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 8",
    "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N1P/PP1P1PP1/RNBQR1K1 b - - 0 9",
    "2rq1rk1/pb1nbppp/1p2pn2/3p4/2PP4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 0 10",
    "r2q1rk1/1b2bppp/p1n1pn2/1pp5/4P3/1BN1BN2/PPP1QPPP/R2R2K1 w - - 0 12",
    "2kr3r/ppp2ppp/2n1b3/3qP3/3P4/2PB1N2/P4PPP/R2Q1RK1 b - - 0 13",
    "3r2k1/pp3ppp/2n1b3/2p5/4P3/2N2N2/PPP2PPP/3R2K1 w - - 0 15",
    "8/5pk1/4p1p1/3pP1P1/3P4/2r2N2/5PP1/3R2K1 b - - 0 30",
    "8/2k2p2/4p1p1/3pP1P1/3P1K2/8/1r4P1/3R4 w - - 0 36",
    "5k2/pp3pp1/4p2p/3pP3/3P1B2/2P2K2/PP4PP/4b3 w - - 0 28",
    "6k1/5pp1/4p2p/8/3Q4/6P1/5P1P/3q2K1 w - - 0 34",
];

pub fn run_bench() -> (u64, u128, u64) {
    let mut searcher = Searcher::new(16);
    searcher.set_threads(1);
    let stop = AtomicBool::new(false);
    let limits = SearchLimits {
        depth: Some(BENCH_DEPTH),
        ..Default::default()
    };

    let mut total_nodes: u64 = 0;
    let mut total_duration = Duration::ZERO;

    for (idx, fen) in BENCH_FENS.iter().enumerate() {
        searcher.clear();
        let mut board = Board::from_fen(fen).expect("valid bench FEN");
        let start = Instant::now();
        let (mv, score) = searcher.search(&mut board, &limits, &stop, false);
        let dt = start.elapsed();
        total_duration += dt;
        total_nodes += searcher.nodes;
        println!(
            "Bench [{:2}/{}] depth {} bestmove {} score {:6} nodes {:9} time {:5} ms",
            idx + 1,
            BENCH_FENS.len(),
            BENCH_DEPTH,
            mv.to_uci(),
            score,
            searcher.nodes,
            dt.as_millis()
        );
    }

    let total_ms = total_duration.as_millis();
    let nps = if total_duration.as_secs_f64() > 0.0 {
        (total_nodes as f64 / total_duration.as_secs_f64()) as u64
    } else {
        0
    };

    println!("===========================");
    println!("Total time (ms) : {}", total_ms);
    println!("Nodes searched  : {}", total_nodes);
    println!("Nodes/second    : {}", nps);
    let _ = io::stdout().flush();

    (total_nodes, total_ms, nps)
}
