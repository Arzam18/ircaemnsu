#![forbid(unsafe_code)]

pub mod bench;
pub mod bitboard;
pub mod board;
pub mod datagen;
pub mod eval;
pub mod movegen;
pub mod movepicker;
pub mod nnue;
pub mod params;
pub mod perft;
pub mod search;
pub mod see;
pub mod time;
pub mod tt;
pub mod types;
pub mod uci;
pub mod zobrist;

use std::env;
use std::process;
use std::time::Instant;

use board::Board;
use perft::{divide, perft, run_perft_suite, verify_zobrist_and_unmake};

fn main() {
    let init_start = Instant::now();
    bitboard::init();
    nnue::init();
    let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;

    let args: Vec<String> = env::args().collect();
    if args.len() == 1 {
        uci::uci_loop();
        return;
    }

    match args[1].as_str() {
        "--perft" => {
            println!("Magic Bitboards initialized in {:.3} ms\n", init_ms);

            let mut startpos = Board::startpos();
            println!("=== Starting Position ===");
            startpos.print_ascii();

            println!("\n=== Divide(2) on Startpos ===");
            divide(&mut startpos, 2);

            println!("\n=== Incremental Zobrist & Unmake Integrity Check (Depth 3) ===");
            let z1 = verify_zobrist_and_unmake(&mut startpos, 3);
            let mut kiwipete = Board::from_fen(
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            )
            .expect("valid kiwipete FEN");
            let z2 = verify_zobrist_and_unmake(&mut kiwipete, 3);
            println!(
                "Verified {} nodes (Startpos + Kiwipete): 100% hash & unmake match.\n",
                z1 + z2
            );

            println!("=== Standard Perft Test Suite ===");
            if !run_perft_suite() {
                process::exit(1);
            }
        }
        "perft" if args.len() >= 4 => {
            let fen = &args[2];
            let depth: u8 = args[3].parse().expect("valid depth");
            let mut board = Board::from_fen(fen).expect("valid FEN");
            board.print_ascii();
            let start = Instant::now();
            let nodes = perft(&mut board, depth);
            let secs = start.elapsed().as_secs_f64();
            println!(
                "perft({}) = {} ({:.3}s, {:.2} MNPS)",
                depth,
                nodes,
                secs,
                (nodes as f64) / secs / 1_000_000.0
            );
        }
        "divide" if args.len() >= 4 => {
            let fen = &args[2];
            let depth: u8 = args[3].parse().expect("valid depth");
            let mut board = Board::from_fen(fen).expect("valid FEN");
            board.print_ascii();
            divide(&mut board, depth);
        }
        "--datagen" => {
            let mut cfg = datagen::DatagenConfig::default();
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--games" if i + 1 < args.len() => {
                        cfg.games = args[i + 1].parse().unwrap_or_else(|_| {
                            eprintln!("Invalid --games value: {}", args[i + 1]);
                            process::exit(1);
                        });
                        i += 2;
                    }
                    "--nodes" if i + 1 < args.len() => {
                        cfg.nodes = args[i + 1].parse().unwrap_or_else(|_| {
                            eprintln!("Invalid --nodes value: {}", args[i + 1]);
                            process::exit(1);
                        });
                        i += 2;
                    }
                    "--threads" if i + 1 < args.len() => {
                        cfg.threads = args[i + 1].parse().unwrap_or_else(|_| {
                            eprintln!("Invalid --threads value: {}", args[i + 1]);
                            process::exit(1);
                        });
                        i += 2;
                    }
                    "--out" if i + 1 < args.len() => {
                        cfg.out_path = args[i + 1].clone();
                        i += 2;
                    }
                    other => {
                        eprintln!(
                            "Unknown or incomplete datagen option '{}'\nUsage: antigravity_chess --datagen [--games N] [--nodes M] [--threads T] [--out FILE]",
                            other
                        );
                        process::exit(1);
                    }
                }
            }
            if let Err(e) = datagen::run_datagen(cfg) {
                eprintln!("Datagen failed: {}", e);
                process::exit(1);
            }
        }
        "bench" | "--bench" => {
            bench::run_bench();
        }
        _ => {
            eprintln!(
                "Usage:\n  antigravity_chess                  (UCI mode)\n  antigravity_chess bench            (Run fixed-depth benchmark suite)\n  antigravity_chess --perft          (Full Perft validation suite)\n  antigravity_chess --datagen [--games 1000] [--nodes 5000] [--threads 4] [--out datagen.txt]\n  antigravity_chess perft \"<FEN>\" <depth>\n  antigravity_chess divide \"<FEN>\" <depth>"
            );
            process::exit(1);
        }
    }
}
