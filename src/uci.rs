//! Standard Universal Chess Interface (UCI) loop and command parser.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use crate::board::Board;
use crate::eval::evaluate;
use crate::movegen::generate_moves;
use crate::params::WORKER_STACK_SIZE;
use crate::perft::perft;
use crate::search::{
    SearchLimits, Searcher, DEFAULT_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS, MAX_THREADS,
};
use crate::tt::DEFAULT_TT_MB;
use crate::types::{parse_uci_move, MoveList};

const ENGINE_NAME: &str = "Antigravity Chess 0.8.10";
const ENGINE_AUTHOR: &str = "Antigravity";

struct UciState {
    board: Board,
    searcher: Arc<Mutex<Searcher>>,
    stop_flag: Arc<AtomicBool>,
    search_thread: Option<JoinHandle<()>>,
}

impl UciState {
    fn new() -> Self {
        Self {
            board: Board::startpos(),
            searcher: Arc::new(Mutex::new(Searcher::new(DEFAULT_TT_MB))),
            stop_flag: Arc::new(AtomicBool::new(false)),
            search_thread: None,
        }
    }

    fn wait_for_search(&mut self, stop_now: bool) {
        if stop_now {
            self.stop_flag.store(true, Ordering::Relaxed);
        }
        if let Some(handle) = self.search_thread.take() {
            let _ = handle.join();
        }
    }

    fn handle_position(&mut self, tokens: &[&str]) {
        self.wait_for_search(true);

        if tokens.is_empty() {
            return;
        }

        let mut idx = 0usize;
        let new_board = if tokens[idx] == "startpos" {
            idx += 1;
            Ok(Board::startpos())
        } else if tokens[idx] == "fen" {
            idx += 1;
            let start = idx;
            while idx < tokens.len() && tokens[idx] != "moves" {
                idx += 1;
            }
            let fen = tokens[start..idx].join(" ");
            Board::from_fen(&fen)
        } else {
            return;
        };

        let mut board = match new_board {
            Ok(b) => b,
            Err(e) => {
                eprintln!("info string invalid position: {}", e);
                return;
            }
        };

        if idx < tokens.len() && tokens[idx] == "moves" {
            idx += 1;
            while idx < tokens.len() {
                let uci_mv = tokens[idx];
                let mut list = MoveList::new();
                generate_moves(&board, &mut list);
                let found = parse_uci_move(uci_mv).and_then(|(from, to, promo)| {
                    list.as_slice()
                        .iter()
                        .copied()
                        .find(|m| m.matches_uci_parts(from, to, promo))
                });
                if let Some(mv) = found {
                    board.make_move(mv);
                } else {
                    eprintln!("info string illegal move ignored: {}", uci_mv);
                    break;
                }
                idx += 1;
            }
        }

        self.board = board;
    }

    fn handle_setoption(&mut self, tokens: &[&str]) {
        self.wait_for_search(true);

        let mut name_parts: Vec<&str> = Vec::new();
        let mut value_parts: Vec<&str> = Vec::new();
        let mut mode = 0u8;

        for &tok in tokens {
            if tok.eq_ignore_ascii_case("name") {
                mode = 1;
            } else if tok.eq_ignore_ascii_case("value") {
                mode = 2;
            } else if mode == 1 {
                name_parts.push(tok);
            } else if mode == 2 {
                value_parts.push(tok);
            }
        }

        let name = name_parts.join(" ");
        let value = value_parts.join(" ");

        if name.eq_ignore_ascii_case("Hash") {
            if let Ok(mb) = value.parse::<usize>() {
                if let Ok(mut guard) = self.searcher.lock() {
                    guard.tt.resize(mb);
                }
            }
        } else if name.eq_ignore_ascii_case("Threads") {
            if let Ok(threads) = value.parse::<usize>() {
                if let Ok(mut guard) = self.searcher.lock() {
                    guard.set_threads(threads);
                }
            }
        } else if name.eq_ignore_ascii_case("Move Overhead") {
            if let Ok(ms) = value.parse::<u64>() {
                if let Ok(mut guard) = self.searcher.lock() {
                    guard.set_move_overhead(ms);
                }
            }
        }
    }

    fn handle_go(&mut self, tokens: &[&str]) {
        self.wait_for_search(true);

        let mut limits = SearchLimits::default();
        let mut perft_depth: Option<u8> = None;

        let mut i = 0usize;
        while i < tokens.len() {
            match tokens[i] {
                "depth" if i + 1 < tokens.len() => {
                    limits.depth = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "movetime" if i + 1 < tokens.len() => {
                    limits.movetime = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "wtime" if i + 1 < tokens.len() => {
                    limits.wtime = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "btime" if i + 1 < tokens.len() => {
                    limits.btime = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "winc" if i + 1 < tokens.len() => {
                    limits.winc = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "binc" if i + 1 < tokens.len() => {
                    limits.binc = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "nodes" if i + 1 < tokens.len() => {
                    limits.nodes = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "infinite" => {
                    limits.infinite = true;
                    i += 1;
                }
                "movestogo" if i + 1 < tokens.len() => {
                    limits.movestogo = tokens[i + 1].parse().ok();
                    i += 2;
                }
                "perft" if i + 1 < tokens.len() => {
                    perft_depth = tokens[i + 1].parse().ok();
                    i += 2;
                }
                _ => {
                    i += 1;
                }
            }
        }

        if let Some(d) = perft_depth {
            let mut board_clone = self.board.clone();
            let start = std::time::Instant::now();
            let nodes = perft(&mut board_clone, d);
            let secs = start.elapsed().as_secs_f64();
            let nps = if secs > 0.0 {
                (nodes as f64 / secs) as u64
            } else {
                0
            };
            println!("Nodes searched: {} ({:.3}s, {} nps)", nodes, secs, nps);
            let _ = io::stdout().flush();
            return;
        }

        self.stop_flag.store(false, Ordering::Relaxed);

        let mut board_clone = self.board.clone();
        let searcher = Arc::clone(&self.searcher);
        let stop_flag = Arc::clone(&self.stop_flag);

        let handle = thread::Builder::new()
            .name(String::from("uci-search"))
            .stack_size(WORKER_STACK_SIZE)
            .spawn(move || {
                if let Ok(mut guard) = searcher.lock() {
                    guard.search(&mut board_clone, &limits, &stop_flag, true);
                }
            })
            .expect("failed to spawn search thread");

        self.search_thread = Some(handle);
    }
}

pub fn uci_loop() {
    let mut state = UciState::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                println!("id name {}", ENGINE_NAME);
                println!("id author {}", ENGINE_AUTHOR);
                println!(
                    "option name Hash type spin default {} min 1 max 4096",
                    DEFAULT_TT_MB
                );
                println!(
                    "option name Threads type spin default 1 min 1 max {}",
                    MAX_THREADS
                );
                println!(
                    "option name Move Overhead type spin default {} min 0 max {}",
                    DEFAULT_MOVE_OVERHEAD_MS, MAX_MOVE_OVERHEAD_MS
                );
                println!("uciok");
                let _ = stdout.flush();
            }
            "isready" => {
                println!("readyok");
                let _ = stdout.flush();
            }
            "setoption" => {
                state.handle_setoption(&tokens[1..]);
            }
            "ucinewgame" => {
                state.wait_for_search(true);
                state.board = Board::startpos();
                if let Ok(mut guard) = state.searcher.lock() {
                    guard.clear();
                }
            }
            "position" => {
                state.handle_position(&tokens[1..]);
            }
            "go" => {
                state.handle_go(&tokens[1..]);
            }
            "stop" => {
                state.wait_for_search(true);
            }
            "quit" => {
                state.wait_for_search(true);
                break;
            }
            "d" => {
                state.wait_for_search(true);
                state.board.print_ascii();
                println!("NNUE Eval: {} cp", evaluate(&mut state.board));
                let _ = stdout.flush();
            }
            "bench" => {
                state.wait_for_search(true);
                crate::bench::run_bench();
                let _ = stdout.flush();
            }
            _ => {}
        }
    }

    state.wait_for_search(true);
}
