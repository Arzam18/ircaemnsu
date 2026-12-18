//! Multi-threaded self-play NNUE training data generator (`--datagen`).

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::board::Board;
use crate::movegen::generate_moves;
use crate::search::Searcher;
use crate::types::{Color, Move, MoveList};

const RANDOM_OPENING_PLIES: usize = 8;
const MAX_GAME_PLIES: usize = 400;

#[derive(Clone, Debug)]
pub struct DatagenConfig {
    pub games: usize,
    pub nodes: u64,
    pub threads: usize,
    pub out_path: String,
}

impl Default for DatagenConfig {
    fn default() -> Self {
        Self {
            games: 1000,
            nodes: 5000,
            threads: 4,
            out_path: String::from("datagen.txt"),
        }
    }
}

struct Prng(u64);

impl Prng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[inline]
pub fn is_threefold_repetition(board: &Board) -> bool {
    if board.history_ply < 4 {
        return false;
    }
    let min_ply = board
        .history_ply
        .saturating_sub(board.halfmove_clock as usize);
    let mut matches = 0u8;
    let mut idx = board.history_ply as isize - 2;
    while idx >= min_ply as isize {
        if board.history[idx as usize].hash == board.hash {
            matches += 1;
            if matches >= 2 {
                return true;
            }
        }
        idx -= 2;
    }
    false
}

#[inline]
pub fn is_insufficient_material(board: &Board) -> bool {
    board.is_insufficient_material()
}

fn play_one_game(
    searcher: &mut Searcher,
    rng: &mut Prng,
    nodes_per_move: u64,
    records: &mut Vec<(String, i32)>,
) -> &'static str {
    searcher.clear();
    records.clear();

    // 1. Random opening (8 plies), retrying on early mate/stalemate/insufficient material
    let mut board = loop {
        let mut b = Board::startpos();
        let mut ok = true;
        let mut list = MoveList::new();
        for _ in 0..RANDOM_OPENING_PLIES {
            list.clear();
            generate_moves(&b, &mut list);
            if list.is_empty() {
                ok = false;
                break;
            }
            let pick = (rng.next_u64() as usize) % list.len();
            let mv = list.as_slice()[pick];
            b.make_move(mv);
        }
        if ok {
            list.clear();
            generate_moves(&b, &mut list);
            if !list.is_empty() && !is_insufficient_material(&b) {
                break b;
            }
        }
    };

    // 2. Self-play game loop
    let mut game_ply = RANDOM_OPENING_PLIES;
    let mut white_win_streak = 0u8;
    let mut black_win_streak = 0u8;
    let mut draw_streak = 0u8;
    let mut legal = MoveList::new();

    loop {
        legal.clear();
        generate_moves(&board, &mut legal);
        if legal.is_empty() {
            if board.in_check() {
                return if board.side_to_move == Color::White {
                    "0.0"
                } else {
                    "1.0"
                };
            }
            return "0.5";
        }

        if board.halfmove_clock >= 100
            || is_threefold_repetition(&board)
            || is_insufficient_material(&board)
            || game_ply >= MAX_GAME_PLIES
        {
            return "0.5";
        }

        let (best_move, stm_score) = searcher.search_fixed_nodes(&mut board, nodes_per_move);
        if best_move == Move::NULL {
            return "0.5";
        }

        let white_cp = if board.side_to_move == Color::White {
            stm_score
        } else {
            -stm_score
        };

        let in_check = board.in_check();
        if !in_check
            && !best_move.is_capture()
            && !best_move.is_promotion()
            && stm_score.abs() <= 3000
        {
            records.push((board.to_fen(), white_cp));
        }

        if white_cp >= 2000 {
            white_win_streak += 1;
            black_win_streak = 0;
            if white_win_streak >= 4 {
                return "1.0";
            }
        } else if white_cp <= -2000 {
            black_win_streak += 1;
            white_win_streak = 0;
            if black_win_streak >= 4 {
                return "0.0";
            }
        } else {
            white_win_streak = 0;
            black_win_streak = 0;
        }

        if game_ply > 60 && white_cp.abs() <= 15 {
            draw_streak += 1;
            if draw_streak >= 10 {
                return "0.5";
            }
        } else {
            draw_streak = 0;
        }

        board.make_move(best_move);
        game_ply += 1;
    }
}

pub fn run_datagen(config: DatagenConfig) -> io::Result<u64> {
    let threads = config.threads.max(1);
    let file = File::create(&config.out_path)?;
    let writer = Arc::new(Mutex::new(BufWriter::with_capacity(1024 * 1024, file)));

    let games_claimed = Arc::new(AtomicUsize::new(0));
    let games_done = Arc::new(AtomicUsize::new(0));
    let total_positions = Arc::new(AtomicU64::new(0));
    let last_report_ms = Arc::new(AtomicU64::new(0));
    let start_time = Instant::now();

    let base_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xCAFE_BABE_1234_5678);

    println!(
        "Starting datagen: games={}, nodes/move={}, threads={}, out='{}'",
        config.games, config.nodes, threads, config.out_path
    );

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let cfg = config.clone();
        let writer = Arc::clone(&writer);
        let games_claimed = Arc::clone(&games_claimed);
        let games_done = Arc::clone(&games_done);
        let total_positions = Arc::clone(&total_positions);
        let last_report_ms = Arc::clone(&last_report_ms);

        let handle = thread::Builder::new()
            .name(format!("datagen-{}", tid))
            .stack_size(8 * 1024 * 1024)
            .spawn(move || -> io::Result<()> {
                // Independent 16 MB TT per worker thread (zero lock contention)
                let mut searcher = Searcher::new(16);
                let mut rng = Prng::new(
                    base_seed ^ ((tid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut records: Vec<(String, i32)> = Vec::with_capacity(256);
                let mut write_buf = String::with_capacity(32 * 1024);

                while games_claimed.fetch_add(1, Ordering::Relaxed) < cfg.games {
                    let wdl = play_one_game(&mut searcher, &mut rng, cfg.nodes, &mut records);
                    let pos_count = records.len() as u64;

                    if !records.is_empty() {
                        write_buf.clear();
                        for (fen, cp) in &records {
                            let _ = writeln!(write_buf, "{} | {} | {}", fen, cp, wdl);
                        }
                        if let Ok(mut guard) = writer.lock() {
                            guard.write_all(write_buf.as_bytes())?;
                        }
                    }

                    let pos_total = total_positions.fetch_add(pos_count, Ordering::Relaxed) + pos_count;
                    let done = games_done.fetch_add(1, Ordering::Relaxed) + 1;
                    let elapsed_ms = start_time.elapsed().as_millis() as u64;
                    let prev_ms = last_report_ms.load(Ordering::Relaxed);

                    let should_report = done % 50 == 0
                        || done == cfg.games
                        || (elapsed_ms.saturating_sub(prev_ms) >= 5000
                            && last_report_ms
                                .compare_exchange(
                                    prev_ms,
                                    elapsed_ms,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                )
                                .is_ok());

                    if should_report {
                        let secs = (elapsed_ms as f64 / 1000.0).max(0.001);
                        let pps = pos_total as f64 / secs;
                        println!(
                            "[Datagen] Games: {}/{} | Positions: {} | Speed: {:.0} pos/s | Elapsed: {:.2}s",
                            done, cfg.games, pos_total, pps, secs
                        );
                    }
                }
                Ok(())
            })?;
        handles.push(handle);
    }

    for handle in handles {
        match handle.join() {
            Ok(res) => res?,
            Err(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    "datagen worker thread panicked",
                ));
            }
        }
    }

    if let Ok(mut guard) = writer.lock() {
        guard.flush()?;
    }

    let total = total_positions.load(Ordering::Relaxed);
    let secs = start_time.elapsed().as_secs_f64().max(0.001);
    println!(
        "Datagen complete: {} games, {} positions saved to '{}' in {:.2}s ({:.0} pos/s)",
        config.games,
        total,
        config.out_path,
        secs,
        total as f64 / secs
    );

    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bitboard, nnue};

    #[test]
    fn insufficient_material_cases() {
        bitboard::init();
        nnue::init();

        let kk = Board::from_fen("8/8/8/4k3/8/8/4K3/8 w - - 0 1").expect("valid");
        assert!(is_insufficient_material(&kk));

        let knk = Board::from_fen("8/8/8/4k3/8/3N4/4K3/8 w - - 0 1").expect("valid");
        assert!(is_insufficient_material(&knk));

        let kbk = Board::from_fen("8/8/8/4k3/8/3B4/4K3/8 w - - 0 1").expect("valid");
        assert!(is_insufficient_material(&kbk));

        // Same square color bishops (c1=dark, f8=dark)
        let same_color = Board::from_fen("5b2/8/8/4k3/8/8/4K3/2B5 w - - 0 1").expect("valid");
        assert!(is_insufficient_material(&same_color));

        // Opposite square color bishops (f1=light, f8=dark)
        let diff_color = Board::from_fen("5b2/8/8/4k3/8/8/4K3/5B2 w - - 0 1").expect("valid");
        assert!(!is_insufficient_material(&diff_color));

        let kpk = Board::from_fen("8/8/8/4k3/8/4P3/4K3/8 w - - 0 1").expect("valid");
        assert!(!is_insufficient_material(&kpk));
    }

    #[test]
    fn datagen_smoke_and_format_validation() {
        bitboard::init();
        nnue::init();

        let mut path = std::env::temp_dir();
        path.push("antigravity_datagen_unit_test.txt");
        let path_str = path.to_string_lossy().into_owned();

        let cfg = DatagenConfig {
            games: 4,
            nodes: 150,
            threads: 2,
            out_path: path_str.clone(),
        };

        let total = run_datagen(cfg).expect("datagen should succeed");
        let content = std::fs::read_to_string(&path).expect("read datagen output");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len() as u64, total);
        assert!(total > 0);

        for line in lines {
            let parts: Vec<&str> = line.split(" | ").collect();
            assert_eq!(parts.len(), 3, "invalid line format: {}", line);
            let b = Board::from_fen(parts[0]).expect("valid fen");
            assert!(!b.in_check(), "in-check position recorded: {}", line);
            let cp: i32 = parts[1].parse().expect("valid cp");
            assert!(cp.abs() <= 3000, "out-of-range cp: {}", line);
            assert!(
                matches!(parts[2], "1.0" | "0.5" | "0.0"),
                "invalid wdl: {}",
                line
            );
        }

        let _ = std::fs::remove_file(&path);
    }
}
