<p align="center">
<img src="assets/logo.png" alt="ircaemnsu logo" width="220">
</p>

<h1 align="center">ircaemnsu</h1>

<p align="center">
<a href="https://github.com/GeOfRi0/ircaemnsu/releases/latest"><img src="assets/release.svg" alt="Release v0.11.0"></a>
<a href="https://github.com/GeOfRi0/ircaemnsu/actions"><img src="assets/build.svg" alt="Build Status"></a>
<a href="https://www.rust-lang.org/"><img src="assets/rust.svg" alt="Rust"></a>
<a href="Cargo.toml"><img src="assets/deps.svg" alt="Zero Dependencies"></a>
<a href="LICENSE"><img src="assets/license.svg" alt="AGPL-3.0 License"></a>
<a href="https://lichess.org/@/ircaemnsu"><img src="assets/lichess.svg" alt="Lichess Bot"></a>
</p>

## Overview

`ircaemnsu` is an open-source UCI chess engine written completely from scratch in Rust. Every component — bitboard representation, move generation, multi-threaded PVS search, UCI protocol handling, and SIMD NNUE inference — is implemented directly on top of the Rust standard library with an empty `[dependencies]` table in `Cargo.toml`.

The quantized NNUE weights (`~15.76 MB`) are compiled directly into the executable via `include_bytes!`. Download a single binary, point your GUI or tournament manager at it, and play — no extra weight files or runtime setup required.

- **Estimated strength:** ~3550 CCRL Blitz Elo in local testing
- **Play online:** Challenge the bot on Lichess at [@ircaemnsu](https://lichess.org/@/ircaemnsu)
- **Downloads:** Pre-built Windows x64 binaries (`AVX2` and `Modern / x86-64-v2`) are available under [Releases](https://github.com/GeOfRi0/ircaemnsu/releases/latest)

## Architecture

### Evaluation (NNUE)
- **Topology:** `(768x10 -> 1024)x2 -> 1x8` SCReLU perspective network with 10 mirrored king buckets (`ChessBucketsMirrored`) and 8 material-count output buckets
- **Inference:** AVX2 SIMD accumulator updates paired with Finny tables for fast king-bucket refreshes
- **Caching:** Raw static evaluation stored in the transposition table to skip redundant forward passes on TT hits
- **Training:** Trained from scratch with [Bullet](https://github.com/jw1912/bullet) on public open-source data

### Search
- **Core:** Iterative deepening, aspiration windows, and Principal Variation Search (PVS) with a lockless 4-way transposition table and Lazy SMP
- **Move Ordering:** Staged `MovePicker` combining TT move priority, MVV-LVA with capture history, SEE good/bad capture separation, promotions, killer moves, 1-ply/2-ply continuation history, and pawn/non-pawn/continuation correction history
- **Pruning & Extensions:** Null Move Pruning, Late Move Reductions, Late Move Pruning (with improving heuristic), Reverse Futility Pruning, razoring, futility/SEE/history pruning, ProbCut, singular extensions (with multi-cut), and check extensions
- **Time Management:** Node-based soft/hard time allocation with configurable `Move Overhead`

## Testing & Verification

Every search and evaluation change is tested against the previous baseline using `fastchess` with SPRT on balanced opening suites, alongside deterministic `bench` node-count checks (`575937` nodes for `v0.11.0`) and the unit test suite (`cargo test`).

## Building from Source

Requires the Rust toolchain (`rustc` / `cargo`, edition 2021+). `ircaemnsu` has zero runtime dependencies and builds completely offline on Linux/macOS (Windows builds only use `winresource` for embedding the executable icon).

**Linux / macOS:**
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

**Windows (PowerShell):**
```powershell
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release
```

The resulting standalone binary is written to `target/release/ircaemnsu` (`ircaemnsu.exe` on Windows).

## Usage & UCI Options

`ircaemnsu` supports the standard UCI protocol and works with Cute Chess, Arena, BanksiaGUI, En Croissant, `fastchess`, and `cutechess-cli`.

| Option | Type | Description |
| :--- | :--- | :--- |
| `Hash` | Spin | Transposition table size in MB |
| `Threads` | Spin | Number of Lazy SMP search threads |
| `Move Overhead` | Spin | Safety margin in ms to avoid time forfeits |

Run the built-in deterministic benchmark to verify a build and check speed (NPS):
```bash
./ircaemnsu bench
```

## License

`ircaemnsu` — including its source code and embedded NNUE weights — is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for the full text.
