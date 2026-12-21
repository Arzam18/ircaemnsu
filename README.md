<p align="center">
<img src="assets/logo.png" alt="ircaemnsu logo" width="220">
</p>

<h1 align="center">ircaemnsu</h1>

<p align="center">
<a href="[https://github.com/GeOfRi0/ircaemnsu/releases/latest](https://github.com/GeOfRi0/ircaemnsu/releases/latest)"><img src="[https://img.shields.io/github/v/release/GeOfRi0/ircaemnsu?label=release&color=blue](https://img.shields.io/github/v/release/GeOfRi0/ircaemnsu?label=release&color=blue)" alt="Latest Release"></a>
<a href="[https://github.com/GeOfRi0/ircaemnsu/actions/workflows/releases.yml](https://github.com/GeOfRi0/ircaemnsu/actions/workflows/releases.yml)"><img src="[https://img.shields.io/github/actions/workflow/status/GeOfRi0/ircaemnsu/releases.yml?branch=main&label=build](https://img.shields.io/github/actions/workflow/status/GeOfRi0/ircaemnsu/releases.yml?branch=main&label=build)" alt="Build Status"></a>
<a href="[https://www.rust-lang.org/](https://www.rust-lang.org/)"><img src="[https://img.shields.io/badge/language-Rust-dea584?logo=rust&logoColor=white](https://img.shields.io/badge/language-Rust-dea584?logo=rust&logoColor=white)" alt="Rust"></a>
<a href="Cargo.toml"><img src="[https://img.shields.io/badge/dependencies-none-2ea44f](https://img.shields.io/badge/dependencies-none-2ea44f)" alt="Zero Dependencies"></a>
<a href="LICENSE"><img src="[https://img.shields.io/github/license/GeOfRi0/ircaemnsu?color=lightgrey](https://img.shields.io/github/license/GeOfRi0/ircaemnsu?color=lightgrey)" alt="License"></a>
<a href="[https://lichess.org/@/ircaemnsu](https://lichess.org/@/ircaemnsu)"><img src="[https://img.shields.io/badge/lichess-bot-black?logo=lichess&logoColor=white](https://img.shields.io/badge/lichess-bot-black?logo=lichess&logoColor=white)" alt="Lichess Bot"></a>
</p>

Standalone UCI chess engine written from scratch in Rust with zero external dependencies and a perspective NNUE evaluation.

- **Releases:** Pre-built Windows x64 binaries (AVX2 and Modern, with embedded NNUE weights) are available under [Releases](https://github.com/GeOfRi0/ircaemnsu/releases/latest).
- **Play online:** Challenge the engine on Lichess at [@ircaemnsu](https://lichess.org/@/ircaemnsu).

## Features

### Evaluation (NNUE)
- `(768x10 -> 1024)x2 -> 1x8` SCReLU perspective network with mirrored king buckets (`ChessBucketsMirrored`) and 8 material-count output buckets (~15.76 MB quantized weights, embedded in the binary)
- AVX2 paths for incremental accumulator updates and Finny tables for king-bucket refreshes
- Transposition table `raw_eval` caching
- Trained with [Bullet](https://github.com/jw1912/bullet) on public open-source data

### Search
- Iterative deepening, aspiration windows, and PVS (negamax)
- Lockless 4-way transposition table (`Hash`) and Lazy SMP (`Threads`)
- Staged move ordering: TT move, MVV-LVA + capture history, SEE good/bad capture split, promotions, killers, 1-ply/2-ply continuation history, and correction history
- Pruning and extensions: NMP, LMR, LMP (with improving), RFP, razoring, futility/SEE/history pruning, ProbCut, singular extensions (with multi-cut), and check extensions

## Testing & Strength

- Estimated strength: ~3550 CCRL Blitz Elo in local testing
- Changes are verified against the previous baseline with `fastchess` SPRT and deterministic `bench` node-count checks (`575937` for `v0.11.0`)

## Building

Requires Rust (`rustc` / `cargo`, edition 2021+).

Linux / macOS:
```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Windows (PowerShell):
```powershell
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release
```

The binary is written to `target/release/ircaemnsu` (`ircaemnsu.exe` on Windows).

## UCI Options

| Option | Type | Description |
| :--- | :--- | :--- |
| `Hash` | Spin | Transposition table size in MB |
| `Threads` | Spin | Number of search threads |
| `Move Overhead` | Spin | Time buffer in ms to prevent time losses |

Run the built-in benchmark:
```bash
./ircaemnsu bench
```

## License

`ircaemnsu` (source code and NNUE weights) is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE) for details.
