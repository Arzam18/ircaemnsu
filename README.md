<img width="1024" height="1024" alt="cfedba95-775e-4109-82ef-33236a747bce" src="https://github.com/user-attachments/assets/f292b9c7-1ce3-4c00-b820-3efae6fb2462" />
<div align="center">

<img src="https://github.com/user-attachments/assets/f292b9c7-1ce3-4c00-b820-3efae6fb2462" alt="ircaemnsu logo" width="220" />
# ♟️ İrcaemnsu

**An original, open-source UCI chess engine written from scratch in Rust**  
*Featuring a custom AVX2-accelerated NNUE evaluation network and modern search architecture.*

[![Language: Rust](https://img.shields.io/badge/Language-Rust-orange.svg?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg?style=flat-square)](LICENSE)
[![Protocol: UCI](https://img.shields.io/badge/Protocol-UCI-brightgreen.svg?style=flat-square)](https://www.chessprogramming.org/UCI)
[![Releases](https://img.shields.io/github/v/release/GeOfRi0/ircaemnsu?include_prereleases&style=flat-square&label=Latest%20Release)](https://github.com/GeOfRi0/ircaemnsu/releases)

</div>

---

## Overview

**İrcaemnsu** is a standalone, scratch-built chess engine developed in **Rust**. It combines a high-speed Principal Variation Search (PVS) framework with a custom-trained **NNUE** (Efficiently Updatable Neural Network) evaluation running on hand-tuned **AVX2** SIMD paths.

---

## Architecture & Features

### Evaluation (NNUE)
- **Network Architecture (`v0.10.x`):** Perspective NNUE with **1024 hidden layer neurons** and **10 mirrored king buckets** (`ChessBucketsMirrored`), packaged in a `~15.76 MB` quantized weight file.
- **SIMD Acceleration:** Hand-tuned **AVX2** hot paths for incremental accumulator updates and **Finny Tables** for fast king-bucket refreshes.
- **Evaluation Caching:** Transposition Table `raw_eval` caching to avoid redundant neural network evaluations on TT hits.
- **Training Pipeline:** Trained from scratch using **Bullet** on publicly available Stockfish datasets, with a dedicated self-play data generation pipeline planned for future iterations.

### Search
- **Core Framework:** Iterative Deepening, Aspiration Windows, and Principal Variation Search (PVS / Negamax).
- **Transposition Table:** Configurable hash table (`Hash` UCI option) storing bounds, depth, best move, and raw static evaluation.
- **Staged Move Ordering (`MovePicker`):**
  - Transposition Table move priority
  - MVV-LVA combined with Capture History
  - Static Exchange Evaluation (SEE) separation for good and bad captures
  - Quiet promotion scoring
  - Killer moves and Continuation History (`1-ply` and `2-ply`)
- **Pruning & Extensions:**
  - Late Move Reductions (LMR)
  - Late Move Pruning (LMP) with improving heuristic
  - Futility Pruning (FP)
  - Static Exchange Evaluation (SEE) pruning for quiet moves and bad captures
  - Singular Extensions (SE) with multi-cut
  - Check Extensions

---

## Testing & Verification

Every search and evaluation change is validated against the previous baseline using **fastchess** with Sequential Probability Ratio Testing (**SPRT**) on balanced EPD opening suites, alongside deterministic `bench` node-count and NPS regression checks.

---

## Building from Source

Requires the Rust toolchain (`rustc` / `cargo`, edition 2021+).

### Linux / macOS (Native AVX2 / BMI2)

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### Windows (PowerShell)

```powershell
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release
```

The compiled executable will be generated at `target/release/ircaemnsu` (or `ircaemnsu.exe` on Windows).

---

## Usage & UCI Options

**İrcaemnsu** implements the standard **Universal Chess Interface (UCI)** protocol and works with any compatible GUI (Cute Chess, Arena, BanksiaGUI, En Croissant, etc.) or CLI tournament manager (`fastchess`, `cutechess-cli`).

| Option | Type | Description |
| :--- | :--- | :--- |
| `Hash` | Spin | Transposition table size in MB |
| `Threads` | Spin | Number of search threads |

### Built-in Benchmark

Run the deterministic position suite to verify build integrity and measure speed (NPS):

```bash
./ircaemnsu bench
```

---

## Versioning & Releases

Pre-compiled binaries, accompanying NNUE weights, and release notes are published under the [Releases](https://github.com/GeOfRi0/ircaemnsu/releases) section.  
*Note: Early development archives (`v0.2` – `v0.10.1`) were developed under the internal codename Antigravity.*

---

## License & Attribution

**İrcaemnsu** — including its source code and accompanying NNUE network weights — is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See the [LICENSE](LICENSE) file for the full text.

In short:
- **No closed-source derivatives:** Any modified version or project incorporating code or network weights from **İrcaemnsu** must also be released as open source under the same license (including network/server deployments).
- **Attribution required:** Original copyright notices, license text, and a clear record of modifications must be preserved.
