# ircaemnsu
A UCI chess engine written in Rust with NNUE evaluation
# İrecaemnsu

**İrecaemnsu** is an original, open-source UCI chess engine written from scratch in **Rust**, featuring a custom **NNUE** evaluation network and AVX2-accelerated inference.

---

## Architecture & Features

### Evaluation (NNUE)
- **Network Architecture (`v0.10.x`):** Perspective NNUE with **1024 hidden layer neurons** and **10 mirrored king buckets** (`ChessBucketsMirrored`), packaged in a `~15.76 MB` quantized weight file.
- **SIMD Optimization:** Hand-tuned **AVX2** hot paths for incremental accumulator updates and **Finny Tables** for fast king-bucket refreshes.
- **Evaluation Caching:** Transposition Table `raw_eval` caching to avoid redundant neural network evaluations on TT hits.
- **Training Pipeline:** Trained from scratch using **Bullet** on publicly available Stockfish datasets, with a dedicated self-play data generation pipeline planned for future iterations.

### Search
- **Core Framework:** Iterative deepening, Aspiration Windows, and Principal Variation Search (PVS / Negamax).
- **Transposition Table:** Lockless / configurable hash table (`Hash` UCI option) storing bounds, depth, best move, and raw static evaluation.
- **Move Ordering:**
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

### Native Optimized Build (Recommended — enables AVX2 / BMI2)

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### Windows (PowerShell)

```powershell
\$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release
```

The compiled binary will be located at `target/release/antigravity_chess` (or `irecaemnsu` depending on the package binary name).

---

## Usage & UCI Options

**İrecaemnsu** implements the standard **Universal Chess Interface (UCI)** protocol and can be used with any compatible GUI (Cute Chess, Arena, BanksiaGUI, En Croissant, etc.) or CLI tournament manager (`fastchess`, `cutechess-cli`).

| Option | Type | Description |
| :--- | :--- | :--- |
| `Hash` | Spin | Transposition table size in MB |
| `Threads` | Spin | Number of search threads |

### Built-in Benchmark

Run the deterministic position suite to verify build integrity and measure speed (NPS):

```bash
./irecaemnsu bench
```

---

## Versioning & Releases

Pre-compiled binaries and release notes for stable versions are published under the [Releases](https://github.com/GeOfRi0/irecaemnsu/releases) section.

---

## License & Attribution

**İrecaemnsu** — including its source code and accompanying NNUE network weights — is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See the [LICENSE](LICENSE) file for the full text.

In short:
- **No closed-source derivatives:** Any modified version or project incorporating code or network weights from İrecaemnsu must also be released as open source under the same license (including network/server deployments).
- **Attribution required:** Original copyright notices, license text, and a clear record of modifications must be preserved.
