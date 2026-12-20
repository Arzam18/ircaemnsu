# Changelog

All notable changes to **ircaemnsu** are documented in this file.

## [0.11.0] - 2026-12-20
### Added
- Extended Futility Pruning (`FP_MAX_DEPTH = 6`) validated via SPRT (+9.20 Elo / +17.44 nElo over 2908 games).
- Windows executable icon and version metadata via `winresource` (`build.rs`).
- Automated Windows CI builds (`x86-64-v3` AVX2 and `x86-64-v2` Modern) via GitHub Actions.

### Changed
- Refined Cut-Node LMR, Quiet History Pruning, Singular Multi-Cut, and 4-layer Correction History.
- Verified deterministic benchmark (`575937` nodes).

## [0.10.2]
### Added
- `1024x10` mirrored king-bucket NNUE evaluation with 8 output buckets and AVX2 Finny Table refreshes.
- Staged `MovePicker`, Continuation History (`1-ply` / `2-ply`), and Transposition Table `raw_eval` caching.
