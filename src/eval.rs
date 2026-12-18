//! Evaluation bridge to the embedded 8-bucket NNUE network.

use crate::board::Board;

/// Returns the NNUE evaluation in centipawns from the side-to-move's perspective.
#[inline(always)]
pub fn evaluate(board: &mut Board) -> i32 {
    crate::nnue::evaluate_board(board)
}
