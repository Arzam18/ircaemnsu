use crate::board::Board;

#[inline(always)]
pub fn evaluate(board: &mut Board) -> i32 {
    crate::nnue::evaluate_board(board)
}
