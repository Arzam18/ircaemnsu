//! Self-contained, thread-safe `Board` representation, FEN parser/serializer,
//! ASCII display, attack queries, and zero-allocation incremental `make_move` / `unmake_move`.

use std::fmt;

use crate::bitboard::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks, RANK_2, RANK_7,
};
use crate::nnue::{AccMeta, Accumulator, DirtyPiece};
use crate::types::{
    algebraic_to_square, piece_type_from_u8, rank_of, square_of, square_to_algebraic, Bitboard,
    Color, Move, Piece, PieceType, A1, A8, BK_CASTLE, BQ_CASTLE, CASTLING_RIGHTS_MASK, D1, D8,
    E1, E8, F1, F8, H1, H8, MOVE_DOUBLE_PAWN_PUSH, MOVE_EP_CAPTURE, MOVE_KING_CASTLE,
    MOVE_QUEEN_CASTLE, NO_PIECE, NO_SQUARE, WK_CASTLE, WQ_CASTLE,
};
use crate::zobrist::ZOBRIST;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
pub const MAX_GAME_PLY: usize = 1024;

#[inline(always)]
const fn ep_capture_square(us: Color, to: usize) -> usize {
    match us {
        Color::White => to - 8,
        Color::Black => to + 8,
    }
}

#[inline(always)]
const fn castling_rook_info(us: Color, is_kingside: bool) -> (usize, usize, u8) {
    match (us, is_kingside) {
        (Color::White, true) => (H1 as usize, F1 as usize, Piece::WhiteRook as u8),
        (Color::Black, true) => (H8 as usize, F8 as usize, Piece::BlackRook as u8),
        (Color::White, false) => (A1 as usize, D1 as usize, Piece::WhiteRook as u8),
        (Color::Black, false) => (A8 as usize, D8 as usize, Piece::BlackRook as u8),
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct UndoState {
    pub captured_piece: u8,
    pub castling: u8,
    pub ep_square: u8,
    pub halfmove_clock: u16,
    pub hash: u64,
}

#[derive(Clone)]
pub struct Board {
    pub pieces: [Bitboard; 12],
    pub occupancies: [Bitboard; 2],
    pub all_occupied: Bitboard,
    pub mailbox: [u8; 64],
    pub side_to_move: Color,
    pub castling: u8,
    pub ep_square: u8,
    pub halfmove_clock: u16,
    pub fullmove_number: u16,
    pub hash: u64,
    pub history: [UndoState; MAX_GAME_PLY],
    pub history_ply: usize,
    pub acc_stack: Vec<Accumulator>,
    pub acc_meta: Vec<AccMeta>,
    pub acc_ply: usize,
}

impl Default for Board {
    fn default() -> Self {
        Self::startpos()
    }
}

impl Board {
    pub fn empty() -> Self {
        let mut acc_stack = Vec::with_capacity(256);
        acc_stack.push(Accumulator::zeroed());
        let mut acc_meta = Vec::with_capacity(256);
        acc_meta.push(AccMeta {
            dirty: DirtyPiece::None,
            computed: true,
        });
        Self {
            pieces: [0; 12],
            occupancies: [0; 2],
            all_occupied: 0,
            mailbox: [NO_PIECE; 64],
            side_to_move: Color::White,
            castling: 0,
            ep_square: NO_SQUARE,
            halfmove_clock: 0,
            fullmove_number: 1,
            hash: 0,
            history: [UndoState::default(); MAX_GAME_PLY],
            history_ply: 0,
            acc_stack,
            acc_meta,
            acc_ply: 0,
        }
    }

    #[inline]
    pub fn reserve_nnue_capacity(&mut self, extra_plies: usize) {
        let target_len = self.acc_ply + 1 + extra_plies;
        if self.acc_stack.len() < target_len {
            self.acc_stack.resize(target_len, Accumulator::zeroed());
        }
        if self.acc_meta.len() < target_len {
            self.acc_meta.resize(target_len, AccMeta::default());
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(STARTPOS_FEN).expect("valid startpos FEN")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err(format!("FEN has too few fields: '{}'", fen));
        }

        let mut board = Self::empty();
        board.parse_fen_placement(parts[0])?;

        board.side_to_move = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("Invalid active color '{}' in FEN", other)),
        };

        board.castling = board.parse_fen_castling(parts[2])?;

        board.ep_square = if parts[3] == "-" {
            NO_SQUARE
        } else {
            algebraic_to_square(parts[3])
                .ok_or_else(|| format!("Invalid en passant square '{}' in FEN", parts[3]))?
        };

        board.halfmove_clock = if parts.len() >= 5 {
            parts[4]
                .parse::<u16>()
                .map_err(|_| format!("Invalid halfmove clock '{}'", parts[4]))?
        } else {
            0
        };
        board.fullmove_number = if parts.len() >= 6 {
            parts[5]
                .parse::<u16>()
                .map_err(|_| format!("Invalid fullmove number '{}'", parts[5]))?
        } else {
            1
        };

        board.hash = board.compute_hash();
        board.acc_stack[0] = Accumulator::from_pieces(&board.pieces);
        board.acc_meta[0] = AccMeta {
            dirty: DirtyPiece::None,
            computed: true,
        };
        board.acc_ply = 0;
        Ok(board)
    }

    fn parse_fen_placement(&mut self, placement: &str) -> Result<(), String> {
        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!(
                "FEN piece placement must have 8 ranks: '{}'",
                placement
            ));
        }

        for (r_idx, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - r_idx as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if d == 0 || d > 8 {
                        return Err(format!("Invalid empty count '{}' in FEN", ch));
                    }
                    file += d as u8;
                } else if let Some(piece) = Piece::from_char(ch) {
                    if file >= 8 {
                        return Err(format!("Too many files in FEN rank '{}'", rank_str));
                    }
                    let sq = square_of(file, rank) as usize;
                    let p_idx = piece as usize;
                    let c_idx = piece.color().index();
                    let bit = 1u64 << sq;
                    self.pieces[p_idx] |= bit;
                    self.occupancies[c_idx] |= bit;
                    self.all_occupied |= bit;
                    self.mailbox[sq] = piece as u8;
                    file += 1;
                } else {
                    return Err(format!("Invalid piece char '{}' in FEN", ch));
                }
            }
            if file != 8 {
                return Err(format!("FEN rank '{}' does not sum to 8 files", rank_str));
            }
        }
        Ok(())
    }

    fn parse_fen_castling(&self, castling_str: &str) -> Result<u8, String> {
        let mut castling = 0u8;
        if castling_str != "-" {
            for ch in castling_str.chars() {
                match ch {
                    'K' => castling |= WK_CASTLE,
                    'Q' => castling |= WQ_CASTLE,
                    'k' => castling |= BK_CASTLE,
                    'q' => castling |= BQ_CASTLE,
                    other => return Err(format!("Invalid castling char '{}' in FEN", other)),
                }
            }
        }

        if self.mailbox[E1 as usize] != Piece::WhiteKing as u8 {
            castling &= !(WK_CASTLE | WQ_CASTLE);
        } else {
            if self.mailbox[H1 as usize] != Piece::WhiteRook as u8 {
                castling &= !WK_CASTLE;
            }
            if self.mailbox[A1 as usize] != Piece::WhiteRook as u8 {
                castling &= !WQ_CASTLE;
            }
        }
        if self.mailbox[E8 as usize] != Piece::BlackKing as u8 {
            castling &= !(BK_CASTLE | BQ_CASTLE);
        } else {
            if self.mailbox[H8 as usize] != Piece::BlackRook as u8 {
                castling &= !BK_CASTLE;
            }
            if self.mailbox[A8 as usize] != Piece::BlackRook as u8 {
                castling &= !BQ_CASTLE;
            }
        }
        Ok(castling)
    }

    fn format_castling(&self) -> String {
        if self.castling == 0 {
            return String::from("-");
        }
        let mut c = String::with_capacity(4);
        if (self.castling & WK_CASTLE) != 0 {
            c.push('K');
        }
        if (self.castling & WQ_CASTLE) != 0 {
            c.push('Q');
        }
        if (self.castling & BK_CASTLE) != 0 {
            c.push('k');
        }
        if (self.castling & BQ_CASTLE) != 0 {
            c.push('q');
        }
        c
    }

    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(80);
        for r_rev in 0..8 {
            let rank = 7 - r_rev;
            let mut empty = 0u8;
            for file in 0..8 {
                let sq = square_of(file, rank) as usize;
                let p = self.mailbox[sq];
                if p == NO_PIECE {
                    empty += 1;
                } else {
                    if empty > 0 {
                        s.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    s.push(Piece::from_u8(p).to_char());
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }

        s.push(' ');
        s.push(match self.side_to_move {
            Color::White => 'w',
            Color::Black => 'b',
        });

        s.push(' ');
        s.push_str(&self.format_castling());

        s.push(' ');
        s.push_str(&square_to_algebraic(self.ep_square));
        s.push(' ');
        s.push_str(&self.halfmove_clock.to_string());
        s.push(' ');
        s.push_str(&self.fullmove_number.to_string());
        s
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = 0u64;
        for sq in 0..64 {
            let p = self.mailbox[sq];
            if p != NO_PIECE {
                h ^= ZOBRIST.pieces[p as usize][sq];
            }
        }
        h ^= ZOBRIST.castling[self.castling as usize];
        if self.ep_square != NO_SQUARE {
            h ^= ZOBRIST.en_passant[(self.ep_square & 7) as usize];
        }
        if self.side_to_move == Color::Black {
            h ^= ZOBRIST.side_to_move;
        }
        h
    }

    pub fn print_ascii(&self) {
        println!("{}", self);
    }

    #[inline(always)]
    pub fn piece_bb(&self, color: Color, pt: PieceType) -> Bitboard {
        self.pieces[color.index() * 6 + pt.index()]
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> usize {
        self.piece_bb(color, PieceType::King).trailing_zeros() as usize
    }

    #[inline(always)]
    pub fn is_square_attacked_with_occ(&self, sq: usize, by_color: Color, occ: Bitboard) -> bool {
        if (pawn_attacks(by_color.flip(), sq) & self.piece_bb(by_color, PieceType::Pawn)) != 0 {
            return true;
        }
        if (knight_attacks(sq) & self.piece_bb(by_color, PieceType::Knight)) != 0 {
            return true;
        }
        if (king_attacks(sq) & self.piece_bb(by_color, PieceType::King)) != 0 {
            return true;
        }
        let rq = self.piece_bb(by_color, PieceType::Rook) | self.piece_bb(by_color, PieceType::Queen);
        if (rook_attacks(sq, occ) & rq) != 0 {
            return true;
        }
        let bq =
            self.piece_bb(by_color, PieceType::Bishop) | self.piece_bb(by_color, PieceType::Queen);
        if (bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: usize, by_color: Color) -> bool {
        self.is_square_attacked_with_occ(sq, by_color, self.all_occupied)
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.is_square_attacked(self.king_square(self.side_to_move), self.side_to_move.flip())
    }

    #[inline(always)]
    fn put_piece<const UPDATE_HASH: bool>(&mut self, piece: u8, sq: usize) {
        let bit = 1u64 << sq;
        let color_idx = if piece < 6 { 0 } else { 1 };
        self.pieces[piece as usize] |= bit;
        self.occupancies[color_idx] |= bit;
        self.all_occupied |= bit;
        self.mailbox[sq] = piece;
        if UPDATE_HASH {
            self.hash ^= ZOBRIST.pieces[piece as usize][sq];
        }
    }

    #[inline(always)]
    fn remove_piece<const UPDATE_HASH: bool>(&mut self, piece: u8, sq: usize) {
        let bit = 1u64 << sq;
        let color_idx = if piece < 6 { 0 } else { 1 };
        self.pieces[piece as usize] ^= bit;
        self.occupancies[color_idx] ^= bit;
        self.all_occupied ^= bit;
        self.mailbox[sq] = NO_PIECE;
        if UPDATE_HASH {
            self.hash ^= ZOBRIST.pieces[piece as usize][sq];
        }
    }

    #[inline(always)]
    fn move_piece<const UPDATE_HASH: bool>(&mut self, piece: u8, from: usize, to: usize) {
        let move_bb = (1u64 << from) | (1u64 << to);
        let color_idx = if piece < 6 { 0 } else { 1 };
        self.pieces[piece as usize] ^= move_bb;
        self.occupancies[color_idx] ^= move_bb;
        self.all_occupied ^= move_bb;
        self.mailbox[from] = NO_PIECE;
        self.mailbox[to] = piece;
        if UPDATE_HASH {
            self.hash ^= ZOBRIST.pieces[piece as usize][from] ^ ZOBRIST.pieces[piece as usize][to];
        }
    }

    #[inline(always)]
    fn push_undo_state(&mut self, captured_piece: u8) {
        self.history[self.history_ply] = UndoState {
            captured_piece,
            castling: self.castling,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        self.history_ply += 1;
    }

    #[inline(always)]
    fn pop_undo_state(&mut self) -> UndoState {
        self.history_ply -= 1;
        let undo = self.history[self.history_ply];
        self.side_to_move = self.side_to_move.flip();
        if self.side_to_move == Color::Black {
            self.fullmove_number -= 1;
        }
        undo
    }

    #[inline(always)]
    fn compute_dirty_piece(
        mv: Move,
        from: usize,
        to: usize,
        flags: u16,
        us: Color,
        moving_piece: u8,
        captured_piece: u8,
    ) -> DirtyPiece {
        let placed_piece = if mv.is_promotion() {
            Piece::new(us, mv.promotion_piece_type()) as u8
        } else {
            moving_piece
        };
        if flags == MOVE_KING_CASTLE || flags == MOVE_QUEEN_CASTLE {
            let (rook_from, rook_to, rook_piece) =
                castling_rook_info(us, flags == MOVE_KING_CASTLE);
            DirtyPiece::Add2Sub2 {
                add1: (moving_piece, to as u8),
                sub1: (moving_piece, from as u8),
                add2: (rook_piece, rook_to as u8),
                sub2: (rook_piece, rook_from as u8),
            }
        } else if flags == MOVE_EP_CAPTURE {
            let cap_sq = ep_capture_square(us, to);
            let enemy_pawn = Piece::new(us.flip(), PieceType::Pawn) as u8;
            DirtyPiece::Add1Sub2 {
                add1: (moving_piece, to as u8),
                sub1: (moving_piece, from as u8),
                sub2: (enemy_pawn, cap_sq as u8),
            }
        } else if captured_piece != NO_PIECE {
            DirtyPiece::Add1Sub2 {
                add1: (placed_piece, to as u8),
                sub1: (moving_piece, from as u8),
                sub2: (captured_piece, to as u8),
            }
        } else {
            DirtyPiece::Add1Sub1 {
                add1: (placed_piece, to as u8),
                sub1: (moving_piece, from as u8),
            }
        }
    }

    #[inline(always)]
    fn push_acc_meta(&mut self, dirty: DirtyPiece) {
        let next_acc_ply = self.acc_ply + 1;
        let meta = AccMeta {
            dirty,
            computed: false,
        };
        if next_acc_ply >= self.acc_meta.len() {
            self.acc_meta.push(meta);
        } else {
            self.acc_meta[next_acc_ply] = meta;
        }
        self.acc_ply = next_acc_ply;
    }

    #[inline]
    pub fn make_move(&mut self, mv: Move) {
        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let flags = mv.flags();
        let us = self.side_to_move;
        let moving_piece = self.mailbox[from];
        let captured_piece = self.mailbox[to];

        debug_assert!(moving_piece != NO_PIECE);
        debug_assert!(self.history_ply < MAX_GAME_PLY);

        self.push_undo_state(captured_piece);

        let dirty = Self::compute_dirty_piece(
            mv,
            from,
            to,
            flags,
            us,
            moving_piece,
            captured_piece,
        );
        self.push_acc_meta(dirty);

        // Clear previous en passant file from hash
        if self.ep_square != NO_SQUARE {
            self.hash ^= ZOBRIST.en_passant[(self.ep_square & 7) as usize];
            self.ep_square = NO_SQUARE;
        }

        // Handle captures
        if flags == MOVE_EP_CAPTURE {
            let cap_sq = ep_capture_square(us, to);
            let enemy_pawn = Piece::new(us.flip(), PieceType::Pawn) as u8;
            self.remove_piece::<true>(enemy_pawn, cap_sq);
        } else if captured_piece != NO_PIECE {
            self.remove_piece::<true>(captured_piece, to);
        }

        // Move the piece (handle promotion vs normal)
        if mv.is_promotion() {
            self.remove_piece::<true>(moving_piece, from);
            let promo_piece = Piece::new(us, mv.promotion_piece_type()) as u8;
            self.put_piece::<true>(promo_piece, to);
        } else {
            self.move_piece::<true>(moving_piece, from, to);
        }

        // Handle special moves
        if flags == MOVE_DOUBLE_PAWN_PUSH {
            let ep_sq = if us == Color::White { from + 8 } else { from - 8 } as u8;
            self.ep_square = ep_sq;
            self.hash ^= ZOBRIST.en_passant[(ep_sq & 7) as usize];
        } else if flags == MOVE_KING_CASTLE || flags == MOVE_QUEEN_CASTLE {
            let (rook_from, rook_to, rook_piece) =
                castling_rook_info(us, flags == MOVE_KING_CASTLE);
            self.move_piece::<true>(rook_piece, rook_from, rook_to);
        }

        // Update castling rights
        let new_castling = self.castling & CASTLING_RIGHTS_MASK[from] & CASTLING_RIGHTS_MASK[to];
        if new_castling != self.castling {
            self.hash ^= ZOBRIST.castling[self.castling as usize];
            self.hash ^= ZOBRIST.castling[new_castling as usize];
            self.castling = new_castling;
        }

        // Update clocks
        let is_pawn_move = piece_type_from_u8(moving_piece) == PieceType::Pawn;
        if is_pawn_move || flags == MOVE_EP_CAPTURE || captured_piece != NO_PIECE {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock += 1;
        }
        if us == Color::Black {
            self.fullmove_number += 1;
        }

        // Flip side to move
        self.side_to_move = us.flip();
        self.hash ^= ZOBRIST.side_to_move;
    }

    #[inline]
    pub fn unmake_move(&mut self, mv: Move) {
        self.acc_ply -= 1;
        let undo = self.pop_undo_state();
        let us = self.side_to_move;

        let from = mv.from() as usize;
        let to = mv.to() as usize;
        let flags = mv.flags();

        // Restore rook if castling
        if flags == MOVE_KING_CASTLE || flags == MOVE_QUEEN_CASTLE {
            let (rook_from, rook_to, rook_piece) =
                castling_rook_info(us, flags == MOVE_KING_CASTLE);
            self.move_piece::<false>(rook_piece, rook_to, rook_from);
        }

        if mv.is_promotion() {
            let promo_piece = self.mailbox[to];
            self.remove_piece::<false>(promo_piece, to);
            let pawn = Piece::new(us, PieceType::Pawn) as u8;
            self.put_piece::<false>(pawn, from);
        } else {
            let moving_piece = self.mailbox[to];
            self.move_piece::<false>(moving_piece, to, from);
        }

        if flags == MOVE_EP_CAPTURE {
            let cap_sq = ep_capture_square(us, to);
            let enemy_pawn = Piece::new(us.flip(), PieceType::Pawn) as u8;
            self.put_piece::<false>(enemy_pawn, cap_sq);
        } else if undo.captured_piece != NO_PIECE {
            self.put_piece::<false>(undo.captured_piece, to);
        }

        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
    }

    #[inline]
    pub fn is_insufficient_material(&self) -> bool {
        let pawns = self.piece_bb(Color::White, PieceType::Pawn)
            | self.piece_bb(Color::Black, PieceType::Pawn);
        let rooks = self.piece_bb(Color::White, PieceType::Rook)
            | self.piece_bb(Color::Black, PieceType::Rook);
        let queens = self.piece_bb(Color::White, PieceType::Queen)
            | self.piece_bb(Color::Black, PieceType::Queen);

        if (pawns | rooks | queens) != 0 {
            return false;
        }

        let knights = self.piece_bb(Color::White, PieceType::Knight)
            | self.piece_bb(Color::Black, PieceType::Knight);
        let bishops = self.piece_bb(Color::White, PieceType::Bishop)
            | self.piece_bb(Color::Black, PieceType::Bishop);
        let minors = (knights | bishops).count_ones();

        if minors <= 1 {
            return true;
        }

        if minors == 2 && knights == 0 {
            const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;
            const DARK_SQUARES: u64 = 0xAA55_AA55_AA55_AA55;
            let on_light = (bishops & LIGHT_SQUARES) != 0;
            let on_dark = (bishops & DARK_SQUARES) != 0;
            return !(on_light && on_dark);
        }

        false
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let pawns_and_king =
            self.piece_bb(color, PieceType::Pawn) | self.piece_bb(color, PieceType::King);
        (self.occupancies[color.index()] & !pawns_and_king) != 0
    }

    /// Returns `true` if `mv` (on the current board before `make_move`) pushes a pawn to its 7th rank
    /// (rank index 6 for White, rank index 1 for Black).
    #[inline(always)]
    pub fn is_pawn_push_to_7th(&self, mv: Move) -> bool {
        let from = mv.from() as usize;
        let piece = self.mailbox[from];
        if piece == NO_PIECE || piece_type_from_u8(piece) != PieceType::Pawn {
            return false;
        }
        let to_rank = rank_of(mv.to() as usize);
        match self.side_to_move {
            Color::White => to_rank == 6,
            Color::Black => to_rank == 1,
        }
    }

    /// Returns `true` if the opponent currently has an unblocked pawn on its 7th rank
    /// (poised for an immediate quiet promotion on the next ply).
    #[inline(always)]
    pub fn enemy_has_unblocked_7th_pawn(&self) -> bool {
        let empty = !self.all_occupied;
        match self.side_to_move {
            Color::White => {
                (((self.piece_bb(Color::Black, PieceType::Pawn) & RANK_2) >> 8) & empty) != 0
            }
            Color::Black => {
                (((self.piece_bb(Color::White, PieceType::Pawn) & RANK_7) << 8) & empty) != 0
            }
        }
    }

    #[inline]
    pub fn make_null_move(&mut self) {
        debug_assert!(self.history_ply < MAX_GAME_PLY);

        self.push_undo_state(NO_PIECE);

        if self.ep_square != NO_SQUARE {
            self.hash ^= ZOBRIST.en_passant[(self.ep_square & 7) as usize];
            self.ep_square = NO_SQUARE;
        }

        self.halfmove_clock = 0;
        if self.side_to_move == Color::Black {
            self.fullmove_number += 1;
        }

        self.side_to_move = self.side_to_move.flip();
        self.hash ^= ZOBRIST.side_to_move;
    }

    #[inline]
    pub fn unmake_null_move(&mut self) {
        let undo = self.pop_undo_state();

        self.castling = undo.castling;
        self.ep_square = undo.ep_square;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
    }

    pub fn verify_consistency(&self) -> Result<(), String> {
        let mut recomputed_pieces = [0u64; 12];
        let mut recomputed_occ = [0u64; 2];

        for sq in 0..64 {
            let p = self.mailbox[sq];
            if p != NO_PIECE {
                let piece = Piece::from_u8(p);
                let bit = 1u64 << sq;
                recomputed_pieces[p as usize] |= bit;
                recomputed_occ[piece.color().index()] |= bit;
            }
        }

        if self.pieces != recomputed_pieces {
            return Err("Piece bitboards out of sync with mailbox".into());
        }
        if self.occupancies != recomputed_occ {
            return Err("Color occupancies out of sync with mailbox".into());
        }
        if self.all_occupied != (recomputed_occ[0] | recomputed_occ[1]) {
            return Err("all_occupied out of sync".into());
        }
        if self.hash != self.compute_hash() {
            return Err(format!(
                "Zobrist hash mismatch: incremental={:#018x}, computed={:#018x}",
                self.hash,
                self.compute_hash()
            ));
        }
        if self.all_occupied != 0 && self.acc_meta[self.acc_ply].computed {
            let expected_acc = Accumulator::from_pieces(&self.pieces);
            if self.acc_stack[self.acc_ply] != expected_acc {
                return Err("NNUE accumulator out of sync with board pieces".into());
            }
        }
        Ok(())
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  +---+---+---+---+---+---+---+---+")?;
        for r_rev in 0..8 {
            let rank = 7 - r_rev;
            write!(f, "{} |", rank + 1)?;
            for file in 0..8 {
                let sq = square_of(file, rank) as usize;
                let p = self.mailbox[sq];
                let ch = if p == NO_PIECE {
                    '.'
                } else {
                    Piece::from_u8(p).to_char()
                };
                write!(f, " {} |", ch)?;
            }
            writeln!(f)?;
            writeln!(f, "  +---+---+---+---+---+---+---+---+")?;
        }
        writeln!(f, "    a   b   c   d   e   f   g   h")?;
        writeln!(
            f,
            "Side: {:?} | Castling: {} | EP: {} | Zobrist: {:#018x}",
            self.side_to_move,
            self.format_castling(),
            square_to_algebraic(self.ep_square),
            self.hash
        )?;
        write!(f, "FEN: {}", self.to_fen())
    }
}
