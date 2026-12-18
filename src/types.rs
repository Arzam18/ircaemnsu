//! Core chess primitives, constants, bit-packed `Move`, and stack-allocated `MoveList`.

pub type Bitboard = u64;

pub const NO_SQUARE: u8 = 64;
pub const NO_PIECE: u8 = 12;

// Square constants (Little-Endian Rank-File: sq = rank * 8 + file)
pub const A1: u8 = 0;
pub const B1: u8 = 1;
pub const C1: u8 = 2;
pub const D1: u8 = 3;
pub const E1: u8 = 4;
pub const F1: u8 = 5;
pub const G1: u8 = 6;
pub const H1: u8 = 7;

pub const A2: u8 = 8;
pub const B2: u8 = 9;
pub const C2: u8 = 10;
pub const D2: u8 = 11;
pub const E2: u8 = 12;
pub const F2: u8 = 13;
pub const G2: u8 = 14;
pub const H2: u8 = 15;

pub const A3: u8 = 16;
pub const B3: u8 = 17;
pub const C3: u8 = 18;
pub const D3: u8 = 19;
pub const E3: u8 = 20;
pub const F3: u8 = 21;
pub const G3: u8 = 22;
pub const H3: u8 = 23;

pub const A4: u8 = 24;
pub const B4: u8 = 25;
pub const C4: u8 = 26;
pub const D4: u8 = 27;
pub const E4: u8 = 28;
pub const F4: u8 = 29;
pub const G4: u8 = 30;
pub const H4: u8 = 31;

pub const A5: u8 = 32;
pub const B5: u8 = 33;
pub const C5: u8 = 34;
pub const D5: u8 = 35;
pub const E5: u8 = 36;
pub const F5: u8 = 37;
pub const G5: u8 = 38;
pub const H5: u8 = 39;

pub const A6: u8 = 40;
pub const B6: u8 = 41;
pub const C6: u8 = 42;
pub const D6: u8 = 43;
pub const E6: u8 = 44;
pub const F6: u8 = 45;
pub const G6: u8 = 46;
pub const H6: u8 = 47;

pub const A7: u8 = 48;
pub const B7: u8 = 49;
pub const C7: u8 = 50;
pub const D7: u8 = 51;
pub const E7: u8 = 52;
pub const F7: u8 = 53;
pub const G7: u8 = 54;
pub const H7: u8 = 55;

pub const A8: u8 = 56;
pub const B8: u8 = 57;
pub const C8: u8 = 58;
pub const D8: u8 = 59;
pub const E8: u8 = 60;
pub const F8: u8 = 61;
pub const G8: u8 = 62;
pub const H8: u8 = 63;

#[inline(always)]
pub const fn square_of(file: u8, rank: u8) -> u8 {
    rank * 8 + file
}

#[inline(always)]
pub const fn file_of(sq: usize) -> usize {
    sq & 7
}

#[inline(always)]
pub const fn rank_of(sq: usize) -> usize {
    sq >> 3
}

pub fn square_to_algebraic(sq: u8) -> String {
    if sq >= 64 {
        return String::from("-");
    }
    let file = (b'a' + (sq & 7)) as char;
    let rank = (b'1' + (sq >> 3)) as char;
    let mut s = String::with_capacity(2);
    s.push(file);
    s.push(rank);
    s
}

pub fn algebraic_to_square(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 {
        return None;
    }
    let f = bytes[0];
    let r = bytes[1];
    if !(b'a'..=b'h').contains(&f) || !(b'1'..=b'8').contains(&r) {
        return None;
    }
    Some(square_of(f - b'a', r - b'1'))
}

#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline(always)]
    pub const fn flip(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl PieceType {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline(always)]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => PieceType::Pawn,
            1 => PieceType::Knight,
            2 => PieceType::Bishop,
            3 => PieceType::Rook,
            4 => PieceType::Queen,
            5 => PieceType::King,
            _ => unreachable!(),
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Piece {
    WhitePawn = 0,
    WhiteKnight = 1,
    WhiteBishop = 2,
    WhiteRook = 3,
    WhiteQueen = 4,
    WhiteKing = 5,
    BlackPawn = 6,
    BlackKnight = 7,
    BlackBishop = 8,
    BlackRook = 9,
    BlackQueen = 10,
    BlackKing = 11,
}

impl Piece {
    #[inline(always)]
    pub const fn new(color: Color, pt: PieceType) -> Self {
        let idx = (color as u8) * 6 + (pt as u8);
        Self::from_u8(idx)
    }

    #[inline(always)]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => Piece::WhitePawn,
            1 => Piece::WhiteKnight,
            2 => Piece::WhiteBishop,
            3 => Piece::WhiteRook,
            4 => Piece::WhiteQueen,
            5 => Piece::WhiteKing,
            6 => Piece::BlackPawn,
            7 => Piece::BlackKnight,
            8 => Piece::BlackBishop,
            9 => Piece::BlackRook,
            10 => Piece::BlackQueen,
            11 => Piece::BlackKing,
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub const fn color(self) -> Color {
        if (self as u8) < 6 {
            Color::White
        } else {
            Color::Black
        }
    }

    #[inline(always)]
    pub const fn to_char(self) -> char {
        match self {
            Piece::WhitePawn => 'P',
            Piece::WhiteKnight => 'N',
            Piece::WhiteBishop => 'B',
            Piece::WhiteRook => 'R',
            Piece::WhiteQueen => 'Q',
            Piece::WhiteKing => 'K',
            Piece::BlackPawn => 'p',
            Piece::BlackKnight => 'n',
            Piece::BlackBishop => 'b',
            Piece::BlackRook => 'r',
            Piece::BlackQueen => 'q',
            Piece::BlackKing => 'k',
        }
    }

    pub const fn from_char(c: char) -> Option<Self> {
        match c {
            'P' => Some(Piece::WhitePawn),
            'N' => Some(Piece::WhiteKnight),
            'B' => Some(Piece::WhiteBishop),
            'R' => Some(Piece::WhiteRook),
            'Q' => Some(Piece::WhiteQueen),
            'K' => Some(Piece::WhiteKing),
            'p' => Some(Piece::BlackPawn),
            'n' => Some(Piece::BlackKnight),
            'b' => Some(Piece::BlackBishop),
            'r' => Some(Piece::BlackRook),
            'q' => Some(Piece::BlackQueen),
            'k' => Some(Piece::BlackKing),
            _ => None,
        }
    }
}

#[inline(always)]
pub const fn piece_type_from_u8(p: u8) -> PieceType {
    let pt = if p >= 6 { p - 6 } else { p };
    PieceType::from_index(pt as usize)
}

// Castling rights bits
pub const WK_CASTLE: u8 = 0b0001;
pub const WQ_CASTLE: u8 = 0b0010;
pub const BK_CASTLE: u8 = 0b0100;
pub const BQ_CASTLE: u8 = 0b1000;

const fn build_castling_rights_mask() -> [u8; 64] {
    let mut mask = [0b1111u8; 64];
    mask[A1 as usize] = 0b1101;
    mask[E1 as usize] = 0b1100;
    mask[H1 as usize] = 0b1110;
    mask[A8 as usize] = 0b0111;
    mask[E8 as usize] = 0b0011;
    mask[H8 as usize] = 0b1011;
    mask
}

pub const CASTLING_RIGHTS_MASK: [u8; 64] = build_castling_rights_mask();

// Bit-packed 16-bit Move flags (bits 12..=15)
pub const MOVE_QUIET: u16 = 0b0000;
pub const MOVE_DOUBLE_PAWN_PUSH: u16 = 0b0001;
pub const MOVE_KING_CASTLE: u16 = 0b0010;
pub const MOVE_QUEEN_CASTLE: u16 = 0b0011;
pub const MOVE_CAPTURE: u16 = 0b0100;
pub const MOVE_EP_CAPTURE: u16 = 0b0101;
pub const MOVE_PROMO_KNIGHT: u16 = 0b1000;
pub const MOVE_PROMO_BISHOP: u16 = 0b1001;
pub const MOVE_PROMO_ROOK: u16 = 0b1010;
pub const MOVE_PROMO_QUEEN: u16 = 0b1011;
pub const MOVE_PROMO_CAPTURE_KNIGHT: u16 = 0b1100;
pub const MOVE_PROMO_CAPTURE_BISHOP: u16 = 0b1101;
pub const MOVE_PROMO_CAPTURE_ROOK: u16 = 0b1110;
pub const MOVE_PROMO_CAPTURE_QUEEN: u16 = 0b1111;

/// Bit-packed 16-bit chess move:
/// - bits 0..=5: source square (`0..63`)
/// - bits 6..=11: target square (`0..63`)
/// - bits 12..=15: move flags (quiet, double push, castling, capture, EP, promotions)
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Move(u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: u8, to: u8, flags: u16) -> Self {
        Self(((from as u16) & 0x3F) | (((to as u16) & 0x3F) << 6) | ((flags & 0x0F) << 12))
    }

    #[inline(always)]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline(always)]
    pub const fn from_raw(raw: u16) -> Self {
        Self(raw)
    }

    #[inline(always)]
    pub const fn from(self) -> u8 {
        (self.0 & 0x3F) as u8
    }

    #[inline(always)]
    pub const fn to(self) -> u8 {
        ((self.0 >> 6) & 0x3F) as u8
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        (self.0 >> 12) & 0x0F
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 0b0100) != 0
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 0b1000) != 0
    }

    #[inline(always)]
    pub const fn promotion_piece_type(self) -> PieceType {
        match self.flags() & 0b0011 {
            0 => PieceType::Knight,
            1 => PieceType::Bishop,
            2 => PieceType::Rook,
            _ => PieceType::Queen,
        }
    }

    #[inline]
    pub fn matches_uci_parts(self, from: u8, to: u8, promo: Option<PieceType>) -> bool {
        self.from() == from
            && self.to() == to
            && if self.is_promotion() {
                Some(self.promotion_piece_type()) == promo
            } else {
                promo.is_none()
            }
    }

    pub fn to_uci(self) -> String {
        if self == Self::NULL {
            return String::from("0000");
        }
        let mut s = String::with_capacity(5);
        s.push_str(&square_to_algebraic(self.from()));
        s.push_str(&square_to_algebraic(self.to()));
        if self.is_promotion() {
            let p = match self.promotion_piece_type() {
                PieceType::Knight => 'n',
                PieceType::Bishop => 'b',
                PieceType::Rook => 'r',
                PieceType::Queen => 'q',
                _ => unreachable!(),
            };
            s.push(p);
        }
        s
    }
}

pub fn parse_uci_move(s: &str) -> Option<(u8, u8, Option<PieceType>)> {
    let b = s.as_bytes();
    if b.len() != 4 && b.len() != 5 {
        return None;
    }
    let from = algebraic_to_square(&s[0..2])?;
    let to = algebraic_to_square(&s[2..4])?;
    let promo = if b.len() == 5 {
        Some(match b[4].to_ascii_lowercase() {
            b'q' => PieceType::Queen,
            b'r' => PieceType::Rook,
            b'b' => PieceType::Bishop,
            b'n' => PieceType::Knight,
            _ => return None,
        })
    } else {
        None
    };
    Some((from, to, promo))
}

pub const MAX_MOVES: usize = 256;

/// Fixed-size stack-allocated move list (zero heap allocation in hot paths).
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            moves: [Move::NULL; MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < MAX_MOVES);
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [Move] {
        &mut self.moves[..self.len]
    }
}
