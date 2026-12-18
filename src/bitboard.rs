//! Bitboard constants, helpers, non-sliding attack tables, line/between masks,
//! and compile-time initialized Fancy Magic Bitboards for sliding pieces.

use std::hint::black_box;

use crate::types::{file_of, rank_of, Bitboard, Color};

pub const FILE_A: Bitboard = 0x0101_0101_0101_0101;
pub const FILE_B: Bitboard = FILE_A << 1;
pub const FILE_G: Bitboard = FILE_A << 6;
pub const FILE_H: Bitboard = FILE_A << 7;

pub const NOT_FILE_A: Bitboard = !FILE_A;
pub const NOT_FILE_H: Bitboard = !FILE_H;
pub const NOT_FILE_AB: Bitboard = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: Bitboard = !(FILE_G | FILE_H);

pub const RANK_1: Bitboard = 0x0000_0000_0000_00FF;
pub const RANK_2: Bitboard = RANK_1 << 8;
pub const RANK_3: Bitboard = RANK_1 << 16;
pub const RANK_6: Bitboard = RANK_1 << 40;
pub const RANK_7: Bitboard = RANK_1 << 48;
pub const RANK_8: Bitboard = RANK_1 << 56;

pub const BISHOP_TABLE_SIZE: usize = 5_248;
pub const ROOK_TABLE_SIZE: usize = 102_400;

pub const BISHOP_MAGICS: [u64; 64] = [
    0x2010100240802204, 0x0008903C0080260A, 0x7010044050409402, 0x0408204040120421,
    0x08020211040A0014, 0x11A0882009640401, 0x4002009484401022, 0x10001202012008C0,
    0x0200400208220082, 0x0010100102008608, 0x0080084A04102140, 0x2010044100200840,
    0x8040040420202401, 0x8014A43008080040, 0x8010110088044000, 0x2210004844146014,
    0x0008000409100400, 0x0409000202080A10, 0x0008009008404008, 0x0008000402480800,
    0x0826010412022000, 0x4001000809081200, 0x0804400404020888, 0x8862000100414400,
    0x8E12401408B00480, 0x4E212000C4082200, 0x8014010010010020, 0x2864480004820040,
    0x0110030030200800, 0x9200A20101004200, 0x0204084048880460, 0x2244950A88804800,
    0x2002201000200200, 0x0004020300089005, 0x000A011000010640, 0x0002010042340040,
    0x0304038400420030, 0x8282089600010040, 0x40020445080C0084, 0x003808A081030048,
    0x0600904460383104, 0x08810118A2002000, 0x0401004030081200, 0x20004A4010400200,
    0x0816443008800404, 0x20A00E1042040040, 0xC008085100488402, 0x2008080080201091,
    0x420C047402080014, 0x0002211802308001, 0x021070440C046100, 0x0000002442088042,
    0x1010801020220000, 0x806040C448008180, 0x0008501002004810, 0x8004288200420040,
    0x0000440088011080, 0x0000410088010808, 0x4040000024220802, 0x000000020020A800,
    0x101000210803040B, 0x2020814084488080, 0xA908400202022200, 0x0090203224094053,
];

pub const ROOK_MAGICS: [u64; 64] = [
    0x2080001620400080, 0x0440029000406004, 0x0080200010008008, 0x0100082010000502,
    0x0480040002800800, 0x8880140012008001, 0x42002C0588020029, 0x8200022213048044,
    0x0409800180C00020, 0x0012002041020094, 0x5002801000A00080, 0x8802002012000B40,
    0x0000800400800800, 0x0002808004000200, 0x2401010401000200, 0x08C0802080004100,
    0x0080114001406000, 0x00D0004000200048, 0x0000410010200109, 0x0008008008100080,
    0x4004008008000481, 0x8104008002008004, 0x4000040008820150, 0x0000020000440081,
    0x1000800080204002, 0x0040008100310040, 0x0208104200220080, 0x2100100100210008,
    0x2280110100080004, 0x8000020080040080, 0x9800888400100102, 0x0000802080004100,
    0x2020004000808000, 0x0823C02002401000, 0x1611004011002001, 0x0000081001002100,
    0x1010080080800400, 0x8000040080800200, 0x0300100204008801, 0x2812050486000044,
    0x2000814000218005, 0x0410002000404000, 0x3810004020010100, 0x2001001000210008,
    0x2048000400088080, 0x8000040002008080, 0x0800020001008080, 0x0180208400520021,
    0x0080448001002300, 0x4204804001002500, 0x014120118A420200, 0x0100080080100080,
    0x9008000804008080, 0x1000040080020080, 0x1284280230010400, 0x0804110084204200,
    0x0042214100508001, 0x0300204000108101, 0x0100200100100C41, 0x0420852100100009,
    0x008200A41008204A, 0x0282000448011062, 0x0008008228100144, 0x0A000C0085005022,
];

#[inline(always)]
pub fn pop_lsb(bb: &mut Bitboard) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    sq
}

#[derive(Copy, Clone)]
pub struct Magic {
    pub mask: Bitboard,
    pub magic: u64,
    pub shift: u32,
    pub offset: usize,
}

impl Magic {
    const EMPTY: Self = Self {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    };

    #[inline(always)]
    pub const fn index(&self, occ: Bitboard) -> usize {
        let masked = occ & self.mask;
        let idx = (masked.wrapping_mul(self.magic) >> self.shift) as usize;
        self.offset + idx
    }
}

const fn rook_mask_const(sq: usize) -> Bitboard {
    let r = rank_of(sq) as isize;
    let f = file_of(sq) as isize;
    let mut mask = 0u64;

    let mut nr = r + 1;
    while nr < 7 {
        mask |= 1u64 << ((nr as usize) * 8 + (f as usize));
        nr += 1;
    }
    nr = 1;
    while nr < r {
        mask |= 1u64 << ((nr as usize) * 8 + (f as usize));
        nr += 1;
    }
    let mut nf = f + 1;
    while nf < 7 {
        mask |= 1u64 << ((r as usize) * 8 + (nf as usize));
        nf += 1;
    }
    nf = 1;
    while nf < f {
        mask |= 1u64 << ((r as usize) * 8 + (nf as usize));
        nf += 1;
    }
    mask
}

const fn bishop_mask_const(sq: usize) -> Bitboard {
    let r = rank_of(sq) as isize;
    let f = file_of(sq) as isize;
    let mut mask = 0u64;
    let dirs: [(isize, isize); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

    let mut d = 0;
    while d < 4 {
        let (dr, df) = dirs[d];
        let mut nr = r + dr;
        let mut nf = f + df;
        while nr > 0 && nr < 7 && nf > 0 && nf < 7 {
            mask |= 1u64 << ((nr as usize) * 8 + (nf as usize));
            nr += dr;
            nf += df;
        }
        d += 1;
    }
    mask
}

const fn build_rays() -> [[Bitboard; 64]; 8] {
    let mut rays = [[0u64; 64]; 8];
    let dirs: [(isize, isize); 8] = [
        (1, 0),   // 0: North (+8)
        (-1, 0),  // 1: South (-8)
        (0, 1),   // 2: East  (+1)
        (0, -1),  // 3: West  (-1)
        (1, 1),   // 4: NE    (+9)
        (1, -1),  // 5: NW    (+7)
        (-1, 1),  // 6: SE    (-7)
        (-1, -1), // 7: SW    (-9)
    ];

    let mut d = 0;
    while d < 8 {
        let (dr, df) = dirs[d];
        let mut sq = 0;
        while sq < 64 {
            let mut nr = (sq >> 3) as isize + dr;
            let mut nf = (sq & 7) as isize + df;
            let mut bb = 0u64;
            while nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                bb |= 1u64 << ((nr as usize) * 8 + (nf as usize));
                nr += dr;
                nf += df;
            }
            rays[d][sq] = bb;
            sq += 1;
        }
        d += 1;
    }
    rays
}

static RAYS: [[Bitboard; 64]; 8] = build_rays();

#[inline(always)]
const fn pos_ray(dir: usize, sq: usize, occ: Bitboard) -> Bitboard {
    let mut ray = RAYS[dir][sq];
    let blockers = ray & occ;
    if blockers != 0 {
        let first = blockers.trailing_zeros() as usize;
        ray ^= RAYS[dir][first];
    }
    ray
}

#[inline(always)]
const fn neg_ray(dir: usize, sq: usize, occ: Bitboard) -> Bitboard {
    let mut ray = RAYS[dir][sq];
    let blockers = ray & occ;
    if blockers != 0 {
        let first = 63 - (blockers.leading_zeros() as usize);
        ray ^= RAYS[dir][first];
    }
    ray
}

#[inline(always)]
const fn rook_attacks_fast(sq: usize, occ: Bitboard) -> Bitboard {
    pos_ray(0, sq, occ) | neg_ray(1, sq, occ) | pos_ray(2, sq, occ) | neg_ray(3, sq, occ)
}

#[inline(always)]
const fn bishop_attacks_fast(sq: usize, occ: Bitboard) -> Bitboard {
    pos_ray(4, sq, occ) | pos_ray(5, sq, occ) | neg_ray(6, sq, occ) | neg_ray(7, sq, occ)
}

const fn build_pawn_attacks() -> [[Bitboard; 64]; 2] {
    let mut attacks = [[0u64; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let bb = 1u64 << sq;
        attacks[0][sq] = ((bb << 7) & NOT_FILE_H) | ((bb << 9) & NOT_FILE_A);
        attacks[1][sq] = ((bb >> 9) & NOT_FILE_H) | ((bb >> 7) & NOT_FILE_A);
        sq += 1;
    }
    attacks
}

const fn build_knight_attacks() -> [Bitboard; 64] {
    let mut attacks = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let bb = 1u64 << sq;
        let mut k = 0u64;
        k |= (bb << 17) & NOT_FILE_A;
        k |= (bb << 15) & NOT_FILE_H;
        k |= (bb << 10) & NOT_FILE_AB;
        k |= (bb << 6) & NOT_FILE_GH;
        k |= (bb >> 6) & NOT_FILE_AB;
        k |= (bb >> 10) & NOT_FILE_GH;
        k |= (bb >> 15) & NOT_FILE_A;
        k |= (bb >> 17) & NOT_FILE_H;
        attacks[sq] = k;
        sq += 1;
    }
    attacks
}

const fn build_king_attacks() -> [Bitboard; 64] {
    let mut attacks = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let bb = 1u64 << sq;
        let mut kg = 0u64;
        kg |= bb << 8;
        kg |= bb >> 8;
        kg |= (bb << 1) & NOT_FILE_A;
        kg |= (bb >> 1) & NOT_FILE_H;
        kg |= (bb << 9) & NOT_FILE_A;
        kg |= (bb << 7) & NOT_FILE_H;
        kg |= (bb >> 7) & NOT_FILE_A;
        kg |= (bb >> 9) & NOT_FILE_H;
        attacks[sq] = kg;
        sq += 1;
    }
    attacks
}

const fn build_between_bb() -> [[Bitboard; 64]; 64] {
    let mut between_bb = [[0u64; 64]; 64];
    let mut s1 = 0;
    while s1 < 64 {
        let r1 = rank_of(s1) as isize;
        let f1 = file_of(s1) as isize;
        let mut s2 = 0;
        while s2 < 64 {
            if s1 != s2 {
                let r2 = rank_of(s2) as isize;
                let f2 = file_of(s2) as isize;
                let dr = r2 - r1;
                let df = f2 - f1;
                let abs_dr = if dr < 0 { -dr } else { dr };
                let abs_df = if df < 0 { -df } else { df };
                if r1 == r2 || f1 == f2 || abs_dr == abs_df {
                    let step_r = dr.signum();
                    let step_f = df.signum();
                    let mut cr = r1 + step_r;
                    let mut cf = f1 + step_f;
                    let mut between = 0u64;
                    while cr != r2 || cf != f2 {
                        between |= 1u64 << ((cr as usize) * 8 + (cf as usize));
                        cr += step_r;
                        cf += step_f;
                    }
                    between_bb[s1][s2] = between;
                }
            }
            s2 += 1;
        }
        s1 += 1;
    }
    between_bb
}

const fn build_line_bb() -> [[Bitboard; 64]; 64] {
    let mut line_bb = [[0u64; 64]; 64];
    let mut s1 = 0;
    while s1 < 64 {
        let r1 = rank_of(s1) as isize;
        let f1 = file_of(s1) as isize;
        let mut s2 = 0;
        while s2 < 64 {
            if s1 != s2 {
                let r2 = rank_of(s2) as isize;
                let f2 = file_of(s2) as isize;
                let dr = r2 - r1;
                let df = f2 - f1;
                let abs_dr = if dr < 0 { -dr } else { dr };
                let abs_df = if df < 0 { -df } else { df };
                if r1 == r2 || f1 == f2 {
                    line_bb[s1][s2] =
                        (rook_attacks_fast(s1, 0) & rook_attacks_fast(s2, 0))
                            | (1u64 << s1)
                            | (1u64 << s2);
                } else if abs_dr == abs_df {
                    line_bb[s1][s2] =
                        (bishop_attacks_fast(s1, 0) & bishop_attacks_fast(s2, 0))
                            | (1u64 << s1)
                            | (1u64 << s2);
                }
            }
            s2 += 1;
        }
        s1 += 1;
    }
    line_bb
}

const fn build_magics_meta(is_rook: bool) -> [Magic; 64] {
    let mut magics = [Magic::EMPTY; 64];
    let mut offset = 0usize;
    let mut sq = 0usize;
    while sq < 64 {
        let mask = if is_rook {
            rook_mask_const(sq)
        } else {
            bishop_mask_const(sq)
        };
        let bits = mask.count_ones();
        magics[sq] = Magic {
            mask,
            magic: if is_rook {
                ROOK_MAGICS[sq]
            } else {
                BISHOP_MAGICS[sq]
            },
            shift: 64 - bits,
            offset,
        };
        offset += 1usize << bits;
        sq += 1;
    }
    magics
}

const fn build_bishop_table() -> [Bitboard; BISHOP_TABLE_SIZE] {
    let mut table = [0u64; BISHOP_TABLE_SIZE];
    let mut sq = 0usize;
    while sq < 64 {
        let m = BISHOP_MAGICS_META[sq];
        let count = 1usize << (64 - m.shift);
        let mut occ = 0u64;
        let mut i = 0usize;
        while i < count {
            let idx = (occ.wrapping_mul(m.magic) >> m.shift) as usize;
            table[m.offset + idx] = bishop_attacks_fast(sq, occ);
            occ = occ.wrapping_sub(m.mask) & m.mask;
            i += 1;
        }
        sq += 1;
    }
    table
}

const fn build_rook_table() -> [Bitboard; ROOK_TABLE_SIZE] {
    let mut table = [0u64; ROOK_TABLE_SIZE];
    let mut sq = 0usize;
    while sq < 64 {
        let m = ROOK_MAGICS_META[sq];
        let count = 1usize << (64 - m.shift);
        let mut occ = 0u64;
        let mut i = 0usize;
        while i < count {
            let idx = (occ.wrapping_mul(m.magic) >> m.shift) as usize;
            table[m.offset + idx] = rook_attacks_fast(sq, occ);
            occ = occ.wrapping_sub(m.mask) & m.mask;
            i += 1;
        }
        sq += 1;
    }
    table
}

static PAWN_ATTACKS: [[Bitboard; 64]; 2] = build_pawn_attacks();
static KNIGHT_ATTACKS: [Bitboard; 64] = build_knight_attacks();
static KING_ATTACKS: [Bitboard; 64] = build_king_attacks();
static BETWEEN_BB: [[Bitboard; 64]; 64] = build_between_bb();
static LINE_BB: [[Bitboard; 64]; 64] = build_line_bb();
static BISHOP_MAGICS_META: [Magic; 64] = build_magics_meta(false);
static ROOK_MAGICS_META: [Magic; 64] = build_magics_meta(true);
static BISHOP_ATTACKS: [Bitboard; BISHOP_TABLE_SIZE] = build_bishop_table();
static ROOK_ATTACKS: [Bitboard; ROOK_TABLE_SIZE] = build_rook_table();

pub fn init() {
    black_box(ROOK_ATTACKS[0]);
    black_box(BISHOP_ATTACKS[0]);
}

#[inline(always)]
pub fn pawn_attacks(color: Color, sq: usize) -> Bitboard {
    PAWN_ATTACKS[color.index()][sq]
}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> Bitboard {
    KNIGHT_ATTACKS[sq]
}

#[inline(always)]
pub fn king_attacks(sq: usize) -> Bitboard {
    KING_ATTACKS[sq]
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    BISHOP_ATTACKS[BISHOP_MAGICS_META[sq].index(occ)]
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    ROOK_ATTACKS[ROOK_MAGICS_META[sq].index(occ)]
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: Bitboard) -> Bitboard {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

#[inline(always)]
pub fn between_bb(s1: usize, s2: usize) -> Bitboard {
    BETWEEN_BB[s1][s2]
}

#[inline(always)]
pub fn line_bb(s1: usize, s2: usize) -> Bitboard {
    LINE_BB[s1][s2]
}

#[cfg(test)]
fn slider_attacks_slow(sq: usize, block: Bitboard, dirs: [(isize, isize); 4]) -> Bitboard {
    let r = rank_of(sq) as isize;
    let f = file_of(sq) as isize;
    let mut attacks = 0u64;

    for (dr, df) in dirs {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << ((nr as usize) * 8 + (nf as usize));
            attacks |= bit;
            if (block & bit) != 0 {
                break;
            }
            nr += dr;
            nf += df;
        }
    }
    attacks
}

#[cfg(test)]
pub fn rook_attacks_slow(sq: usize, block: Bitboard) -> Bitboard {
    slider_attacks_slow(sq, block, [(1, 0), (-1, 0), (0, 1), (0, -1)])
}

#[cfg(test)]
pub fn bishop_attacks_slow(sq: usize, block: Bitboard) -> Bitboard {
    slider_attacks_slow(sq, block, [(1, 1), (1, -1), (-1, 1), (-1, -1)])
}
