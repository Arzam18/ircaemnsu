//! Compile-time deterministic Zobrist hashing keys.

/// Deterministic SplitMix64 step for compile-time key generation.
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct ZobristKeys {
    pub pieces: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub en_passant: [u64; 8],
    pub side_to_move: u64,
}

impl ZobristKeys {
    const fn new() -> Self {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut pieces = [[0u64; 64]; 12];
        let mut castling = [0u64; 16];
        let mut en_passant = [0u64; 8];

        let mut p = 0;
        while p < 12 {
            let mut sq = 0;
            while sq < 64 {
                pieces[p][sq] = splitmix64(&mut seed);
                sq += 1;
            }
            p += 1;
        }

        let mut c = 0;
        while c < 16 {
            castling[c] = splitmix64(&mut seed);
            c += 1;
        }

        let mut f = 0;
        while f < 8 {
            en_passant[f] = splitmix64(&mut seed);
            f += 1;
        }

        let side_to_move = splitmix64(&mut seed);

        Self {
            pieces,
            castling,
            en_passant,
            side_to_move,
        }
    }
}

pub const ZOBRIST: ZobristKeys = ZobristKeys::new();
