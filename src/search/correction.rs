use Color::{Black, White};
use Role::*;
use shakmaty::{Board, Chess, Color, Piece, Position, Role, zobrist::ZobristValue};

use crate::{search::negamax::Negamax, transposition_table::TTHash};

const CORR_SIZE: usize = 16_384;
const CORR_GRAIN: i32 = 256;

pub struct CorrectionTable {
    pub entries: Box<[[i32; CORR_SIZE]; 2]>,
}

impl Default for CorrectionTable {
    fn default() -> Self {
        Self {
            entries: unsafe { Box::new_zeroed().assume_init() },
        }
    }
}

impl CorrectionTable {
    fn update(&mut self, side: Color, hash: TTHash, bonus: i32) {
        let index = Self::index(hash);
        let entry = &mut self.entries[side as usize][index];

        Negamax::gravity(entry, bonus);
    }

    #[inline(always)]
    fn index(hash: TTHash) -> usize {
        hash.0 as usize & (CORR_SIZE - 1)
    }

    #[inline(always)]
    fn get(&self, color: Color, hash: TTHash) -> i32 {
        self.entries[color as usize][Self::index(hash)]
    }
}

#[derive(Default)]
pub struct CorrectionHistory {
    pub pawn_corr: CorrectionTable,
    pub nonpawn_corr: [CorrectionTable; 2],
    pub major_corr: CorrectionTable,
    pub minor_corr: CorrectionTable,
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, position: &Chess, depth: usize, static_eval: i32, best_score: i32) {
        let turn = position.turn();
        let board = position.board();
        let diff = best_score - static_eval;

        let pawn_bonus = (219 * depth as i32 * diff / 84).clamp(-4070, 2842);
        let pawn_key = pawn_hash(board);
        self.pawn_corr.update(turn, pawn_key, pawn_bonus);

        let nonpawn_bonus = (217 * depth as i32 * diff / 79).clamp(-4194, 3011);
        let nonpawn_key_w = nonpawn_hash(board, White);
        let nonpawn_key_b = nonpawn_hash(board, Black);
        self.nonpawn_corr[White as usize].update(turn, nonpawn_key_w, nonpawn_bonus);
        self.nonpawn_corr[Black as usize].update(turn, nonpawn_key_b, nonpawn_bonus);

        let major_bonus = (228 * depth as i32 * diff / 99).clamp(-3879, 3441);
        let major_key = major_hash(board);
        self.major_corr.update(turn, major_key, major_bonus);

        let minor_bonus = (197 * depth as i32 * diff / 99).clamp(-4514, 3552);
        let minor_key = minor_hash(board);
        self.minor_corr.update(turn, minor_key, minor_bonus);
    }

    #[inline(always)]
    pub fn correction(&self, position: &Chess) -> i32 {
        let turn = position.turn();
        let board = position.board();

        let pawn_history = self.pawn_corr.get(turn, pawn_hash(board));
        let white_history = self.nonpawn_corr[White as usize].get(turn, nonpawn_hash(board, White));
        let black_history = self.nonpawn_corr[Black as usize].get(turn, nonpawn_hash(board, Black));
        let major_history = self.major_corr.get(turn, major_hash(board));
        let minor_history = self.minor_corr.get(turn, minor_hash(board));

        let pawn_value = pawn_history * 100 / 70;
        let white_value = white_history * 100 / 72;
        let black_value = black_history * 100 / 72;
        let major_value = major_history * 100 / 105;
        let minor_value = minor_history * 100 / 63;

        (pawn_value + white_value + black_value + major_value + minor_value) / CORR_GRAIN
    }
}

#[inline(always)]
fn piece_hash(board: &Board, piece: Piece) -> TTHash {
    let mut hash = TTHash::from(0);
    for sq in board.by_piece(piece) {
        hash ^= TTHash::zobrist_for_piece(sq, piece);
    }
    hash
}

pub fn pawn_hash(board: &Board) -> TTHash {
    piece_hash(board, Color::White.pawn()) ^ piece_hash(board, Color::Black.pawn())
}

pub fn nonpawn_hash(board: &Board, color: Color) -> TTHash {
    let mut h = TTHash::from(0);
    for role in [Knight, Bishop, Rook, Queen, King] {
        h ^= piece_hash(board, Piece { color, role });
    }
    h
}

pub fn major_hash(board: &Board) -> TTHash {
    let mut h = TTHash::from(0);

    for role in [Rook, Queen, King] {
        h ^= piece_hash(board, Piece { color: White, role });
        h ^= piece_hash(board, Piece { color: Black, role });
    }

    h
}

pub fn minor_hash(board: &Board) -> TTHash {
    let mut h = TTHash::from(0);

    for role in [Knight, Bishop, King] {
        h ^= piece_hash(board, Piece { color: White, role });
        h ^= piece_hash(board, Piece { color: Black, role });
    }

    h
}
