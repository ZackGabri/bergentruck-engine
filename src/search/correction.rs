use Color::{Black, White};
use Role::*;
use shakmaty::{Board, Chess, Color, Move, Piece, Position, Role, zobrist::ZobristValue};

use crate::{
    search::negamax::{MoveStackEntry, Negamax},
    transposition_table::TTHash,
};

const CORR_SIZE: usize = 16_384;
const CORR_GRAIN: i32 = 280;

const CONT_CORR_PLIES: [usize; 2] = [1, 2];
const CONT_CORR_COUNT: usize = CONT_CORR_PLIES.len();
const CONT_WEIGHTS: [i32; 2] = [97, 132];
const CONT_BONUS: [(i32, i32, i32, i32); 2] = [(202, 95, -4329, 3189), (207, 117, -4248, 3099)];

pub struct CorrectionTable<const N: usize> {
    pub entries: Box<[[i32; N]; 2]>,
}

impl<const N: usize> Default for CorrectionTable<N> {
    fn default() -> Self {
        Self {
            entries: unsafe { Box::new_zeroed().assume_init() },
        }
    }
}

impl<const N: usize> CorrectionTable<N> {
    fn update(&mut self, side: Color, hash: TTHash, bonus: i32) {
        let index = Self::index(hash);
        let entry = &mut self.entries[side as usize][index];

        Negamax::gravity(entry, bonus);
    }

    #[inline(always)]
    fn index(hash: TTHash) -> usize {
        hash.0 as usize & (N - 1)
    }

    #[inline(always)]
    fn get(&self, color: Color, hash: TTHash) -> i32 {
        self.entries[color as usize][Self::index(hash)]
    }
}

#[derive(Default)]
pub struct CorrectionHistory {
    pub pawn_corr: CorrectionTable<CORR_SIZE>,
    pub nonpawn_corr: [CorrectionTable<CORR_SIZE>; 2],
    pub major_corr: CorrectionTable<CORR_SIZE>,
    pub minor_corr: CorrectionTable<CORR_SIZE>,

    // 4096 = 64 * 64, basically a from-to table
    pub cont_corr: [CorrectionTable<4096>; CONT_CORR_COUNT],
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(
        &mut self,
        position: &Chess,
        stack: &[MoveStackEntry],
        depth: usize,
        ply: usize,
        static_eval: i32,
        best_score: i32,
    ) {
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

        for (i, &offset) in CONT_CORR_PLIES.iter().enumerate() {
            if let Some(key) = prev_move_key(stack, ply, offset) {
                let (mult, div, min, max) = CONT_BONUS[i];
                let cont_bonus = (mult * depth as i32 * diff / div).clamp(min, max);
                self.cont_corr[i].update(turn, key, cont_bonus);
            }
        }
    }

    #[inline(always)]
    pub fn correction(&self, position: &Chess, stack: &[MoveStackEntry], ply: usize) -> i32 {
        let turn = position.turn();
        let board = position.board();

        let pawn_history = self.pawn_corr.get(turn, pawn_hash(board));
        let white_history = self.nonpawn_corr[White as usize].get(turn, nonpawn_hash(board, White));
        let black_history = self.nonpawn_corr[Black as usize].get(turn, nonpawn_hash(board, Black));

        let pawn_value = pawn_history * 100 / 70;
        let white_value = white_history * 100 / 72;
        let black_value = black_history * 100 / 72;

        let major_history = self.major_corr.get(turn, major_hash(board));
        let minor_history = self.minor_corr.get(turn, minor_hash(board));

        let mut cont = 0;
        for (i, &offset) in CONT_CORR_PLIES.iter().enumerate() {
            if let Some(key) = prev_move_key(stack, ply, offset) {
                cont += self.cont_corr[i].get(turn, key) * 100 / CONT_WEIGHTS[i];
            }
        }

        (pawn_value + white_value + black_value + minor_history + major_history + cont) / CORR_GRAIN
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

#[inline(always)]
fn prev_move_key(stack: &[MoveStackEntry], ply: usize, offset: usize) -> Option<TTHash> {
    if ply < offset {
        return None;
    }

    let mv: Move = stack[ply - offset].mov?;
    Some(TTHash::from(((mv.from()? as u64) << 6) | mv.to() as u64))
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
