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
}

pub struct CorrectionHistory {
    pub pawn_corr: CorrectionTable,
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self {
            pawn_corr: CorrectionTable::default(),
        }
    }

    pub fn update(&mut self, position: &Chess, depth: usize, static_eval: i32, best_score: i32) {
        let turn = position.turn();
        let board = position.board();
        let diff = best_score - static_eval;
        let bonus = (219 * depth as i32 * diff / 84).clamp(-4070, 2842);

        self.pawn_corr.update(turn, get_pawn_hash(board), bonus);
    }

    #[inline(always)]
    pub fn correction(&self, position: &Chess) -> i32 {
        let hash = get_pawn_hash(position.board());
        let p = self.pawn_corr.entries[position.turn() as usize][CorrectionTable::index(hash)];

        ((p * 100) / 70) / CORR_GRAIN
    }
}

fn get_pawn_hash(board: &Board) -> TTHash {
    let mut hash: TTHash = TTHash::from(0);

    for sq in board.pawns() {
        hash ^= TTHash::zobrist_for_piece(
            sq,
            Piece {
                color: board.color_at(sq).unwrap(),
                role: Role::Pawn,
            },
        );
    }

    hash
}
