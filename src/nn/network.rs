// Scalar code is always compiled (it's the fallback, and handy for cross-checking AVX2).
mod scalar;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;

// `imp` is the backend picked at compile time.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use avx2 as imp;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
use scalar as imp;

use shakmaty::{Chess, Color, File, Move, Piece, Position, Role, Square};

const HIDDEN_SIZE: usize = 1024;
const SCALE: i32 = 400;
const QA: i16 = 255;

// WARNING: QB = 64 ensures |w| ≤ 128
// changing it would put w above that bound and potentially break stuff
const QB: i16 = 64;

static NNUE: Network = unsafe { std::mem::transmute(*include_bytes!("networks/Roulx_III.bin")) };

/// This is the quantised format that bullet outputs.
#[repr(C)]
pub struct Network {
    /// Column-Major `HIDDEN_SIZE x 768` matrix.
    /// Values have quantization of QA.
    feature_weights: [Accumulator; 768],
    /// Vector with dimension `HIDDEN_SIZE`.
    /// Values have quantization of QA.
    feature_bias: Accumulator,
    /// Column-Major `1 x (2 * HIDDEN_SIZE)`matrix,
    /// we use it like this to make the code nicer in `Network::evaluate`.
    /// Values have quantization of QB.
    output_weights: [i16; 2 * HIDDEN_SIZE],
    /// Scalar output bias.
    /// Value has quantization of QA * QB.
    output_bias: i16,
}

impl Network {
    pub fn evaluate(&self, us: &Accumulator, them: &Accumulator) -> i32 {
        let mut output = imp::dot(self, us, them);
        output /= i32::from(QA);
        output += i32::from(self.output_bias);
        output *= SCALE;
        output / (i32::from(QA) * i32::from(QB))
    }
}

/// A column of the feature-weights matrix.
/// Note the `align(64)`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    vals: [i16; HIDDEN_SIZE],
}

// Index into the 768 inputs, as seen from `perspective`.
fn feature_index(perspective: Color, piece: Piece, sq: Square) -> usize {
    let piece_type = piece.role as usize - 1; // shakmaty: Pawn = 1 .. King = 6
    // Our pieces occupy 0..384, enemy pieces 384..768
    let side = if piece.color == perspective { 0 } else { 384 };
    let square = match perspective {
        Color::White => sq as usize,
        Color::Black => sq as usize ^ 56, // flip vertically for Black
    };
    side + 64 * piece_type + square
}

impl Accumulator {
    pub fn default() -> Self {
        NNUE.feature_bias
    }

    /// Add a feature to an accumulator.
    pub fn add_feature(&mut self, feature_idx: usize, net: &Network) {
        for (i, d) in self
            .vals
            .iter_mut()
            .zip(&net.feature_weights[feature_idx].vals)
        {
            *i += *d
        }
    }

    /// Remove a feature from an accumulator.
    pub fn remove_feature(&mut self, feature_idx: usize, net: &Network) {
        for (i, d) in self
            .vals
            .iter_mut()
            .zip(&net.feature_weights[feature_idx].vals)
        {
            *i -= *d
        }
    }
}

use imp::{add_piece, remove_piece};

/// Builds both perspective accumulators from scratch. Index 0 = White's view, 1 = Black's.
/// Use at the root of a search.
pub fn refresh(position: &Chess) -> [Accumulator; 2] {
    let mut acc = [Accumulator::default(); 2];
    for (sq, piece) in position.board().iter() {
        add_piece(&mut acc, piece.color, piece.role, sq);
    }
    acc
}

// Updates both accumulators for `mov`, played by `mover` (the side to move BEFORE the move).
pub fn apply_move(acc: &mut [Accumulator; 2], mov: &Move, mover: Color) {
    match *mov {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            remove_piece(acc, mover, role, from);
            if let Some(captured) = capture {
                remove_piece(acc, !mover, captured, to);
            }
            add_piece(acc, mover, promotion.unwrap_or(role), to);
        }
        Move::EnPassant { from, to } => {
            // the captured pawn sits on the destination file, on the mover's starting rank
            let captured_sq = Square::from_coords(to.file(), from.rank());
            remove_piece(acc, mover, Role::Pawn, from);
            remove_piece(acc, !mover, Role::Pawn, captured_sq);
            add_piece(acc, mover, Role::Pawn, to);
        }
        Move::Castle { king, rook } => {
            // shakmaty stores castling as king square -> rook square
            let rank = king.rank();
            let (king_to, rook_to) = if (rook as u32) > (king as u32) {
                (
                    Square::from_coords(File::G, rank),
                    Square::from_coords(File::F, rank),
                )
            } else {
                (
                    Square::from_coords(File::C, rank),
                    Square::from_coords(File::D, rank),
                )
            };
            remove_piece(acc, mover, Role::King, king);
            remove_piece(acc, mover, Role::Rook, rook);
            add_piece(acc, mover, Role::King, king_to);
            add_piece(acc, mover, Role::Rook, rook_to);
        }
        Move::Put { .. } => unreachable!("Poor truck doesn't understand this move..."),
    }
}

pub fn evaluate(acc: &[Accumulator; 2], stm: Color) -> i32 {
    let (us, them) = match stm {
        Color::White => (&acc[0], &acc[1]),
        Color::Black => (&acc[1], &acc[0]),
    };
    NNUE.evaluate(us, them)
}
