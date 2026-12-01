#![cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]

use super::{Accumulator, HIDDEN_SIZE, Network, QA, feature_index};
use shakmaty::{Color, Piece, Role, Square};

/// Square Clipped ReLU - Activation Function.
/// Note that this takes the i16s in the accumulator to i32s.
/// Range is 0.0 .. 1.0 (in other words, 0 to QA*QA quantized).
#[inline]
fn screlu(x: i16) -> i32 {
    let y = i32::from(x).clamp(0, i32::from(QA));
    y * y
}

/// Dot product of SCReLU(acc) with the output weights, for both perspectives.
/// Returns the raw sum, quantised at QA * QA * QB, before the final rescaling.
#[inline]
pub(super) fn dot(net: &Network, us: &Accumulator, them: &Accumulator) -> i32 {
    let mut out = 0;
    for (acc, w) in [
        (us, &net.output_weights[..HIDDEN_SIZE]),
        (them, &net.output_weights[HIDDEN_SIZE..]),
    ] {
        for (&x, &w) in acc.vals.iter().zip(w) {
            out += screlu(x) * i32::from(w);
        }
    }
    out
}

#[inline]
pub(super) fn add_piece(acc: &mut [Accumulator; 2], color: Color, role: Role, sq: Square) {
    let piece = Piece { color, role };
    acc[0].add_feature(feature_index(Color::White, piece, sq), &super::NNUE);
    acc[1].add_feature(feature_index(Color::Black, piece, sq), &super::NNUE);
}

#[inline]
pub(super) fn remove_piece(acc: &mut [Accumulator; 2], color: Color, role: Role, sq: Square) {
    let piece = Piece { color, role };
    acc[0].remove_feature(feature_index(Color::White, piece, sq), &super::NNUE);
    acc[1].remove_feature(feature_index(Color::Black, piece, sq), &super::NNUE);
}
