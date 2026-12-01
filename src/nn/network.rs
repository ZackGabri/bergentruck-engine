use shakmaty::{Chess, Color, File, Move, Piece, Position, Role, Square};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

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

/// Horizontal sum of the eight i32 lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn hsum_epi32(v: __m256i) -> i32 {
    unsafe {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s = _mm_add_epi32(lo, hi); // 8 -> 4 lanes
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s)); // 4 -> 2
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s)); // 2 -> 1
        _mm_cvtsi128_si32(s)
    }
}

impl Network {
    /// Dot product of SCReLU(acc) with the output weights, for both perspectives.
    /// Returns the raw sum, quantised at QA * QA * QB, before the final rescaling.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    fn dot(&self, us: &Accumulator, them: &Accumulator) -> i32 {
        const CHUNKS: usize = HIDDEN_SIZE / 16; // 16 x i16 per 256-bit register

        unsafe {
            let zero = _mm256_setzero_si256();
            let qa = _mm256_set1_epi16(QA);
            let mut sum = zero;

            for (acc, w) in [
                (us, &self.output_weights[..HIDDEN_SIZE]),
                (them, &self.output_weights[HIDDEN_SIZE..]),
            ] {
                let a = acc.vals.as_ptr() as *const __m256i;
                let w = w.as_ptr() as *const __m256i;

                for i in 0..CHUNKS {
                    // Accumulator is align(64), so aligned loads are fine.
                    let x = _mm256_load_si256(a.add(i));
                    let wt = _mm256_loadu_si256(w.add(i));

                    // Clipped ReLU: clamp to [0, QA]
                    let v = _mm256_min_epi16(_mm256_max_epi16(x, zero), qa);

                    // (v * w) stays in i16, requires |w| <= 128
                    let vw = _mm256_mullo_epi16(v, wt);

                    // (v * w) * v, with adjacent i16 pairs summed into i32 lanes
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vw, v));
                }
            }
            hsum_epi32(sum)
        }
    }

    // Scalar fallback for non-AVX2 builds.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    #[inline]
    fn dot(&self, us: &Accumulator, them: &Accumulator) -> i32 {
        #[inline]
        /// Square Clipped ReLU - Activation Function.
        /// Note that this takes the i16s in the accumulator to i32s.
        /// Range is 0.0 .. 1.0 (in other words, 0 to QA*QA quantized).
        fn screlu(x: i16) -> i32 {
            let y = i32::from(x).clamp(0, i32::from(QA));
            y * y
        }

        let mut out = 0;
        for (acc, w) in [
            (us, &self.output_weights[..HIDDEN_SIZE]),
            (them, &self.output_weights[HIDDEN_SIZE..]),
        ] {
            for (&x, &w) in acc.vals.iter().zip(w) {
                out += screlu(x) * i32::from(w);
            }
        }
        out
    }

    pub fn evaluate(&self, us: &Accumulator, them: &Accumulator) -> i32 {
        let mut output = self.dot(us, them);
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

/// Builds both perspective accumulators from scratch. Index 0 = White's view, 1 = Black's.
/// Use at the root of a search.
pub fn refresh(position: &Chess) -> [Accumulator; 2] {
    let mut acc = [Accumulator::default(); 2];
    for (sq, piece) in position.board().iter() {
        add_piece(&mut acc, piece.color, piece.role, sq);
    }
    acc
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[unsafe(naked)]
extern "win64" fn add_piece(acc: &mut [Accumulator; 2], color: Color, role: Role, sq: Square) {
    std::arch::naked_asm!(
        "movzx eax, r8b",
        "xor r10d, r10d",
        "mov r11d, 786432",
        "movzx r9d, r9b",
        "shl eax, 6",
        "lea r8, [rax - 64]",
        "add rax, 320",
        "test dl, dl",
        "lea rdx, [rip + {nnue}]",
        "cmovne r11d, r10d",
        "cmove rax, r8",
        "shl r8, 11",
        "add r11, rdx",
        "or rax, r9",
        "shl r9d, 11",
        "add r8, r11",
        "xor rax, 56",
        "add r9, r8",
        "shl rax, 11",
        "add rax, rdx",
        "lea rdx, [rcx + 2048]",
        ".L000:",
        "vmovdqa ymm0, ymmword ptr [rcx]",
        "vmovdqa ymm1, ymmword ptr [rcx + 32]",
        "vmovdqa ymm2, ymmword ptr [rcx + 64]",
        "vmovdqa ymm3, ymmword ptr [rcx + 96]",
        "vpaddw ymm0, ymm0, ymmword ptr [r9]",
        "vpaddw ymm1, ymm1, ymmword ptr [r9 + 32]",
        "vpaddw ymm2, ymm2, ymmword ptr [r9 + 64]",
        "vpaddw ymm3, ymm3, ymmword ptr [r9 + 96]",
        "vmovdqa ymmword ptr [rcx], ymm0",
        "vmovdqa ymmword ptr [rcx + 32], ymm1",
        "vmovdqa ymmword ptr [rcx + 64], ymm2",
        "vmovdqa ymmword ptr [rcx + 96], ymm3",
        "add r9, 128",
        "add rcx, 128",
        "cmp rcx, rdx",
        "jne short .L000",
        "add rdx, 2048",
        ".L001:",
        "vmovdqa ymm0, ymmword ptr [rcx]",
        "vmovdqa ymm1, ymmword ptr [rcx + 32]",
        "vmovdqa ymm2, ymmword ptr [rcx + 64]",
        "vmovdqa ymm3, ymmword ptr [rcx + 96]",
        "vpaddw ymm0, ymm0, ymmword ptr [rax]",
        "vpaddw ymm1, ymm1, ymmword ptr [rax + 32]",
        "vpaddw ymm2, ymm2, ymmword ptr [rax + 64]",
        "vpaddw ymm3, ymm3, ymmword ptr [rax + 96]",
        "vmovdqa ymmword ptr [rcx], ymm0",
        "vmovdqa ymmword ptr [rcx + 32], ymm1",
        "vmovdqa ymmword ptr [rcx + 64], ymm2",
        "vmovdqa ymmword ptr [rcx + 96], ymm3",
        "add rax, 128",
        "add rcx, 128",
        "cmp rcx, rdx",
        "jne short .L001",
        "vzeroupper",
        "ret",
        nnue = sym NNUE,
    )
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[unsafe(naked)]
extern "win64" fn remove_piece(acc: &mut [Accumulator; 2], color: Color, role: Role, sq: Square) {
    std::arch::naked_asm!(
        "movzx eax, r8b",
        "xor r10d, r10d",
        "mov r11d, 786432",
        "movzx r9d, r9b",
        "shl eax, 6",
        "lea r8, [rax - 64]",
        "add rax, 320",
        "test dl, dl",
        "lea rdx, [rip + {nnue}]",
        "cmovne r11d, r10d",
        "cmove rax, r8",
        "shl r8, 11",
        "add r11, rdx",
        "or rax, r9",
        "shl r9d, 11",
        "add r8, r11",
        "xor rax, 56",
        "add r9, r8",
        "shl rax, 11",
        "add rax, rdx",
        "lea rdx, [rcx + 2048]",
        ".L002:",
        "vmovdqa ymm0, ymmword ptr [rcx]",
        "vmovdqa ymm1, ymmword ptr [rcx + 32]",
        "vmovdqa ymm2, ymmword ptr [rcx + 64]",
        "vmovdqa ymm3, ymmword ptr [rcx + 96]",
        "vpsubw ymm0, ymm0, ymmword ptr [r9]",
        "vpsubw ymm1, ymm1, ymmword ptr [r9 + 32]",
        "vpsubw ymm2, ymm2, ymmword ptr [r9 + 64]",
        "vpsubw ymm3, ymm3, ymmword ptr [r9 + 96]",
        "vmovdqa ymmword ptr [rcx], ymm0",
        "vmovdqa ymmword ptr [rcx + 32], ymm1",
        "vmovdqa ymmword ptr [rcx + 64], ymm2",
        "vmovdqa ymmword ptr [rcx + 96], ymm3",
        "add r9, 128",
        "add rcx, 128",
        "cmp rcx, rdx",
        "jne short .L002",
        "add rdx, 2048",
        ".L003:",
        "vmovdqa ymm0, ymmword ptr [rcx]",
        "vmovdqa ymm1, ymmword ptr [rcx + 32]",
        "vmovdqa ymm2, ymmword ptr [rcx + 64]",
        "vmovdqa ymm3, ymmword ptr [rcx + 96]",
        "vpsubw ymm0, ymm0, ymmword ptr [rax]",
        "vpsubw ymm1, ymm1, ymmword ptr [rax + 32]",
        "vpsubw ymm2, ymm2, ymmword ptr [rax + 64]",
        "vpsubw ymm3, ymm3, ymmword ptr [rax + 96]",
        "vmovdqa ymmword ptr [rcx], ymm0",
        "vmovdqa ymmword ptr [rcx + 32], ymm1",
        "vmovdqa ymmword ptr [rcx + 64], ymm2",
        "vmovdqa ymmword ptr [rcx + 96], ymm3",
        "add rax, 128",
        "add rcx, 128",
        "cmp rcx, rdx",
        "jne short .L003",
        "vzeroupper",
        "ret",
        nnue = sym NNUE
    )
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
