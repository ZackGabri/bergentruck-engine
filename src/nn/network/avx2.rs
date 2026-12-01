//! AVX2 backend: intrinsics for the output dot product, hand-written asm for
//! the accumulator updates. Only compiled on x86_64 with AVX2 enabled
//! (e.g. `RUSTFLAGS="-C target-cpu=native"` or `-C target-feature=+avx2`).
//! Otherwise `scalar` is used.

use super::{Accumulator, HIDDEN_SIZE, Network, QA};
use shakmaty::{Color, Role, Square};
use std::arch::x86_64::*;

/// Horizontal sum of the eight i32 lanes.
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

/// Dot product of SCReLU(acc) with the output weights, for both perspectives.
/// Returns the raw sum, quantised at QA * QA * QB, before the final rescaling.
#[inline]
pub(super) fn dot(net: &Network, us: &Accumulator, them: &Accumulator) -> i32 {
    const CHUNKS: usize = HIDDEN_SIZE / 16; // 16 x i16 per 256-bit register

    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut sum = zero;

        for (acc, w) in [
            (us, &net.output_weights[..HIDDEN_SIZE]),
            (them, &net.output_weights[HIDDEN_SIZE..]),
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

#[allow(improper_ctypes_definitions)]
#[unsafe(naked)]
pub(super) extern "win64" fn add_piece(
    acc: &mut [Accumulator; 2],
    color: Color,
    role: Role,
    sq: Square,
) {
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
        nnue = sym super::NNUE,
    )
}

#[allow(improper_ctypes_definitions)]
#[unsafe(naked)]
pub(super) extern "win64" fn remove_piece(
    acc: &mut [Accumulator; 2],
    color: Color,
    role: Role,
    sq: Square,
) {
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
        nnue = sym super::NNUE,
    )
}
