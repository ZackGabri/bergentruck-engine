use std::sync::LazyLock;

use shakmaty::{Chess, Color, Move};

use crate::search::{correction::CorrectionHistory, negamax::MoveStack};

const MAX_HISTORY: i32 = 16_384;
const CONT_HISTORY_PLIES: [usize; 2] = [1, 2];
const CONT_HISTORY_SIZE: usize = CONT_HISTORY_PLIES.len();

type FromToTable<T> = [[T; 64]; 64];
type PieceToTable<T> = [[T; 64]; 6];

pub static mut PERSISTENT_CORRECTION_HISTORY: LazyLock<CorrectionHistory> =
    LazyLock::new(CorrectionHistory::default);

pub static mut PERSISTENT_CONTINUATION_HISTORY: LazyLock<ContinuationHistory> =
    LazyLock::new(ContinuationHistory::default);

pub static mut PERSISTENT_QUIET_HISTORY: LazyLock<QuietHistory> =
    LazyLock::new(QuietHistory::default);

pub static mut PERSISTENT_CAPTURE_HISTORY: LazyLock<CaptureHistory> =
    LazyLock::new(CaptureHistory::default);

pub fn clear_persistent() {
    unsafe {
        (*PERSISTENT_CORRECTION_HISTORY).clear();
        (*PERSISTENT_CONTINUATION_HISTORY).clear();
        (*PERSISTENT_QUIET_HISTORY).clear();
        (*PERSISTENT_CAPTURE_HISTORY).clear();
    }
}

#[derive(Default)]
pub struct HistoryHeuristics {}

impl HistoryHeuristics {
    pub fn correction(&mut self, position: &Chess) -> i32 {
        unsafe { (*PERSISTENT_CORRECTION_HISTORY).correction(position) }
    }

    pub fn update_correction(
        &mut self,
        position: &Chess,
        depth: usize,
        static_eval: i32,
        best_score: i32,
    ) {
        unsafe { (*PERSISTENT_CORRECTION_HISTORY).update(position, depth, static_eval, best_score) }
    }

    #[inline(always)]
    pub fn quiet_history_score(
        &self,
        stack: &MoveStack,
        turn: usize,
        ply: usize,
        mov: &Move,
    ) -> i32 {
        let from = mov.from().unwrap() as usize;
        let to = mov.to() as usize;
        let cur_piece = mov.role() as usize - 1;

        let mut score = unsafe { PERSISTENT_QUIET_HISTORY.0[turn][from][to] };

        for (i, &offset) in CONT_HISTORY_PLIES.iter().enumerate() {
            if ply < offset {
                continue;
            }

            let Some(prev) = stack[ply - offset].mov else {
                continue;
            };

            let prev_piece = prev.role() as usize - 1;
            let prev_to = prev.to() as usize;

            unsafe {
                score +=
                    PERSISTENT_CONTINUATION_HISTORY.0[i][turn][prev_piece][prev_to][cur_piece][to];
            }
        }

        score
    }
}

/// Usage: `[color][from][to]`
pub struct QuietHistory([FromToTable<i32>; 2]);
impl QuietHistory {
    #[inline]
    pub fn update(&mut self, color: Color, mov: &Move, bonus: i32) {
        let from = mov.from().unwrap() as usize;
        let to = mov.to() as usize;

        let entry = &mut self.0[color as usize][from][to];
        gravity(entry, bonus);
    }

    fn clear(&mut self) {
        self.0 = [[[0; 64]; 64]; 2];
    }
}

impl Default for QuietHistory {
    fn default() -> Self {
        Self([[[0; 64]; 64]; 2])
    }
}

/// Usage: `cont_history[ply][color][previous_piece][previous_to][current_piece][current_to]`
pub struct ContinuationHistory(Box<[[PieceToTable<PieceToTable<i32>>; 2]; CONT_HISTORY_SIZE]>);
impl ContinuationHistory {
    #[inline]
    pub fn update(&mut self, stack: &MoveStack, color: Color, ply: usize, mov: &Move, bonus: i32) {
        let cur_piece = mov.role() as usize - 1;
        let cur_to = mov.to() as usize;
        let color = color as usize;

        for (i, &offset) in CONT_HISTORY_PLIES.iter().enumerate() {
            if ply < offset {
                continue;
            }

            let Some(prev) = stack[ply - offset].mov else {
                continue;
            };

            let prev_piece = prev.role() as usize - 1;
            let prev_to = prev.to() as usize;

            let entry = &mut self.0[i][color][prev_piece][prev_to][cur_piece][cur_to];
            gravity(entry, bonus);
        }
    }

    fn clear(&mut self) {
        self.0 = unsafe { Box::new_zeroed().assume_init() }
    }
}

impl Default for ContinuationHistory {
    fn default() -> Self {
        unsafe { Self(Box::new_zeroed().assume_init()) }
    }
}

/// Usage: `capture_history[moved_piece][to_square][captured_piece]`
pub struct CaptureHistory(PieceToTable<[i32; 6]>);
impl CaptureHistory {
    #[inline(always)]
    pub fn update(&mut self, mov: &Move, bonus: i32) {
        let Some(captured_piece) = mov.capture() else {
            return;
        };

        let moved_piece = mov.role() as usize - 1;
        let to_square = mov.to() as usize;

        let entry = &mut self.0[moved_piece][to_square][captured_piece as usize - 1];
        gravity(entry, bonus);
    }

    #[inline(always)]
    pub fn score(&self, mov: &Move) -> i32 {
        let Some(captured_piece) = mov.capture() else {
            return 0;
        };

        let moved_piece = mov.role() as usize - 1;
        let to_square = mov.to() as usize;

        self.0[moved_piece][to_square][captured_piece as usize - 1]
    }

    fn clear(&mut self) {
        self.0 = [[[0; 6]; 64]; 6];
    }
}

impl Default for CaptureHistory {
    fn default() -> Self {
        Self([[[0; 6]; 64]; 6])
    }
}

#[inline(always)]
pub fn gravity(entry: &mut i32, bonus: i32) {
    let clamped_bonus = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);

    *entry += clamped_bonus - *entry * clamped_bonus.abs() / MAX_HISTORY;
}
