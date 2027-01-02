use std::sync::LazyLock;

use shakmaty::{Color, Move};

use crate::search::{correction::CorrectionHistory, negamax::MoveStack};

const MAX_HISTORY: i32 = 16_384;
const CONT_HISTORY_PLIES: [usize; 2] = [1, 2];
const CONT_HISTORY_SIZE: usize = CONT_HISTORY_PLIES.len();

type FromToTable<T> = [[T; 64]; 64];
type PieceToTable<T> = [[T; 64]; 6];

pub static mut CORRECTION_HISTORY: LazyLock<CorrectionHistory> =
    LazyLock::new(CorrectionHistory::default);

pub static mut CONTINUATION_HISTORY: LazyLock<ContinuationHistory> =
    LazyLock::new(ContinuationHistory::default);

pub static mut QUIET_HISTORY: LazyLock<QuietHistory> = LazyLock::new(QuietHistory::default);

pub fn clear_persistent() {
    unsafe {
        (*CORRECTION_HISTORY).clear();
        (*CONTINUATION_HISTORY).clear();
        (*QUIET_HISTORY).clear();
    }
}

pub fn decay_history() {
    unsafe {
        (*QUIET_HISTORY).decay();
    }
}

#[inline(always)]
pub fn quiet_history_score(stack: &MoveStack, turn: usize, ply: usize, mov: &Move) -> i32 {
    let from = mov.from().unwrap() as usize;
    let to = mov.to() as usize;
    let cur_piece = mov.role() as usize - 1;

    let mut score = unsafe { QUIET_HISTORY.0[turn][from][to] };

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
            score += CONTINUATION_HISTORY.0[i][turn][prev_piece][prev_to][cur_piece][to];
        }
    }

    score
}

// Debug
fn print_stats(name: &str, values: impl Iterator<Item = i32>) {
    let mut values: Vec<i32> = values.collect();

    if values.is_empty() {
        return;
    }

    values.sort_unstable();
    let n = values.len();

    let percentile = |p: f64| -> f64 {
        let index = p * (n - 1) as f64;
        let lower = index.floor() as usize;
        let upper = index.ceil() as usize;
        let fraction = index.fract();

        values[lower] as f64 * (1.0 - fraction) + values[upper] as f64 * fraction
    };

    let mean = values.iter().map(|&v| v as f64).sum::<f64>() / n as f64;

    let variance = values
        .iter()
        .map(|&v| (v as f64 - mean).powi(2))
        .sum::<f64>()
        / n as f64;

    println!(
        "{name} (n={n})\n\
            Min:    {:>10}\n\
            Q1:     {:>10.2}\n\
            Median: {:>10.2}\n\
            Q3:     {:>10.2}\n\
            Max:    {:>10}\n\
            Mean:   {:>10.2}\n\
            SD:     {:>10.2}\n",
        values[0],
        percentile(0.25),
        percentile(0.50),
        percentile(0.75),
        values[n - 1],
        mean,
        variance.sqrt(),
    );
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

    fn decay(&mut self) {
        for history_score in self.0.as_flattened_mut().as_flattened_mut() {
            // Decay history scores by 25%
            *history_score = (*history_score * 3) / 4
        }
    }

    // Debug
    #[allow(unused)]
    pub fn print_stats(&self) {
        let values = self.0.iter().flatten().flatten().copied();

        // print_stats("Quiet History (all)", values.clone());
        print_stats("Quiet History (nonzero)", values.filter(|&v| v != 0));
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

#[inline(always)]
pub fn gravity(entry: &mut i32, bonus: i32) {
    let clamped_bonus = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);

    *entry += clamped_bonus - *entry * clamped_bonus.abs() / MAX_HISTORY;
}
