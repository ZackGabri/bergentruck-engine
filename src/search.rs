use crate::transposition_table;
use negamax::Negamax;
use repetition::RepetitionTable;

use shakmaty::{Chess, Color, Move, Position};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

pub mod correction;
pub mod eval;
pub mod genfens;
pub mod movepicker;
pub mod negamax;
pub mod pv;
pub mod repetition;
pub mod see;
pub mod threads;

#[cfg(test)]
mod tests;

pub static FAIL_LOWS: AtomicUsize = AtomicUsize::new(0);
pub static FAIL_HIGHS: AtomicUsize = AtomicUsize::new(0);
pub static ASP_ITERS: AtomicUsize = AtomicUsize::new(0);

#[cfg(debug_assertions)]
pub static STATIC_EVAL_CALLS: AtomicUsize = AtomicUsize::new(0);

pub const MATE_SCORE: i32 = 100_000;
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 1000;
pub const MAX_PLY: usize = 128;
pub const MAX_PSUEDO_MOVES: usize = 280;
pub const DEFAULT_ASPIRATION_WINDOW: i32 = 36;

const BEST_MOVE_SCALE: [f64; 5] = [2.3813, 1.3625, 1.0956, 0.8939, 0.7205];

// Helper function to print search info
fn print_info(depth: usize, best_score: i32, duration: Duration, negamax: &Negamax) {
    let Negamax {
        node_count,
        seldepth,
        pv_table,
        ..
    } = negamax;

    let hashfull = transposition_table::hashfull();
    let nps = (*node_count as f64 / duration.as_secs_f64()) as usize;
    let time_ms = duration.as_millis();

    let score_string = if best_score.abs() >= MATE_THRESHOLD {
        // safe mate detection range
        let mate_in = if best_score > 0 {
            (MATE_SCORE - best_score + 1) / 2
        } else {
            -(MATE_SCORE + best_score + 1) / 2
        };
        format!("mate {mate_in}")
    } else {
        format!("cp {best_score}")
    };

    println!(
        "info depth {depth} seldepth {seldepth} score {score_string} nodes {node_count} nps {nps} hashfull {hashfull} time {time_ms} pv {pv_table}"
    );
}

#[derive(Default)]
pub struct SearchOptions {
    pub max_depth: Option<usize>,
    pub max_hard_nodes: Option<u64>,
    pub max_soft_nodes: Option<u64>,
    pub hard_deadline: Option<minstant::Instant>,
    pub soft_deadline: Option<minstant::Instant>,
    pub bench: bool,
    pub aspiration_window: Option<i32>,
    pub infinite: bool,
    pub stop: Arc<AtomicBool>,
}

pub fn search(
    position: &Chess,
    repetition: Option<&mut RepetitionTable>,
    search_options: SearchOptions,
) -> (Option<Move>, u64, i32) {
    let SearchOptions {
        max_depth,
        max_hard_nodes,
        max_soft_nodes,
        hard_deadline,
        soft_deadline,
        bench,
        aspiration_window,
        infinite,
        stop,
    } = search_options;

    let mut negamax = Negamax::new();
    negamax.repetition = repetition.cloned().unwrap_or_default();
    negamax.max_hard_nodes = max_hard_nodes;
    negamax.hard_deadline = hard_deadline;
    negamax.stop = stop;

    transposition_table::inc_age();

    let max_depth = max_depth.unwrap_or_else(|| {
        if infinite || max_hard_nodes.is_some() || hard_deadline.is_some() {
            100
        } else {
            crate::engine_options().get_number("Default Depth")
        }
    });

    let start = minstant::Instant::now();
    let (search_limit, is_node_search) = if let Some(soft_nodes) = max_soft_nodes {
        // Node search
        (soft_nodes, true)
    } else {
        // Time search
        let limit_ms = soft_deadline.map_or(u64::MAX, |deadline| {
            deadline.duration_since(start).as_millis() as u64
        });
        (limit_ms, false)
    };

    // aspiration window variables
    let mut alpha = -MATE_SCORE;
    let mut beta = MATE_SCORE;
    let window_size = aspiration_window.unwrap_or(DEFAULT_ASPIRATION_WINDOW);
    let mut delta = window_size;

    let mut depth = 1;
    let mut completed_score = None;

    let mut best_move = None;
    let mut last_reported_move = None;
    let mut last_fail_high = None; // (depth, score)

    let mut best_move_stability = 0;
    let mut previous_best = None;
    let mut scaled_limit = search_limit;

    while depth <= max_depth {
        let mut search_progress = if is_node_search {
            negamax.node_count
        } else {
            start.elapsed().as_millis() as u64
        };

        // Check soft / hard limits
        if (search_progress >= scaled_limit || negamax.has_reached_limit()) && depth > 1 {
            break;
        }

        let score = negamax.negamax(position, depth, 0, alpha, beta, true, false);

        if negamax.has_reached_limit() {
            if depth == 1 {
                best_move = negamax.pv_table.best_move();
            }
            break;
        }

        // Aspiration windows
        if depth > 4 {
            ASP_ITERS.fetch_add(1, Ordering::Relaxed);
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = std::cmp::max(-MATE_SCORE, alpha - delta);
                delta += delta / 2;
                FAIL_LOWS.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if score >= beta {
                // fail high still has vaild best move
                best_move = negamax.pv_table.best_move().or(best_move);
                last_fail_high = Some((depth, score));

                beta = std::cmp::min(MATE_SCORE, beta + delta);
                delta += delta / 2;
                FAIL_HIGHS.fetch_add(1, Ordering::Relaxed);

                continue;
            }

            // Reset parameters if search passes
            delta = window_size;
            alpha = std::cmp::max(-MATE_SCORE, score - window_size);
            beta = std::cmp::min(score + window_size, MATE_SCORE);
        }

        completed_score = Some(score);
        best_move = negamax.pv_table.best_move().or(best_move);

        // best move stability scaling
        if best_move == previous_best {
            best_move_stability = (best_move_stability + 1).min(BEST_MOVE_SCALE.len() - 1);
        } else {
            previous_best = best_move;
            best_move_stability = 0;
        }

        if !is_node_search && depth > 7 {
            scaled_limit = (search_limit as f64 * BEST_MOVE_SCALE[best_move_stability]) as u64;
        }

        if !bench {
            print_info(depth, score, start.elapsed(), &negamax);
            last_reported_move = best_move;
        }

        search_progress = if is_node_search {
            negamax.node_count
        } else {
            start.elapsed().as_millis() as u64
        };

        // Check soft / hard limits
        if (search_progress >= scaled_limit || negamax.has_reached_limit()) && depth > 1 {
            break;
        }

        depth += 1;
    }

    // if negamax failed for whatever reason, then just play the first move in the position
    if best_move.is_none() {
        best_move = position.legal_moves().first().copied();
        println!("info depth 0 score cp 0 nodes 0 nps 0 hashfull -1 time -1 pv e2e2 e2e1 e1e2");
    }

    // fix best move mismatch that could happen from fail highs
    if !bench
        && best_move != last_reported_move
        && let Some((depth, score)) = last_fail_high
    {
        negamax.pv_table.set_move(0, best_move);
        print_info(depth, score, start.elapsed(), &negamax);
    }

    (
        best_move,
        negamax.node_count,
        completed_score.unwrap_or_default(),
    )
}

#[derive(Default, Debug)]
pub struct TimeControl {
    pub w_time: u64,
    pub b_time: u64,
    pub w_inc: u64,
    pub b_inc: u64,
}

impl TimeControl {
    pub fn soft_deadline(
        &self,
        start_time: minstant::Instant,
        position: &Chess,
    ) -> Option<minstant::Instant> {
        let turn = position.turn();
        let played_moves = position.fullmoves().get() as u64;

        let divisor = 30.max(60_u64.saturating_sub(played_moves));

        let duration = match turn {
            Color::Black if self.b_time > 0 => (self.b_time / divisor) + (self.b_inc / 2),
            Color::White if self.w_time > 0 => (self.w_time / divisor) + (self.w_inc / 2),
            _ => 0,
        };

        if duration > 0 {
            Some(start_time + Duration::from_millis(duration))
        } else {
            None
        }
    }

    pub fn hard_deadline(
        &self,
        start_time: minstant::Instant,
        position: &Chess,
    ) -> Option<minstant::Instant> {
        let turn = position.turn();
        let duration = match turn {
            Color::Black if self.b_time > 0 => (self.b_time / 10) + self.b_inc,
            Color::White if self.w_time > 0 => (self.w_time / 10) + self.w_inc,
            _ => 0,
        };

        if duration > 0 {
            Some(start_time + Duration::from_millis(duration))
        } else {
            None
        }
    }
}
