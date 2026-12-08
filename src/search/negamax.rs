use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use arrayvec::ArrayVec;
use shakmaty::{Chess, Move, MoveList, Position};

use crate::nn::network;
use crate::search::correction::CorrectionHistory;
use crate::search::repetition::RepetitionTable;
use crate::search::{MATE_SCORE, MATE_THRESHOLD, MAX_PLY};
use crate::transposition_table::{self, TTBound, TTEntry, TTHash};

const MAX_HISTORY: i32 = 16_384;
const CONT_HISTORY_PLIES: [usize; 2] = [1, 2];
const CONT_HISTORY_SIZE: usize = CONT_HISTORY_PLIES.len();

pub struct PVariation {
    pub length: usize,
    pub line: [Option<Move>; MAX_PLY],
}

impl Default for PVariation {
    fn default() -> Self {
        Self {
            length: 0,
            line: [None; MAX_PLY],
        }
    }
}

impl std::fmt::Display for PVariation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut output = String::new();
        let mode = if crate::engine_options().get_bool("UCI_Chess960") {
            shakmaty::CastlingMode::Chess960
        } else {
            shakmaty::CastlingMode::Standard
        };

        for i in 0..self.length {
            if let Some(m) = self.line[i] {
                output += &m.to_uci(mode).to_string();

                // add spaces between unless it's last move
                if i != self.length - 1 {
                    output += " ";
                }
            }
        }

        write!(f, "{output}")
    }
}

#[derive(Default, Clone, Copy)]
struct KillerMoves {
    moves: [Option<Move>; 2],
}

impl KillerMoves {
    #[inline(always)]
    fn insert_move(&mut self, m: Move) {
        if self.moves[0] == Some(m) {
            return;
        }
        self.moves[1] = self.moves[0];
        self.moves[0] = Some(m);
    }

    #[inline(always)]
    fn contains_move(&self, m: Move) -> bool {
        self.moves[0] == Some(m) || self.moves[1] == Some(m)
    }
}

pub const MAX_PSUEDO_MOVES: usize = 280;

// Late Move Reductions table
// 3D LMR table: [is_quiet][depth][move_num]
static LMR_TABLE: OnceLock<[[[f32; MAX_PSUEDO_MOVES]; MAX_PLY]; 2]> = OnceLock::new();
fn get_lmr_table() -> &'static [[[f32; MAX_PSUEDO_MOVES]; MAX_PLY]; 2] {
    LMR_TABLE.get_or_init(|| {
        let mut table = [[[0.0f32; MAX_PSUEDO_MOVES]; MAX_PLY]; 2];

        let mut depth = 1;
        while depth < MAX_PLY {
            let mut move_num = 1;
            while move_num < MAX_PSUEDO_MOVES {
                let base = 0.50 + (depth as f32).ln() * (move_num as f32).ln() / 3.00;
                table[0][depth][move_num] = base; // captures
                table[1][depth][move_num] = base; // quiets

                move_num += 1;
            }
            depth += 1;
        }

        table
    })
}

#[inline(always)]
fn update_hash(parent: &Chess, child: &Chess, hash: TTHash, m: Move) -> TTHash {
    let new_hash = parent
        .update_zobrist_hash(hash, m, shakmaty::EnPassantMode::Legal)
        .unwrap_or_else(|| child.zobrist_hash(shakmaty::EnPassantMode::Legal));

    debug_assert_eq!(new_hash, child.zobrist_hash(shakmaty::EnPassantMode::Legal));

    new_hash
}

#[derive(Clone, Copy, Default)]
pub struct MoveStackEntry {
    pub mov: Option<Move>,
    pub static_eval: Option<i32>,
    pub improving: bool,
    pub excluded: Option<Move>,
    pub hash: TTHash,
}

// struct for shared data between every negamax call
pub struct Negamax {
    pub node_count: u64,
    pub repetition: RepetitionTable,

    /// Usage: `quiet_history[color][from][to]`
    quiet_history: [[[i32; 64]; 64]; 2],
    /// Usage: `cont_history[ply][color][previous_piece][previous_to][current_piece][current_to]`
    cont_history: Box<[[[[[[i32; 64]; 6]; 64]; 6]; 2]; CONT_HISTORY_SIZE]>,
    /// Usage: `capture_history[moved_piece][to_square][captured_piece]`
    capture_history: Box<[[[i32; 6]; 64]; 6]>,
    correction_history: CorrectionHistory,

    stack: [MoveStackEntry; MAX_PLY],
    killer_move_table: [KillerMoves; MAX_PLY],
    accumulators: Box<[[network::Accumulator; 2]; MAX_PLY]>,

    pub max_hard_nodes: Option<u64>, // maximum number of nodes to search
    pub hard_deadline: Option<minstant::Instant>, // deadline for the search to stop at
    pub stop: Arc<AtomicBool>,
    pub seldepth: usize,
}

impl Negamax {
    pub fn new() -> Self {
        Self {
            node_count: 0,
            repetition: RepetitionTable::new(),

            quiet_history: [[[0; 64]; 64]; 2],
            cont_history: unsafe { Box::new_zeroed().assume_init() },
            capture_history: unsafe { Box::new_zeroed().assume_init() },
            correction_history: CorrectionHistory::new(),
            stack: [MoveStackEntry::default(); MAX_PLY],
            killer_move_table: [KillerMoves::default(); MAX_PLY],
            accumulators: Box::new([[network::Accumulator::default(); 2]; MAX_PLY]),

            max_hard_nodes: None,
            hard_deadline: None,
            stop: Arc::default(),
            seldepth: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn negamax(
        &mut self,
        position: &Chess,
        mut depth: usize,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        pv: &mut PVariation,
        pv_node: bool,
        cut_node: bool,
    ) -> i32 {
        if ply == 0 {
            self.accumulators[0] = network::refresh(position);
            self.stack[0].hash = position.zobrist_hash(shakmaty::EnPassantMode::Legal);
        }

        let in_check = position.is_check();
        let is_root = ply == 0;
        let excluded = self.stack[ply].excluded;

        if depth == 0 {
            return self.quiescence(position, &mut alpha, beta, ply, pv_node);
        }

        if depth > 1 && self.has_reached_limit() {
            return -alpha;
        }

        if ply >= MAX_PLY - 1 {
            return self.static_eval(position, ply);
        }

        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let original_alpha = alpha;
        let hash = self.stack[ply].hash;
        let halfmoves = position.halfmoves();

        if (self.repetition.is_repetition(ply, &hash, halfmoves) && ply > 0)
            || position.is_insufficient_material()
            || halfmoves >= 100
        {
            return 0;
        }

        // push current position hash before exploring children
        self.repetition.set_ply(ply, hash);

        let tt_entry = transposition_table::get(hash);
        let tt_hit = if excluded.is_none() {
            tt_entry.hash == hash
        } else {
            false
        };

        pv.length = 0; // ensure fresh pv
        // tt probing and cutoffs
        if tt_entry.depth >= depth && tt_hit {
            match tt_entry.bound {
                TTBound::Exact => {
                    pv.line[pv.length] = tt_entry.best_move;
                    pv.length += 1;
                    return tt_entry.score;
                }
                TTBound::Lower => {
                    if tt_entry.score >= beta {
                        pv.line[pv.length] = tt_entry.best_move;
                        pv.length += 1;
                        return tt_entry.score;
                    }
                }
                TTBound::Upper => {
                    if tt_entry.score < alpha {
                        pv.line[pv.length] = tt_entry.best_move;
                        pv.length += 1;
                        return tt_entry.score;
                    }
                }
            }
        }

        let (static_eval, raw_eval) = if in_check {
            self.stack[ply].improving = false;
            self.stack[ply].static_eval = None;
            (None, None)
        } else {
            // TT stores the raw  eval
            let raw = if tt_entry.hash == hash && tt_entry.static_eval != -MATE_SCORE {
                tt_entry.static_eval
            } else {
                self.static_eval(position, ply)
            };
            let correction = self.correction_history.correction(position);
            let eval = raw + correction;

            self.stack[ply].static_eval = Some(eval);

            let past_eval = if ply >= 2 && self.stack[ply - 2].static_eval.is_some() {
                self.stack[ply - 2].static_eval
            } else if ply >= 4 {
                self.stack[ply - 4].static_eval
            } else {
                None
            };

            let improving = match past_eval {
                Some(past) => eval > past,
                None => false,
            };

            self.stack[ply].improving = improving;
            (Some(eval), Some(raw))
        };
        let improving = self.stack[ply].improving;
        let turn = position.turn();

        // whole node pruning
        if !in_check && !is_root && excluded.is_none() {
            // it's fine to unwrap directly because static eval is always set for non-check nodes
            let static_eval = unsafe { static_eval.unwrap_unchecked() };

            // razoring
            if depth <= 7 && !pv_node {
                let margin = 322 * (depth as i32);
                if static_eval + margin < alpha {
                    let razor_score = self.quiescence(position, &mut alpha, beta, ply, false);
                    if razor_score <= alpha {
                        return razor_score;
                    }
                }
            }

            // reverse futility pruning
            if depth <= 4 {
                let margin = if improving { 50 * depth } else { 80 * depth };
                if static_eval >= beta + margin as i32 {
                    return static_eval;
                }
            }

            // null move pruning
            if depth >= 3 {
                // Make sure it's not king and pawn endgame
                let board = position.board();
                let non_pawns = (board.by_color(turn) & (!board.pawns())) & (!board.kings());

                if non_pawns.any() && static_eval >= beta {
                    self.stack[ply].mov = None;

                    let null_position = position.clone().swap_turn().unwrap();
                    self.stack[ply + 1].hash =
                        null_position.zobrist_hash(shakmaty::EnPassantMode::Legal);
                    self.accumulators[ply + 1] = self.accumulators[ply];
                    // Ethereal tech to scale NMP reduction based on eval - beta.
                    let eval_reduction = ((static_eval - beta) / 191).min(3) as usize; // capped at 3 extra ply
                    let reduction = 3 + depth / 3 + eval_reduction;
                    let null_score = -self.negamax(
                        // search with zero window
                        &null_position,
                        depth.saturating_sub(reduction),
                        ply + 1,
                        -beta,
                        -beta + 1,
                        pv,
                        false,
                        false,
                    );

                    // Make sure it's not a mate score
                    if null_score >= beta && null_score.abs() < MATE_THRESHOLD {
                        return null_score;
                    }
                }
            }
        }

        // Internal iterative reductions (IIR)
        // If the position has not been searched yet (i.e. no hash move), we try searching with reduced
        // depth to record a move that we can later re-use.
        if (pv_node || cut_node)
            && depth >= 6
            && !in_check
            && (!tt_hit || tt_entry.depth <= depth - 5)
        {
            depth -= 1;
        }

        // Probcut pruning
        // If we have a good capture that causes a cutoff with an adjusted beta value at a
        // reduced search depth, we expect that it will cause a similar cutoff at this search depth,
        // with a normal beta value
        // (Explanation taken from Ethereal)
        let probcut_depth = 5;
        let probcut_margin = (beta + 176 - i32::from(improving) * 78).min(MATE_THRESHOLD - 1);
        if !pv_node
            && depth >= probcut_depth
            && !in_check
            && excluded.is_none()
            && beta.abs() < MATE_THRESHOLD
            && (!tt_hit || tt_entry.score > probcut_margin || tt_entry.depth < depth - 3)
        {
            let mut captures = position.capture_moves();
            self.sort_captures(&mut captures);
            let static_eval = unsafe { static_eval.unwrap_unchecked() };
            let mut score = static_eval;

            for capture in captures {
                // Skip moves that don't maintain margin
                if !super::see::see(position, &capture, probcut_margin - static_eval) {
                    continue;
                }

                let mut child_position = position.clone();
                let (src, dst) = self.accumulators.split_at_mut(ply + 1);
                network::apply_move(&src[ply], &mut dst[0], &capture, child_position.turn());
                child_position.play_unchecked(capture);
                let child_hash = update_hash(position, &child_position, hash, capture);
                self.stack[ply + 1].hash = child_hash;
                transposition_table::prefetch(child_hash);

                // For high depths, verify the move first with qsearch
                if depth >= 2 * probcut_depth {
                    score = -self.quiescence(
                        &child_position,
                        &mut -probcut_margin,
                        -probcut_margin + 1,
                        ply + 1,
                        false,
                    );
                }

                // For low depths, or after the above, verify with a reduced search
                if depth < 2 * probcut_depth || score > probcut_margin {
                    score = -self.negamax(
                        &child_position,
                        depth - 4,
                        ply + 1,
                        -probcut_margin,
                        -probcut_margin + 1,
                        pv,
                        false,
                        !cut_node,
                    );
                }

                // Store an entry if we don't have a better one already
                if score >= probcut_margin && (!tt_hit || tt_entry.depth < depth - 3) {
                    transposition_table::put(
                        hash,
                        TTEntry {
                            hash,
                            depth,
                            bound: TTBound::Lower,
                            best_move: Some(capture),
                            static_eval: raw_eval.unwrap(), // raw, not corrected
                            score,
                            generation: transposition_table::get_age(),
                        },
                    );
                }

                // Probcut failed high verifying the cut-off
                if score >= probcut_margin {
                    return score;
                }
            }
        }

        let mut max = -MATE_SCORE;

        let moves = self.get_sorted_moves(position, ply, &tt_entry.best_move);
        if moves.is_empty() {
            if in_check {
                // checkmate
                return -MATE_SCORE + ply as i32;
            } else {
                // stalemate
                return 0;
            }
        }

        let mut best_move = None;
        let mut child_pv = PVariation::default();
        let mut quiets_tried: ArrayVec<Move, MAX_PSUEDO_MOVES> = ArrayVec::new();
        let mut captures_tried: ArrayVec<Move, MAX_PSUEDO_MOVES> = ArrayVec::new();

        for (move_index, (move_score, mov, passed_0see)) in moves.into_iter().enumerate() {
            if excluded.is_some_and(|m| m == mov) {
                continue;
            }

            if depth > 1 && self.has_reached_limit() {
                return alpha;
            }

            let is_mate = max.abs() >= crate::search::MATE_THRESHOLD;
            let is_quiet = !mov.is_capture() && !mov.is_promotion();
            let is_killer = self.killer_move_table[ply].contains_move(mov);
            let is_capture = mov.is_capture();

            // Move loop pruning
            if !is_root && !pv_node && !in_check && !is_mate {
                // Futility pruning
                if depth <= 6 && move_index >= 4 {
                    let static_eval = unsafe { static_eval.unwrap_unchecked() };

                    // Discard moves with no potential to raise alpha
                    if static_eval + (86 + 70 * depth) as i32 <= alpha {
                        continue;
                    }
                }

                // Late move pruning (LMP)
                if is_quiet && !is_killer {
                    let mut lmp_threshold = 5 + 4 * depth * depth;

                    if !improving {
                        lmp_threshold -= 2 * depth;
                    } else {
                        lmp_threshold += 2 * depth;
                    }

                    if move_index >= lmp_threshold {
                        continue;
                    }
                }

                // SEE Pruning
                if move_index > 0 && depth <= 6 {
                    let depth = depth as i32;

                    let see_threshold = if is_quiet {
                        (-16 * depth * depth + 53 * depth + 27).min(0)
                    } else {
                        (-8 * depth * depth - 37 * depth + 10).min(0)
                    };

                    // minimum threshold is 0 anyway, if it already failed to pass it then no point continuing
                    if let Some(passed) = passed_0see
                        && !passed
                        && see_threshold == 0
                    {
                        continue;
                    }

                    if !super::see::see(position, &mov, see_threshold) {
                        continue;
                    }
                }

                // History pruning
                if is_quiet {
                    // 2_000_000_000 == hash value
                    let history = if is_killer || move_score == 2_000_000_000 {
                        self.history_score(turn as usize, ply, &mov)
                    } else {
                        // this should already be the history_score
                        move_score
                    };
                    let threshold = -4346 * 32 * (depth as i32) / 1024;
                    if history < threshold {
                        continue;
                    }
                }
            }

            // Check extension
            let mut extension = in_check as i32;

            // Singular extensions
            if tt_hit
                && let Some(tt_move) = tt_entry.best_move
                && !is_root
                && depth >= 8
                && mov == tt_move
                && tt_entry.depth >= depth - 3
                && tt_entry.bound == TTBound::Lower
            {
                extension = 0;

                let mut singular_pv = PVariation::default();
                let sbeta = (tt_entry.score - depth as i32).max(-MATE_SCORE);

                self.stack[ply].excluded = Some(tt_move);
                let score = self.negamax(
                    position,
                    (depth - 1) / 2,
                    ply,
                    sbeta - 1,
                    sbeta,
                    &mut singular_pv,
                    false,
                    cut_node,
                );
                self.stack[ply].excluded = None;

                if score < sbeta {
                    // Singular due to no cut-offs produced
                    extension = 1;
                } else if !pv_node && score >= beta {
                    // Multicut, i think.
                    return score;
                }
            }

            let mut child_position = position.clone();
            child_position.play_unchecked(mov);
            self.stack[ply].mov = Some(mov);
            let child_hash = update_hash(position, &child_position, hash, mov);
            self.stack[ply + 1].hash = child_hash;
            transposition_table::prefetch(child_hash);

            self.node_count += 1;

            // Apply extension
            let new_depth = if move_index == 0 {
                ((depth as i32) + extension).max(0) as usize
            } else {
                depth
            };

            let (src, dst) = self.accumulators.split_at_mut(ply + 1);
            network::apply_move(&src[ply], &mut dst[0], &mov, turn);

            let mut score;
            child_pv.length = 0;

            /*
               Principal variation search (PVS)
            */

            // First move
            if move_index == 0 {
                score = -self.negamax(
                    &child_position,
                    new_depth - 1,
                    ply + 1,
                    -beta,
                    -alpha,
                    &mut child_pv,
                    pv_node,
                    !pv_node && !cut_node,
                );
            }
            // If we are in a non-PV node, OR we are in a PV-node examining moves after the 1st legal move
            else {
                // Late move reductions (LMR)
                let lmr_conditions =
                    !in_check && depth >= 3 && move_index >= 3 && is_quiet && !is_killer;

                let mut lmr_reduction = 0;
                if lmr_conditions {
                    let mut r = get_lmr_table()[1][depth][move_index];
                    if improving {
                        r -= 0.5;
                    } else {
                        r += 0.5;
                    }
                    r += f32::from(cut_node); // reduce more on cut-nodes

                    lmr_reduction = r.round() as usize;
                }

                // Perform zero-window search (ZWS) on non-PV nodes
                score = -self.negamax(
                    &child_position,
                    new_depth.saturating_sub(lmr_reduction + 1),
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    &mut child_pv,
                    false,
                    true,
                );

                // if LMR fails high then do a full search instead
                if lmr_reduction > 0 && score > alpha {
                    score = -self.negamax(
                        &child_position,
                        new_depth - 1,
                        ply + 1,
                        -alpha - 1,
                        -alpha,
                        &mut child_pv,
                        false,
                        !cut_node,
                    );
                }

                // If we failed completely (new best move / PV), then do full-window search
                if score > alpha && score < beta {
                    score = -self.negamax(
                        &child_position,
                        new_depth - 1,
                        ply + 1,
                        -beta,
                        -alpha,
                        &mut child_pv,
                        pv_node,
                        false,
                    );
                }
            }

            if score > max {
                max = score;
                best_move = Some(mov);

                if score > alpha {
                    pv.length = 1 + child_pv.length;
                    pv.line[0] = Some(mov);
                    pv.line[1..pv.length + 1].copy_from_slice(&child_pv.line[0..pv.length]);

                    alpha = score;
                }
            }

            if score >= beta {
                // history updates (quiet history, capture history, continuation history)
                if is_quiet {
                    let quiet_bonus = (depth * depth) as i32;
                    let cont_bonus = (150 * depth - 125) as i32;

                    self.update_history(turn, &mov, quiet_bonus);
                    self.update_cont_history(turn, ply, &mov, cont_bonus);
                    self.store_killer_move(ply, mov);

                    // history maluses
                    for q in &quiets_tried {
                        self.update_history(turn, q, -quiet_bonus);
                        self.update_cont_history(turn, ply, q, -cont_bonus);
                    }
                } else if is_capture {
                    let capt_bonus = (232 * depth - 48) as i32;
                    let tt_bonus = if tt_hit && tt_entry.best_move == Some(mov) {
                        66
                    } else {
                        0
                    };
                    self.update_capture_history(&mov, capt_bonus + tt_bonus);
                }

                // all captures are penalized regardless of the move that caused the cut off
                for c in &captures_tried {
                    let capt_maluse = (166 * depth - 74) as i32;
                    let tt_maluse = if tt_hit && tt_entry.best_move == Some(*c) {
                        66
                    } else {
                        51
                    };
                    self.update_capture_history(c, -(capt_maluse + tt_maluse));
                }

                break;
            }

            if is_quiet {
                quiets_tried.push(mov);
            } else if is_capture {
                captures_tried.push(mov);
            }
        }

        if excluded.is_none() {
            let bound = if max <= original_alpha {
                TTBound::Upper
            } else if max >= beta {
                TTBound::Lower
            } else {
                TTBound::Exact
            };

            if let (Some(raw), Some(eval)) = (raw_eval, static_eval)
                && best_move.is_none_or(|m| !m.is_capture() && !m.is_promotion())
                && !(bound == TTBound::Lower && max <= eval)
                && !(bound == TTBound::Upper && max >= eval)
                && max.abs() < MATE_THRESHOLD
            {
                self.correction_history.update(position, depth, raw, max);
            }

            transposition_table::put(
                hash,
                TTEntry {
                    hash,
                    depth,
                    bound,
                    best_move,
                    static_eval: raw_eval.unwrap_or(-MATE_SCORE), // raw
                    score: max,
                    generation: transposition_table::get_age(),
                },
            );
        }

        max
    }

    #[inline(always)]
    pub fn gravity(entry: &mut i32, bonus: i32) {
        let clamped_bonus = bonus.clamp(-MAX_HISTORY, MAX_HISTORY);

        *entry += clamped_bonus - *entry * clamped_bonus.abs() / MAX_HISTORY;
    }

    #[inline(always)]
    fn update_history(&mut self, color: shakmaty::Color, mov: &Move, bonus: i32) {
        let from = mov.from().unwrap() as usize;
        let to = mov.to() as usize;

        let entry = &mut self.quiet_history[color as usize][from][to];
        Self::gravity(entry, bonus);
    }

    #[inline(always)]
    fn update_cont_history(&mut self, color: shakmaty::Color, ply: usize, mov: &Move, bonus: i32) {
        let cur_piece = mov.role() as usize - 1;
        let cur_to = mov.to() as usize;
        let color = color as usize;

        for (i, &offset) in CONT_HISTORY_PLIES.iter().enumerate() {
            if ply < offset {
                continue;
            }

            let Some(prev) = self.stack[ply - offset].mov else {
                continue;
            };

            let prev_piece = prev.role() as usize - 1;
            let prev_to = prev.to() as usize;

            let entry = &mut self.cont_history[i][color][prev_piece][prev_to][cur_piece][cur_to];
            Self::gravity(entry, bonus);
        }
    }

    #[inline(always)]
    fn history_score(&self, turn: usize, ply: usize, mov: &Move) -> i32 {
        let from = mov.from().unwrap() as usize;
        let to = mov.to() as usize;
        let cur_piece = mov.role() as usize - 1;

        let mut score = self.quiet_history[turn][from][to];

        for (i, &offset) in CONT_HISTORY_PLIES.iter().enumerate() {
            if ply < offset {
                continue;
            }

            let Some(prev) = self.stack[ply - offset].mov else {
                continue;
            };

            let prev_piece = prev.role() as usize - 1;
            let prev_to = prev.to() as usize;

            score += self.cont_history[i][turn][prev_piece][prev_to][cur_piece][to];
        }

        score
    }

    #[inline(always)]
    fn update_capture_history(&mut self, mov: &Move, bonus: i32) {
        let Some(captured_piece) = mov.capture() else {
            return;
        };

        let moved_piece = mov.role() as usize - 1;
        let to_square = mov.to() as usize;

        let entry = &mut self.capture_history[moved_piece][to_square][captured_piece as usize - 1];
        Self::gravity(entry, bonus);
    }

    #[inline(always)]
    fn capture_history_score(&self, mov: &Move) -> i32 {
        let Some(captured_piece) = mov.capture() else {
            return 0;
        };

        let moved_piece = mov.role() as usize - 1;
        let to_square = mov.to() as usize;

        self.capture_history[moved_piece][to_square][captured_piece as usize - 1]
    }

    #[inline(always)]
    fn static_eval(&mut self, position: &Chess, ply: usize) -> i32 {
        #[cfg(debug_assertions)]
        crate::search::STATIC_EVAL_CALLS.fetch_add(1, Ordering::Relaxed);

        // super::eval::evaluate(position)
        network::evaluate(&self.accumulators[ply], position.turn())
    }

    pub fn has_reached_limit(&self) -> bool {
        if self.stop.load(Ordering::Relaxed) {
            return true;
        }

        // Check node limit
        if let Some(hard_nodes) = self.max_hard_nodes
            && self.node_count >= hard_nodes
        {
            return true;
        }

        // Check deadline
        if let Some(hard_deadline) = self.hard_deadline
            && minstant::Instant::now() >= hard_deadline
        {
            return true;
        }

        false
    }

    fn quiescence(
        &mut self,
        position: &Chess,
        alpha: &mut i32,
        beta: i32,
        ply: usize,
        pv_node: bool,
    ) -> i32 {
        if self.has_reached_limit() {
            return self.static_eval(position, ply);
        }

        if ply >= MAX_PLY - 1 {
            return self.static_eval(position, ply);
        }

        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let original_alpha = *alpha;

        // TT probe
        let hash = self.stack[ply].hash;
        let tt_entry = transposition_table::get(hash);
        let tt_hit = tt_entry.hash == hash;

        if tt_hit && !pv_node && tt_entry.score.abs() < MATE_THRESHOLD {
            match tt_entry.bound {
                TTBound::Exact => return tt_entry.score,
                TTBound::Lower if tt_entry.score >= beta => return tt_entry.score,
                TTBound::Upper if tt_entry.score <= *alpha => return tt_entry.score,
                _ => {}
            }
        }

        let static_eval = if tt_hit && tt_entry.static_eval != -MATE_SCORE {
            tt_entry.static_eval
        } else {
            self.static_eval(position, ply)
        };

        let mut best_value = static_eval;
        if best_value >= beta {
            return best_value;
        }
        if best_value > *alpha {
            *alpha = best_value;
        }

        let mut captures = position.capture_moves();
        self.sort_captures(&mut captures);

        let mut best_move = None;

        for capture in captures {
            // SEE Pruning
            if !super::see::see(position, &capture, 0) {
                continue;
            }

            let mut child_position = position.clone();

            let (src, dst) = self.accumulators.split_at_mut(ply + 1);
            network::apply_move(&src[ply], &mut dst[0], &capture, child_position.turn());

            child_position.play_unchecked(capture);
            let child_hash = update_hash(position, &child_position, hash, capture);
            self.stack[ply + 1].hash = child_hash;
            transposition_table::prefetch(child_hash);

            let score = -self.quiescence(&child_position, &mut -beta, -*alpha, ply + 1, pv_node);
            self.node_count += 1;

            if score > best_value {
                best_value = score;
                best_move = Some(capture);
            }

            if score > *alpha {
                *alpha = score;
            }

            if score >= beta {
                break;
            }
        }

        // TT store (depth 0 = quiescence)
        let bound = if best_value <= original_alpha {
            TTBound::Upper
        } else if best_value >= beta {
            TTBound::Lower
        } else {
            TTBound::Exact
        };

        transposition_table::put(
            hash,
            TTEntry {
                hash,
                depth: 0,
                bound,
                best_move,
                static_eval,
                score: best_value,
                generation: transposition_table::get_age(),
            },
        );

        best_value
    }

    fn get_sorted_moves(
        &self,
        position: &Chess,
        ply: usize,
        hash_move: &Option<Move>,
    ) -> Vec<(i32, Move, Option<bool>)> {
        let move_list = position.legal_moves();
        let turn = position.turn() as usize;
        let killers = self.killer_move_table[ply];

        let mut scored: Vec<(i32, Move, Option<bool>)> = Vec::with_capacity(move_list.len());
        for m in move_list {
            let mut above_0_see = None;
            let score = if Some(m) == *hash_move {
                2_000_000_000 // Hash move is highest priority
            } else if let Some(victim) = m.capture() {
                let mvv_lva = super::eval::MVV_LVA[victim as usize - 1][m.role() as usize - 1];
                let cap_hist = self.capture_history_score(&m);
                if !super::see::see(position, &m, 0) {
                    above_0_see = Some(false);
                    -1_000_000_000 + mvv_lva + cap_hist // after quiets
                } else {
                    above_0_see = Some(true);
                    1_000_000_000 + mvv_lva + cap_hist
                }
            } else if killers.contains_move(m) {
                900_000_000 // Same value as MVV-LVA so it's above bad captures but below good ones
            } else {
                // History moves
                self.history_score(turn, ply, &m)
            };

            scored.push((score, m, above_0_see));
        }

        // sort the scores
        scored.sort_unstable_by_key(|&(s, _, _)| -s);
        scored
    }

    fn sort_captures(&self, moves: &mut MoveList) {
        moves.sort_unstable_by_key(|m| {
            if let Some(victim) = m.capture() {
                -super::eval::MVV_LVA[victim as usize - 1][m.role() as usize - 1]
            } else {
                100000 // aka show all normal moves last
            }
        });
    }

    fn store_killer_move(&mut self, ply: usize, m: Move) {
        if !self.killer_move_table[ply].contains_move(m) {
            self.killer_move_table[ply].insert_move(m);
        }
    }
}
