use arrayvec::ArrayVec;
use shakmaty::{Chess, Color, Move, MoveList, Position, Role};

use crate::search::MAX_PSUEDO_MOVES;
use crate::search::eval::MVV_LVA;
use crate::search::negamax::Negamax;
use crate::search::see::see;

const TT_SCORE: i32 = 2_000_000_000;
const QUEEN_PROMOTION_BONUS: i32 = 100_000;
const GOOD_NOISY_SCORE: i32 = 1_000_000_000;
const BAD_NOISY_SCORE: i32 = -1_000_000_000;

// Shakmaty uses 270 internally and our constant is 280 but idc
// todo: change MAX_PSUEDO_MOVES to 270 so it matches shakmaty's internals
type ScoredMoves = ArrayVec<(i32, Move), MAX_PSUEDO_MOVES>;

/// `(score, move, passed SEE >= 0)`
pub type PickedMove = (i32, Move, Option<bool>);

#[derive(Clone, Copy)]
pub enum MovePickerStage {
    TTMove,
    ScoreNoisy,
    GoodNoisy,
    ScoreQuiets,
    Quiets,
    BadNoisy,
    Done,
}

pub struct MovePicker<'a> {
    position: &'a Chess,
    moves: MoveList,
    scored: ScoredMoves,
    bad_noisies: ScoredMoves,
    bad_index: usize,
    ply: usize,
    hash_move: Option<Move>,
    turn: Color,
    skip_quiets: bool,
    stage: MovePickerStage,
}

impl<'a> MovePicker<'a> {
    pub fn new(position: &'a Chess, hash_move: Option<Move>, ply: usize) -> Self {
        Self {
            position,
            moves: position.legal_moves(),
            scored: ArrayVec::new(),
            bad_noisies: ArrayVec::new(),
            bad_index: 0,
            turn: position.turn(),
            hash_move,
            ply,
            skip_quiets: false,
            stage: if hash_move.is_some() {
                MovePickerStage::TTMove
            } else {
                MovePickerStage::ScoreNoisy
            },
        }
    }

    pub fn captures(position: &'a Chess, hash_move: Option<Move>, ply: usize) -> Self {
        Self {
            position,
            moves: position.capture_moves(),
            scored: ArrayVec::new(),
            bad_noisies: ArrayVec::new(),
            bad_index: 0,
            turn: position.turn(),
            hash_move,
            ply,
            skip_quiets: true,
            stage: if hash_move.is_some() {
                MovePickerStage::TTMove
            } else {
                MovePickerStage::ScoreNoisy
            },
        }
    }

    // todo: move history into it's own struct/file
    // so we don't have to take a refernce to negamax
    pub fn next(&mut self, search: &Negamax) -> Option<PickedMove> {
        loop {
            match self.stage {
                MovePickerStage::TTMove => {
                    self.stage = MovePickerStage::ScoreNoisy;

                    // Removing the hash move stops other stages from returning it again
                    if let Some(i) = self.moves.iter().position(|&m| Some(m) == self.hash_move) {
                        return Some((TT_SCORE, self.moves.swap_remove(i), None));
                    }
                }
                MovePickerStage::ScoreNoisy => {
                    for &m in &self.moves {
                        if m.capture().is_none() && m.promotion().is_none() {
                            continue;
                        }

                        let mut score = m.capture().map_or(0, |victim| {
                            MVV_LVA[victim as usize - 1][m.role() as usize - 1]
                        });

                        if m.promotion() == Some(Role::Queen) {
                            score += QUEEN_PROMOTION_BONUS;
                        }

                        self.scored.push((score, m));
                    }

                    self.moves
                        .retain(|m| m.capture().is_none() && m.promotion().is_none());

                    self.stage = MovePickerStage::GoodNoisy;
                }
                MovePickerStage::GoodNoisy => match pick_best(&mut self.scored) {
                    // SEE runs only for captures we actually reach
                    Some((score, m)) => {
                        if see(self.position, &m, 0) {
                            return Some((GOOD_NOISY_SCORE + score, m, Some(true)));
                        }

                        self.bad_noisies.push((BAD_NOISY_SCORE + score, m));
                    }

                    None => self.stage = MovePickerStage::ScoreQuiets,
                },
                MovePickerStage::ScoreQuiets => {
                    if self.skip_quiets {
                        self.stage = MovePickerStage::BadNoisy;
                        continue;
                    }

                    let turn = self.turn as usize;

                    for &m in &self.moves {
                        let score = search.history_score(turn, self.ply, &m);
                        self.scored.push((score, m));
                    }

                    self.stage = MovePickerStage::Quiets;
                }
                MovePickerStage::Quiets => {
                    if self.skip_quiets {
                        self.stage = MovePickerStage::BadNoisy;
                        continue;
                    }
                    match pick_best(&mut self.scored) {
                        Some((score, m)) => return Some((score, m, None)),
                        None => self.stage = MovePickerStage::BadNoisy,
                    }
                }
                MovePickerStage::BadNoisy => match self.bad_noisies.get(self.bad_index) {
                    Some(&(score, m)) => {
                        self.bad_index += 1;
                        return Some((score, m, Some(false)));
                    }

                    None => self.stage = MovePickerStage::Done,
                },
                MovePickerStage::Done => return None,
            }
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }

    #[inline(always)]
    pub fn skip_quiets(&mut self) {
        self.skip_quiets = true;
    }
}

// lazy selection sort
fn pick_best(moves: &mut ScoredMoves) -> Option<(i32, Move)> {
    let best = (0..moves.len()).max_by_key(|&i| moves[i].0)?;
    Some(moves.swap_remove(best))
}
