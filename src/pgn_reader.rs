use std::error::Error;
use std::fs::File;
use std::ops::ControlFlow;
use std::path::Path;

use pgn_reader::{RawComment, RawTag, Reader, SanPlus, Skip, Visitor};
use shakmaty::{CastlingMode, Chess, Color, Move, Position, fen::Fen};

use crate::search::MATE_SCORE;

mod input;
mod output;

pub mod cli;
pub mod sfbinpack;
pub mod viriformat;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameResult {
    WhiteWin,
    Draw,
    BlackWin,
}

impl GameResult {
    fn from_tag(s: &[u8]) -> Option<Self> {
        match s {
            b"1-0" => Some(Self::WhiteWin),
            b"0-1" => Some(Self::BlackWin),
            b"1/2-1/2" => Some(Self::Draw),
            _ => None, // "*" = unfinished, skip the game
        }
    }

    // viriformat WDL byte: 0 = Black win, 1 = draw, 2 = white win
    pub fn wdl_u8(self) -> u8 {
        match self {
            Self::BlackWin => 0,
            Self::Draw => 1,
            Self::WhiteWin => 2,
        }
    }

    // sf-binpack style result from the point of view of `stm`: -1 / 0 / 1
    pub fn for_side(self, stm: Color) -> i16 {
        match (self, stm) {
            (Self::Draw, _) => 0,
            (Self::WhiteWin, Color::White) | (Self::BlackWin, Color::Black) => 1,
            _ => -1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RecordedMove {
    pub mv: Move,
    // from white pov centipawns, None if the move had no parsable comment.
    pub score: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct GameRecord {
    // starting position
    pub start: Chess,

    pub result: GameResult,
    pub moves: Vec<RecordedMove>,
}

impl GameRecord {
    pub fn replay(&self) -> impl Iterator<Item = (Chess, &RecordedMove)> + '_ {
        let mut pos = self.start.clone();
        self.moves.iter().map(move |rm| {
            let before = pos.clone();
            pos.play_unchecked(rm.mv);
            (before, rm)
        })
    }
}

// parses engine comments like `+11.41/9 0.009s, n=6911` or `-M2/12 0.005s`.
// returns the score from the point of view of the side that just moved.
pub fn parse_engine_comment(comment: &str) -> Option<i32> {
    let token = comment.split_whitespace().next()?; // "+11.41/9"
    let score = token.split('/').next()?; // "+11.41"

    let (sign, body) = match score.chars().next()? {
        '+' => (1i32, &score[1..]),
        '-' => (-1i32, &score[1..]),
        _ => (1i32, score),
    };

    if let Some(n) = body.strip_prefix('M') {
        let n: i32 = n.parse().ok()?;
        let magnitude = (MATE_SCORE - 2 * n).max(1);
        return Some(sign * magnitude);
    }

    let pawns: f64 = body.parse().ok()?;
    Some((pawns * 100.0).round() as i32 * sign)
}

// Working state while a game's movetext is being read.
pub struct Replay {
    current: Chess, // board after the last move
    start: Chess,
    result: GameResult,
    moves: Vec<RecordedMove>,
}

pub struct PgnTags {
    fen: Option<Fen>, // parsed later, once we know the castling mode
    result: Option<GameResult>,
    castling_mode: CastlingMode,
}

// Lowk i hate this pgn reader implementation
// it's too verbose and probably should've wrote my own parser at this point
// but oh well, i'm in too deep with it
pub struct PgnReader;

impl Visitor for PgnReader {
    type Tags = PgnTags;
    type Movetext = Replay;
    type Output = Result<GameRecord, Box<dyn Error>>;

    fn begin_tags(&mut self) -> ControlFlow<Self::Output, Self::Tags> {
        ControlFlow::Continue(PgnTags {
            fen: None,
            result: None,
            castling_mode: CastlingMode::Standard,
        })
    }

    fn tag(
        &mut self,
        tags: &mut Self::Tags,
        name: &[u8],
        value: RawTag<'_>,
    ) -> ControlFlow<Self::Output> {
        if name == b"FEN" {
            match Fen::from_ascii(value.as_bytes()) {
                Ok(fen) => tags.fen = Some(fen),
                Err(err) => return ControlFlow::Break(Err(err.into())),
            }
        } else if name == b"Result" {
            tags.result = GameResult::from_tag(value.as_bytes());
        } else if name == b"Variant" {
            tags.castling_mode = match value.as_bytes().to_ascii_lowercase().as_slice() {
                b"standard" | b"chess" => CastlingMode::Standard,
                b"chess960" | b"fischerandom" => CastlingMode::Chess960,
                _ => {
                    return ControlFlow::Break(Err(format!(
                        "unsupported variant: {}",
                        String::from_utf8_lossy(value.as_bytes())
                    )
                    .into()));
                }
            };
        }
        ControlFlow::Continue(())
    }

    fn begin_movetext(&mut self, tags: Self::Tags) -> ControlFlow<Self::Output, Self::Movetext> {
        let Some(result) = tags.result else {
            return ControlFlow::Break(Err("game has no usable Result tag".into()));
        };
        let start = match tags.fen {
            Some(fen) => match fen.into_position::<Chess>(tags.castling_mode) {
                Ok(pos) => pos,
                Err(err) => return ControlFlow::Break(Err(err.into())),
            },
            None => Chess::default(),
        };
        ControlFlow::Continue(Replay {
            current: start.clone(),
            start,
            result,
            moves: Vec::new(),
        })
    }

    fn san(&mut self, st: &mut Self::Movetext, san_plus: SanPlus) -> ControlFlow<Self::Output> {
        match san_plus.san.to_move(&st.current) {
            Ok(mv) => {
                st.current.play_unchecked(mv);
                st.moves.push(RecordedMove { mv, score: None }); // filled in by the comment
                ControlFlow::Continue(())
            }
            Err(err) => ControlFlow::Break(Err(err.into())),
        }
    }

    fn comment(
        &mut self,
        st: &mut Self::Movetext,
        comment: RawComment<'_>,
    ) -> ControlFlow<Self::Output> {
        if let Ok(text) = std::str::from_utf8(comment.as_bytes())
            && let Some(mover_cp) = parse_engine_comment(text)
        {
            // After the move, if it's black's turn then white was the mover
            let white_cp = if st.current.turn() == Color::Black {
                mover_cp
            } else {
                -mover_cp
            };
            // A comment belongs to the move before it
            if let Some(last) = st.moves.last_mut() {
                last.score = Some(white_cp);
            }
        }
        ControlFlow::Continue(())
    }

    fn begin_variation(&mut self, _st: &mut Self::Movetext) -> ControlFlow<Self::Output, Skip> {
        ControlFlow::Continue(Skip(true)) // ignore side lines
    }

    fn end_game(&mut self, st: Self::Movetext) -> Self::Output {
        Ok(GameRecord {
            start: st.start,
            result: st.result,
            moves: st.moves,
        })
    }
}

/// Returns a list of games in the pgn file as a GameRecord list
pub fn read_pgn(reader: impl std::io::Read) -> anyhow::Result<Vec<GameRecord>> {
    let mut reader = Reader::new(reader);
    let mut visitor = PgnReader;
    let mut all = Vec::new();
    while let Some(game) = reader.read_game(&mut visitor)? {
        match game {
            Ok(game) => all.push(game),
            Err(e) => eprintln!("skipping game: {e}"),
        }
    }
    Ok(all)
}

#[allow(unused)]
/// Return a list of games from all pgn files in a given directory
pub fn read_pgns<P: AsRef<Path>>(dir: P) -> anyhow::Result<Vec<GameRecord>> {
    let files = input::collect_pgn_files(dir.as_ref())?;
    let mut all = Vec::new();

    let mut count = 0;
    for file in files {
        all.extend(read_pgn(File::open(file)?)?);
        count += 1;
    }
    println!("Read {} games from {} files", all.len(), count);

    Ok(all)
}
