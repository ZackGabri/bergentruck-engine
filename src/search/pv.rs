use shakmaty::Move;

use crate::search::MAX_PLY;

const TABLE_SIZE: usize = (MAX_PLY * MAX_PLY + MAX_PLY) / 2;

pub struct PVTable {
    table: [Option<Move>; TABLE_SIZE],
    lengths: [usize; MAX_PLY],
}

impl PVTable {
    pub fn new() -> Self {
        Self {
            table: [None; TABLE_SIZE],
            lengths: [0; MAX_PLY],
        }
    }

    #[inline(always)]
    pub fn offset(ply: usize) -> usize {
        ply * (2 * MAX_PLY + 1 - ply) / 2
    }

    #[inline(always)]
    pub fn clear(&mut self, ply: usize) {
        self.lengths[ply] = 0;
    }

    #[inline(always)]
    pub fn set_move(&mut self, ply: usize, mov: Option<Move>) {
        self.table[Self::offset(ply)] = mov;
        self.lengths[ply] = usize::from(mov.is_some());
    }

    #[inline(always)]
    pub fn update(&mut self, ply: usize, mov: Move) {
        let start = Self::offset(ply);
        let child = start + MAX_PLY - ply;
        let child_len = self.lengths[ply + 1];

        self.table[start] = Some(mov);
        self.table.copy_within(child..child + child_len, start + 1);
        self.lengths[ply] = child_len + 1;
    }

    pub fn best_move(&self) -> Option<Move> {
        if self.lengths[0] > 0 {
            self.table[0]
        } else {
            None
        }
    }

    // Keep only the root move (after a fail high)
    pub fn truncate_root(&mut self) {
        self.lengths[0] = self.lengths[0].min(1);
    }
}

impl Default for PVTable {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for PVTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mode = if crate::engine_options().get_bool("UCI_Chess960") {
            shakmaty::CastlingMode::Chess960
        } else {
            shakmaty::CastlingMode::Standard
        };

        let root = &self.table[..self.lengths[0]];
        for (i, m) in root.iter().flatten().enumerate() {
            if i > 0 {
                f.write_str(" ")?;
            }
            write!(f, "{}", m.to_uci(mode))?;
        }

        Ok(())
    }
}
