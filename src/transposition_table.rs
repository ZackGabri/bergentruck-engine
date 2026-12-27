use std::{cell::UnsafeCell, num::NonZeroU16, sync::OnceLock};

use shakmaty::{Chess, Move, Position, Role, Square, zobrist::Zobrist64};

use crate::search::MATE_SCORE;

// SAFETY:
// We allow benign data races:
// - entries are copied in/out
// - no references escape
// - overwrites are allowed
#[derive(Debug)]
pub struct GlobalTT(UnsafeCell<TTable>);
unsafe impl Sync for GlobalTT {}

static TT: OnceLock<GlobalTT> = OnceLock::new();

#[inline(always)]
fn tt() -> &'static GlobalTT {
    TT.get_or_init(|| GlobalTT(UnsafeCell::new(TTable::new())))
}

#[inline(always)]
pub fn get<'a>(hash: TTHash) -> &'a TTEntry {
    unsafe { (*tt().0.get()).get(hash) }
}

#[inline(always)]
pub fn put(hash: TTHash, entry: TTEntry) {
    unsafe { (*tt().0.get()).put(hash, entry) }
}

#[inline(always)]
pub fn hashfull() -> u32 {
    unsafe { (*tt().0.get()).hashfull() }
}

#[inline(always)]
pub fn prefetch(hash: TTHash) {
    unsafe { (*tt().0.get()).prefetch(hash) }
}

#[inline(always)]
pub fn clear() {
    unsafe { (*tt().0.get()).clear() }
}

#[inline(always)]
pub fn get_age() -> u8 {
    unsafe { (*tt().0.get()).get_age() }
}

#[inline(always)]
pub fn inc_age() {
    unsafe { (*tt().0.get()).inc_age() }
}

#[inline(always)]
pub fn resize() {
    let new_size = crate::engine_options().get_number("Hash");
    unsafe {
        // SAFETY:
        // - Search threads are stopped
        // - No concurrent reads/writes
        (*tt().0.get()).resize(new_size);
    }
}

pub type TTHash = Zobrist64;
pub struct TTable {
    table: Box<[TTEntry]>,
    length: usize,
    generation: u8,
}

impl TTable {
    pub fn new() -> Self {
        let bytes = crate::engine_options().get_number("Hash") * 1024 * 1024;

        // calculate how many entries will fit in that memory size
        let table_length = bytes / size_of::<TTEntry>();
        Self {
            table: vec![TTEntry::default(); table_length].into_boxed_slice(),
            length: table_length,
            generation: 0,
        }
    }

    #[inline(always)]
    pub fn get(&self, hash: TTHash) -> &TTEntry {
        &self.table[self.get_index(&hash)]
    }

    #[inline(always)]
    pub fn get_age(&self) -> u8 {
        self.generation
    }

    #[inline(always)]
    fn is_older(&self, entry_age: u8) -> bool {
        self.generation.wrapping_sub(entry_age) > 0
    }

    #[inline(always)]
    pub fn put(&mut self, hash: TTHash, entry: TTEntry) {
        let index = self.get_index(&hash);
        let prev_entry = &self.table[index];

        let no_existing_entry = prev_entry.hash.0 == 0;
        let is_hash_collision = prev_entry.hash != hash;
        let is_older = self.is_older(prev_entry.generation());
        let improves_bound = entry.bound() == TTBound::Exact
            && prev_entry.bound() != TTBound::Exact
            && entry.depth >= prev_entry.depth;

        if no_existing_entry
            || is_hash_collision
            || is_older
            || entry.depth.saturating_add(4) > prev_entry.depth
            || improves_bound
        {
            self.table[index] = entry;
        }
    }

    #[inline(always)]
    pub fn inc_age(&mut self) {
        self.generation = (self.generation + 1) & 0x3F;
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.table.fill(TTEntry::default());
    }

    #[inline(always)]
    fn get_index(&self, hash: &TTHash) -> usize {
        (hash.0 as usize) & (self.length - 1)
    }

    pub fn resize(&mut self, megabytes: usize) {
        let bytes = megabytes * 1024 * 1024;
        let table_length = bytes / size_of::<TTEntry>();

        self.table = vec![TTEntry::default(); table_length].into_boxed_slice();
        self.length = table_length;
    }

    // estimates how full the hash table is by sampling a few hashes
    pub fn hashfull(&self) -> u32 {
        const SAMPLE: usize = 1000;
        if self.length == 0 {
            return 0;
        }

        let stride = (self.length / SAMPLE).max(1); // to avoid .step_by(0) panic
        let mut sampled = 0;
        let mut used = 0;

        for i in (0..self.length).step_by(stride).take(SAMPLE) {
            sampled += 1;
            let sample = &self.table[i];

            if sample.hash.0 != 0 && sample.generation() == self.generation {
                used += 1;
            }
        }

        ((used * 1000) / sampled) as u32
    }

    pub fn prefetch(&self, hash: TTHash) {
        let index = self.get_index(&hash);
        let ptr = unsafe { self.table.as_ptr().add(index) };

        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(ptr as *const _);
        }

        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!(
                "prfm pldl1keep, [{0}]", // L1 load prefetch
                in(reg) ptr,
                options(nostack, preserves_flags),
            );
        }

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = ptr;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TTBound {
    Exact = 0,
    Upper,
    Lower,
}

#[derive(Clone, Debug)]
pub struct TTEntry {
    pub hash: TTHash,
    pub depth: u8,
    pub score: i16,
    pub static_eval: i16,
    pub best_move: Option<PackedMove>,
    gen_bound: u8,
}

impl TTEntry {
    pub fn new(
        hash: TTHash,
        bound: TTBound,
        depth: usize,
        score: i32,
        static_eval: i32,
        best_move: Option<shakmaty::Move>,
        generation: u8,
    ) -> Self {
        Self {
            hash,
            best_move: best_move.and_then(PackedMove::pack),
            score: score as i16,
            static_eval: static_eval as i16,
            depth: depth.min(u8::MAX as usize) as u8,
            gen_bound: (generation << 2) | bound as u8,
        }
    }

    #[inline(always)]
    pub fn bound(&self) -> TTBound {
        match self.gen_bound & 0b11 {
            0 => TTBound::Exact,
            1 => TTBound::Upper,
            _ => TTBound::Lower,
        }
    }

    #[inline(always)]
    pub fn generation(&self) -> u8 {
        self.gen_bound >> 2
    }
}

impl Default for TTEntry {
    fn default() -> Self {
        Self {
            hash: Default::default(),
            depth: Default::default(),
            best_move: None,
            score: -MATE_SCORE as i16,
            static_eval: -MATE_SCORE as i16,
            gen_bound: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackedMove(NonZeroU16);

impl PackedMove {
    /// from (6 bits) | to (6 bits) | promotion (3 bits)
    #[inline]
    pub fn pack(m: Move) -> Option<Self> {
        let from = m.from()? as u16; // None only for Put
        let to = m.to() as u16; // rook square when castling
        let promotion = m.promotion().map_or(0, |r| r as u16);
        NonZeroU16::new(from | (to << 6) | (promotion << 12)).map(Self)
    }

    #[inline]
    pub fn unpack(self, pos: &Chess) -> Option<Move> {
        let bits = self.0.get();
        let from = Square::new((bits & 0x3F) as u32);
        let to = Square::new(((bits >> 6) & 0x3F) as u32);
        let promotion = match bits >> 12 {
            2 => Some(Role::Knight),
            3 => Some(Role::Bishop),
            4 => Some(Role::Rook),
            5 => Some(Role::Queen),
            _ => None,
        };

        let board = pos.board();
        let role = board.role_at(from)?;
        let capture = board.role_at(to);

        let m = if role == Role::King && board.color_at(to) == Some(pos.turn()) {
            Move::Castle {
                king: from,
                rook: to,
            }
        } else if role == Role::Pawn && from.file() != to.file() && capture.is_none() {
            Move::EnPassant { from, to }
        } else {
            Move::Normal {
                role,
                from,
                capture,
                to,
                promotion,
            }
        };

        Some(m)
    }
}
