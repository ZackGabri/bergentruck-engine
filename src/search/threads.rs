use std::sync::atomic::Ordering;
use std::sync::{Arc, atomic::AtomicBool};
use std::{io, thread};

use shakmaty::{Chess, Position};

use crate::search::history::HistoryHeuristics;

use super::SearchOptions;
use super::repetition::RepetitionTable;

pub fn stop_search(search_thread: &mut Option<SearchThread>, histories: &mut HistoryHeuristics) {
    if let Some(thread) = search_thread.take() {
        *histories = thread.stop_and_join();
    }
}

pub struct SearchThread {
    stop: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    handle: thread::JoinHandle<HistoryHeuristics>,
}

impl SearchThread {
    pub fn spawn(
        position: &Chess,
        repetition: &RepetitionTable,
        mut histories: HistoryHeuristics,
        options: SearchOptions,
    ) -> io::Result<Self> {
        let position = position.clone();
        let mut repetition = repetition.clone();

        let stop = Arc::clone(&options.stop);
        let thread_stop = Arc::clone(&stop);
        let running = Arc::new(AtomicBool::new(true));
        let thread_running = Arc::clone(&running);
        let infinite = options.infinite;

        let handle = thread::Builder::new()
            .name("search".into())
            .spawn(move || {
                let (best_move, _, _) = super::search(
                    &position,
                    Some(&mut repetition),
                    Some(&mut histories),
                    options,
                );

                // `go infinite` shouldn't print a move until `stop` is recieved, even if the search finishes
                if infinite {
                    while !thread_stop.load(Ordering::Acquire) {
                        thread::park();
                    }
                }

                // clear BEFORE printing, so the GUI's next command is never dropped
                thread_running.store(false, Ordering::Release);

                if let Some(m) = best_move {
                    println!("bestmove {}", m.to_uci(position.castles().mode()));
                }

                histories
            })?;

        Ok(Self {
            stop,
            running,
            handle,
        })
    }

    pub fn stop_and_join(self) -> HistoryHeuristics {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.thread().unpark();
        self.handle.join().unwrap_or_default()
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }
}
