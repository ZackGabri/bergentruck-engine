use crate::pgn_reader::PgnReader;
use crate::pgn_reader::viriformat::*;
use crate::pgn_reader::*;
use crate::search::MATE_SCORE;
use pgn_reader::Reader;

#[test]
fn parses_engine_comments() {
    assert_eq!(
        parse_engine_comment("+11.41/9 0.009s, n=6911, sd=15"),
        Some(1141)
    );
    assert_eq!(parse_engine_comment("-0.25/9 0.009s"), Some(-25));
    assert_eq!(parse_engine_comment("+M3/11 0.008s"), Some(MATE_SCORE - 6));
    assert_eq!(
        parse_engine_comment("-M2/12 0.005s"),
        Some(-(MATE_SCORE - 4))
    );
    assert_eq!(parse_engine_comment("book"), None);
}

#[test]
fn reads_sample_game() {
    let pgn = br#"[Event "t"]
    [Result "1-0"]
    [SetUp "1"]
    [FEN "r1bqkbn1/Q3p1pr/1pp2pP1/3p3p/1n5P/2P2N2/PP1PPPBR/RNB1K3 w Qq - 0 11"]
    
    11. Qxa8 {+11.41/9 0.009s, n=6911, sd=15} Nc2+ {-13.09/9 0.009s, n=6460, sd=12} 1-0
    "#;
    let mut reader = Reader::new(&pgn[..]);
    let mut visitor = PgnReader;
    let game = reader
        .read_game(&mut visitor)
        .unwrap()
        .unwrap()
        .map_err(|e| e.to_string())
        .unwrap();

    assert_eq!(game.result, GameResult::WhiteWin);
    assert_eq!(game.moves.len(), 2);
    assert_eq!(game.moves[0].score, Some(1141));
    assert_eq!(game.moves[1].score, Some(1309));
}

#[test]
fn viriformat_startpos_board_layout() {
    let b = pack_board(&Chess::default(), 1);
    assert_eq!(
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        0xFFFF_0000_0000_FFFF
    );
    assert_eq!(b[24], 64); // white to move, no en passant
    assert_eq!(b[30], 1); // draw
    assert_eq!(u16::from_le_bytes(b[26..28].try_into().unwrap()), 1);
}

#[test]
fn viriformat_file_size_matches_spec() {
    // 32-byte board + 4 bytes per move + 4-byte terminator
    let pgn = br#"[Result "1-0"]

1. e4 {+0.30/9 0.01s} e5 {-0.20/9 0.01s} 1-0
"#;
    let mut reader = pgn_reader::Reader::new(&pgn[..]);
    let game = reader
        .read_game(&mut PgnReader)
        .unwrap()
        .unwrap()
        .map_err(|e| e.to_string())
        .unwrap();
    let mut buf = Vec::new();
    write_game(&mut buf, &game).unwrap();
    assert_eq!(buf.len(), 32 + 4 * 2 + 4);
}

#[test]
fn sfbinpack_validate_output() {
    use std::{
        fs::File,
        panic::{self, AssertUnwindSafe},
        path::Path,
    };

    use ::sfbinpack::CompressedTrainingDataEntryReader;

    #[derive(Default, Clone, Copy)]
    struct Stats {
        positions: u64,
        out_of_window: u64,
    }

    /// Reads every entry in one file using the sfbinpack reader.
    /// Returns Err with a message if the reader fails partway through.
    fn scan(path: &Path) -> Result<Stats, (Stats, String)> {
        let file = File::open(path).map_err(|e| (Stats::default(), e.to_string()))?;
        let mut reader = CompressedTrainingDataEntryReader::new(file)
            .map_err(|e| (Stats::default(), format!("open failed: {e:?}")))?;

        let mut stats = Stats::default();

        // The reader's next() may panic on corrupt data, so catch that and mark the file bad.
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            while reader.has_next() {
                let entry = reader.next();
                if !(-2000..=2000).contains(&entry.score) {
                    stats.out_of_window += 1;
                }
                stats.positions += 1;
            }
        }));

        match result {
            Ok(()) => Ok(stats),
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "reader panicked".to_string());
                Err((stats, msg))
            }
        }
    }

    // Silence the default panic message; we print our own BAD line instead.
    panic::set_hook(Box::new(|_| {}));

    let mut paths: Vec<_> = std::fs::read_dir("packed_data")
        .unwrap()
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()
        .unwrap();
    paths.retain(|p| p.extension().is_some_and(|e| e == "binpack"));
    paths.sort();

    let mut total = Stats::default();
    let mut good_files = 0usize;
    let mut bad_files: Vec<String> = Vec::new();

    for path in &paths {
        match scan(path) {
            Ok(s) => {
                println!(
                    "OK   {}: {} positions, {} outside ±2000",
                    path.display(),
                    s.positions,
                    s.out_of_window
                );
                total.positions += s.positions;
                total.out_of_window += s.out_of_window;
                good_files += 1;
            }
            Err((s, msg)) => {
                println!(
                    "BAD  {} after {} positions: {msg}",
                    path.display(),
                    s.positions
                );
                bad_files.push(path.display().to_string());
            }
        }
    }

    println!(
        "\nTotal (good files only): {good_files} files, {} positions, {} outside ±2000",
        total.positions, total.out_of_window
    );
    println!("{} bad file(s)", bad_files.len());

    if !bad_files.is_empty() {
        println!("\n# Paste into PowerShell to move them out of packed_data/:");
        println!("New-Item -ItemType Directory -Force data_bad");
        for path in &bad_files {
            println!("Move-Item {path} data_bad\\");
        }
    }
    assert!(bad_files.is_empty());
}
