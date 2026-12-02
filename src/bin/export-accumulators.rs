use std::env;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};

use anyhow::{Context, Result, bail};
use sfbinpack::CompressedTrainingDataEntryReader;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Position};

// Reuse the engine's NNUE implementation and embedded network.
#[path = "../nn/network.rs"]
mod network;

const MAGIC: &[u8; 8] = b"BTSNN001";
const FORMAT_VERSION: u32 = 1;
const INPUT_DIM: u32 = 2048;

// Record layout:
//   [2048 x i16] accumulator values
//   [i16]         Stockfish score, side-to-move perspective
//   [i16]         Game result, side-to-move perspective
//   [u16]         Ply
//   [i16]         Reserved
//   [i32]         Bergentrück NNUE evaluation, side-to-move perspective
const RECORD_SIZE: usize = 2048 * 2 + 2 + 2 + 2 + 2 + 4;

struct Config {
    input: String,
    output: String,
    max_positions: Option<u64>,
}

fn parse_args() -> Result<Config> {
    let mut args = env::args().skip(1);

    let input = args.next().context("Missing input .binpack file")?;

    let output = args.next().context("Missing output .snn file")?;

    let mut max_positions = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--max-positions" => {
                let value = args.next().context("--max-positions requires a number")?;

                max_positions = Some(
                    value
                        .parse::<u64>()
                        .context("Invalid --max-positions value")?,
                );
            }
            _ => bail!("Unknown argument: {arg}"),
        }
    }

    Ok(Config {
        input,
        output,
        max_positions,
    })
}

fn write_header(writer: &mut BufWriter<File>) -> Result<()> {
    writer.write_all(MAGIC)?;
    writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
    writer.write_all(&INPUT_DIM.to_le_bytes())?;

    // Placeholder for the number of records.
    writer.write_all(&0u64.to_le_bytes())?;

    Ok(())
}

fn write_record(
    writer: &mut BufWriter<File>,
    values: &[i16; 2048],
    score: i16,
    result: i16,
    ply: u16,
    nnue_eval: i32,
) -> Result<()> {
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }

    writer.write_all(&score.to_le_bytes())?;
    writer.write_all(&result.to_le_bytes())?;
    writer.write_all(&ply.to_le_bytes())?;

    // Reserved for future metadata.
    writer.write_all(&0i16.to_le_bytes())?;

    writer.write_all(&nnue_eval.to_le_bytes())?;

    Ok(())
}

fn main() -> Result<()> {
    let config = parse_args()?;

    let input_file =
        File::open(&config.input).with_context(|| format!("Could not open {}", config.input))?;

    let output_file = File::create(&config.output)
        .with_context(|| format!("Could not create {}", config.output))?;

    let mut reader = CompressedTrainingDataEntryReader::new(input_file)
        .context("Could not initialise binpack reader")?;

    let mut writer = BufWriter::new(output_file);
    write_header(&mut writer)?;

    let mut count = 0u64;

    while reader.has_next() {
        if config.max_positions.is_some_and(|limit| count >= limit) {
            break;
        }

        let entry = reader.next();

        // Convert the binpack position to a Shakmaty position.
        // This baseline intentionally uses FEN conversion so that the
        // exporter relies on the existing, tested NNUE refresh path.
        let fen = entry
            .pos
            .fen()
            .map_err(|e| anyhow::anyhow!("Could not convert binpack position to FEN: {e:?}"))?;

        let position = fen
            .parse::<Fen>()
            .context("Could not parse binpack FEN")?
            .into_position(CastlingMode::Standard)
            .context("Could not construct chess position")?;

        // Recompute both perspectives from scratch.
        let accumulators = network::refresh(&position);

        // Export in side-to-move-first order.
        let values = network::snapshot(&accumulators, position.turn());

        // Keep the engine's evaluation in the same perspective as
        // the Stockfish score and result stored in the binpack entry.
        let nnue_eval = network::evaluate(&accumulators, position.turn());

        write_record(
            &mut writer,
            &values,
            entry.score,
            entry.result,
            entry.ply,
            nnue_eval,
        )?;

        count += 1;

        if count % 100_000 == 0 {
            eprintln!("Exported {count} positions");
        }
    }

    writer.flush()?;

    // Update the record count in the header.
    writer.seek(SeekFrom::Start(16))?;
    writer.write_all(&count.to_le_bytes())?;
    writer.flush()?;

    eprintln!("Export complete: {count} positions");
    eprintln!("Output: {}", config.output);
    eprintln!("Record size: {RECORD_SIZE} bytes");
    eprintln!("Output size: {} bytes", 24 + count * RECORD_SIZE as u64);

    Ok(())
}
