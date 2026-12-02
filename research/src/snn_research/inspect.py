
import argparse
from pathlib import Path

import numpy as np

from snn_research.dataset import SNNFile, RECORD_SIZE


def describe(name: str, values: np.ndarray):
    values = np.asarray(values)

    print(f"\n{name}")
    print(f"  Min:    {values.min()}")
    print(f"  Max:    {values.max()}")
    print(f"  Mean:   {values.mean():.4f}")
    print(f"  Std:    {values.std():.4f}")
    print(f"  Median: {np.median(values):.4f}")


def accumulator_statistics(records, batch_size: int):
    total = 0
    sum_values = 0.0
    sum_squares = 0.0
    minimum = np.iinfo(np.int16).max
    maximum = np.iinfo(np.int16).min

    for start in range(0, len(records), batch_size):
        end = min(start + batch_size, len(records))

        batch = records["accumulator"][start:end].astype(np.float64)

        total += batch.size
        sum_values += batch.sum()
        sum_squares += np.square(batch).sum()

        minimum = min(minimum, int(batch.min()))
        maximum = max(maximum, int(batch.max()))

    mean = sum_values / total
    variance = max(0.0, sum_squares / total - mean * mean)

    print("\nAccumulator values")
    print(f"  Min:    {minimum}")
    print(f"  Max:    {maximum}")
    print(f"  Mean:   {mean:.4f}")
    print(f"  Std:    {np.sqrt(variance):.4f}")


def inspect(path: Path, batch_size: int):
    with SNNFile(path) as dataset:
        records = dataset.records

        print("Dataset information")
        print(f"  File:        {path}")
        print(f"  Positions:   {len(dataset):,}")
        print(f"  Input dim:   {dataset.input_dim}")
        print(f"  Record size: {RECORD_SIZE:,} bytes")
        print(f"  File size:   {path.stat().st_size:,} bytes")
        print(f"  File size:   {path.stat().st_size / 1e9:.3f} GB")

        describe("Recorded self-play scores", records["score"])
        describe("Bergentrück NNUE evaluations", records["nnue_eval"])
        describe("Game results", records["result"])
        describe("Position ply", records["ply"])
        
        print("\nResult distribution")
        values, counts = np.unique(
            records["result"], return_counts=True
        )

        for value, count in zip(values, counts):
            print(f"  {int(value):>4}: {count:>12,} ({count / len(dataset):.2%})")

        accumulator_statistics(records, batch_size)

        print("\nFirst record")
        first = records[0]

        print(f"  Score:     {first['score']}")
        print(f"  Result:    {first['result']}")
        print(f"  Ply:       {first['ply']}")
        print(f"  NNUE eval: {first['nnue_eval']}")
        print(f"  First 16 accumulator values:")
        print(f"    {first['accumulator'][:16]}")


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a BTSNN001 chess dataset"
    )

    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8192,
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    inspect(args.dataset, args.batch_size)


if __name__ == "__main__":
    main()
