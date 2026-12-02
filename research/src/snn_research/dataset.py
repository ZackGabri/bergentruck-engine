
import struct
from pathlib import Path

import numpy as np


MAGIC = b"BTSNN001"
VERSION = 1
INPUT_DIM = 2048

HEADER = struct.Struct("<8sIIQ")
HEADER_SIZE = HEADER.size

# Must match the Rust exporter record layout exactly:
# accumulator: [i16; 2048]
# score:       i16
# result:      i16
# ply:         u16
# reserved:    i16
# nnue_eval:   i32
RECORD_DTYPE = np.dtype(
    [
        ("accumulator", "<i2", (INPUT_DIM,)),
        ("score", "<i2"),
        ("result", "<i2"),
        ("ply", "<u2"),
        ("reserved", "<i2"),
        ("nnue_eval", "<i4"),
    ],
    align=False,
)

RECORD_SIZE = RECORD_DTYPE.itemsize


class SNNFile:
    """Memory-mapped reader for a BTSNN001 dataset."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

        with self.path.open("rb") as f:
            raw_header = f.read(HEADER_SIZE)

        if len(raw_header) != HEADER_SIZE:
            raise ValueError("Incomplete SNN header")

        magic, version, input_dim, count = HEADER.unpack(raw_header)

        if magic != MAGIC:
            raise ValueError(f"Invalid SNN magic: {magic!r}")

        if version != VERSION:
            raise ValueError(f"Unsupported SNN version: {version}")

        if input_dim != INPUT_DIM:
            raise ValueError(
                f"Expected input dimension {INPUT_DIM}, got {input_dim}"
            )

        expected_size = HEADER_SIZE + count * RECORD_SIZE
        actual_size = self.path.stat().st_size

        if actual_size != expected_size:
            raise ValueError(
                f"File size mismatch: expected {expected_size:,} bytes, "
                f"got {actual_size:,} bytes"
            )

        self.count = count
        self.input_dim = input_dim

        self.records = np.memmap(
            self.path,
            dtype=RECORD_DTYPE,
            mode="r",
            offset=HEADER_SIZE,
            shape=(count,),
        )

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index):
        return self.records[index]

    def close(self):
        mmap = getattr(self.records, "_mmap", None)

        if mmap is not None:
            mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
