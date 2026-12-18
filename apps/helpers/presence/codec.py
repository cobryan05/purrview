"""Binary encodings for presence heatmaps and paths.

The grid is fixed-size over *normalised* frame coordinates, so maps from cameras of any
resolution share one shape and sum without resampling. Cells are not square on a 4:3
camera; the browser stretches the grid over the reference frame, so that never shows.
"""

import base64
import zlib
from typing import Iterable, List, Sequence, Tuple

import numpy as np

GRID_W = 96
GRID_H = 54

HOURLY_BUCKET_S = 3600
DAILY_BUCKET_S = 86400

_POINT_DTYPE = np.dtype([("t", "<f4"), ("x", "<u2"), ("y", "<u2")])
_COORD_MAX = 65535


def empty_grid() -> np.ndarray:
    return np.zeros((GRID_H, GRID_W), dtype=np.float32)


def cell_index(x: float, y: float) -> Tuple[int, int]:
    """Row/column of the cell holding normalised point `(x, y)`; out-of-frame clamps to the edge."""
    col = min(GRID_W - 1, max(0, int(x * GRID_W)))
    row = min(GRID_H - 1, max(0, int(y * GRID_H)))
    return row, col


def encode_grid(grid: np.ndarray) -> bytes:
    return zlib.compress(np.ascontiguousarray(grid, dtype="<f4").tobytes(), 6)


def decode_grid(blob: bytes) -> np.ndarray:
    return np.frombuffer(zlib.decompress(blob), dtype="<f4").reshape(GRID_H, GRID_W).copy()


def encode_points(points: Iterable[Sequence[float]]) -> bytes:
    """Pack `(t_offset_s, x, y)` triples, x/y normalised 0–1."""
    rows = list(points)
    arr = np.zeros(len(rows), dtype=_POINT_DTYPE)
    for i, (t, x, y) in enumerate(rows):
        arr[i] = (t, round(min(1.0, max(0.0, x)) * _COORD_MAX), round(min(1.0, max(0.0, y)) * _COORD_MAX))
    return arr.tobytes()


def decode_points(blob: bytes) -> List[List[float]]:
    arr = np.frombuffer(blob, dtype=_POINT_DTYPE)
    return [
        [round(float(t), 2), round(float(x) / _COORD_MAX, 4), round(float(y) / _COORD_MAX, 4)]
        for t, x, y in arr.tolist()
    ]


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def unb64(text: str) -> bytes:
    return base64.b64decode(text)


def bucket_floor(epoch_s: float, bucket_s: int) -> float:
    return epoch_s - (epoch_s % bucket_s)
