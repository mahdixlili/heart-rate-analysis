"""Adaptive data loader with RGB/YUV detection and flexible parsing."""

import re
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Literal

LoadMode = Literal["full", "partial", "chunked"]

@dataclass
class SignalData:
    timestamps: np.ndarray
    channels: dict[str, np.ndarray]   # e.g. {'R','G','B'} or {'Y','U','V'}
    color_space: str                   # 'RGB' or 'YUV'
    fps: float
    filename: str
    crop_size: Optional[int] = None
    only_last: bool = False
    meta: dict = field(default_factory=dict)


def _detect_color_space(filename: str) -> str:
    name = Path(filename).name.upper()
    return "YUV" if name.startswith("YUV") else "RGB"


def _detect_fps(filename: str) -> float:
    m = re.search(r"(\d+)fps", Path(filename).name, re.I)
    return float(m.group(1)) if m else 30.0


def _detect_crop(filename: str) -> Optional[int]:
    m = re.search(r"crop(\d+)", Path(filename).name, re.I)
    return int(m.group(1)) if m else None


def _standardize_columns(df: pd.DataFrame, color_space: str) -> pd.DataFrame:
    """Normalize column names to [timestamp, C1, C2, C3]."""
    df.columns = [c.strip().lower() for c in df.columns]

    # timestamp aliases
    for alias in ("time", "t", "ts", "timestamp", "frame"):
        if alias in df.columns:
            df = df.rename(columns={alias: "timestamp"})
            break
    else:
        if "timestamp" not in df.columns:
            df.insert(0, "timestamp", np.arange(len(df)) / _detect_fps(""))

    if color_space == "RGB":
        mapping = {}
        for src, dst in [
            ("r", "R"), ("g", "G"), ("b", "B"),
            ("red", "R"), ("green", "G"), ("blue", "B"),
            ("ch0", "R"), ("ch1", "G"), ("ch2", "B")
        ]:
            if src in df.columns:
                mapping[src] = dst

        df = df.rename(columns=mapping)
        expected = ["R", "G", "B"]

    else:
        mapping = {}
        for src, dst in [
            ("y", "Y"), ("u", "U"), ("v", "V"),
            ("ch0", "Y"), ("ch1", "U"), ("ch2", "V")
        ]:
            if src in df.columns:
                mapping[src] = dst

        df = df.rename(columns=mapping)
        expected = ["Y", "U", "V"]

    # fallback: assign positionally if expected columns missing
    present = [c for c in expected if c in df.columns]
    if len(present) < 3:
        numeric = [c for c in df.columns if c != "timestamp"]
        for i, ch in enumerate(expected):
            if ch not in df.columns and i < len(numeric):
                df = df.rename(columns={numeric[i]: ch})

    return df


def load_file(
    filepath: str | Path,
    mode: LoadMode = "full",
    partial_rows: int = 900,
    chunk_size: int = 300,
) -> SignalData:
    filepath = Path(filepath)
    color_space = _detect_color_space(filepath.name)
    nominal_fps = _detect_fps(filepath.name)
    crop = _detect_crop(filepath.name)
    only_last = "only-last" in filepath.name.lower()

    # --- Try multiple separators / header styles ---
    df = None
    print("FILE EXISTS:", filepath.exists())
    print("ABS PATH:", filepath.resolve())
    # read raw text
    text = filepath.read_text(encoding="utf-8")

    # remove brackets if present
    lines = []
    for line in text.splitlines():
        line = line.strip()

        if line in ("[", "]"):
            continue

        line = line.rstrip(",")

        if line:
            lines.append(line)

    from io import StringIO

    clean_csv = "\n".join(lines)

    df = pd.read_csv(
        StringIO(clean_csv),
        header=None
    )

    print(df.head())
    print(df.shape)

    if df is None or df.shape[1] < 2:
        raise ValueError(f"Cannot parse {filepath}")

    df = df.dropna(how="all").reset_index(drop=True)

    if df.shape[1] == 5:
        if color_space == "RGB":
            df.columns = ["R", "G", "B", "A", "timestamp"]
        else:
            df.columns = ["Y", "U", "V", "A", "timestamp"]

    elif df.shape[1] == 4:
        if color_space == "RGB":
            df.columns = ["R", "G", "B", "timestamp"]
        else:
            df.columns = ["Y", "U", "V", "timestamp"]

    # partial / chunked loading
    if mode == "partial":
        df = df.iloc[:partial_rows]
    elif mode == "chunked":
        df = df.iloc[:chunk_size]   # caller iterates externally

    # handle NaN
    df = df.ffill().bfill().dropna()



    df = _standardize_columns(df, color_space)

    channels_keys = ["R", "G", "B"] if color_space == "RGB" else ["Y", "U", "V"]
    channels = {
        k: df[k].to_numpy(dtype=np.float64).copy()
        for k in channels_keys if k in df.columns
    }

    timestamps = df["timestamp"].to_numpy(dtype=np.float64)
    timestamps = timestamps - timestamps[0]

    # compute actual fps from timestamps
    diffs = np.diff(timestamps)
    positive_diffs = diffs[diffs > 0]

    if len(positive_diffs):
        fps = 1.0 / np.median(positive_diffs)
    else:
        fps = nominal_fps

    return SignalData(
        timestamps=timestamps,
        channels=channels,
        color_space=color_space,
        fps=fps,
        filename=filepath.name,
        crop_size=crop,
        only_last=only_last,
        meta={"path": str(filepath), "nominal_fps": nominal_fps, "rows": len(df)},
    )
