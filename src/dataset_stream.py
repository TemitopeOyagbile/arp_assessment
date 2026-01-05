from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd

from .artifacts import fetch_to_cache


@dataclass(frozen=True)
class DatasetSource:
    name: str
    url: str
    format: str = "csv"
    description: str = ""


def load_sources(project_root: pathlib.Path, dataset_sources_path: pathlib.Path) -> Tuple[str, List[DatasetSource]]:
    payload = json.loads(dataset_sources_path.read_text(encoding="utf-8"))
    default_name = payload.get("default_name")
    sources = []
    for s in payload.get("sources", []):
        sources.append(
            DatasetSource(
                name=s["name"],
                url=s["url"],
                format=s.get("format", "csv"),
                description=s.get("description", ""),
            )
        )
    if default_name is None and sources:
        default_name = sources[0].name
    return default_name, sources


def _open_csv_stream(project_root: pathlib.Path, url: str, chunksize: int) -> Iterator[pd.DataFrame]:
    """
    Stream chunks from URL. If url is remote, we stream directly.
    If url is local:// we open local file.
    """
    if url.startswith("local://") or url.startswith("http://") or url.startswith("https://"):
        # For local:// we just resolve; for remote we allow pandas to fetch directly.
        if url.startswith("local://"):
            path = fetch_to_cache(project_root, url).local_path
            return pd.read_csv(path, chunksize=chunksize)
        return pd.read_csv(url, chunksize=chunksize)
    raise ValueError(f"Unsupported dataset url: {url}")


def reset_stream_state(state: Dict, key: str) -> None:
    state.pop(f"{key}_iter", None)
    state.pop(f"{key}_offset", None)


def next_stream_chunk(
    project_root: pathlib.Path,
    state: Dict,
    source: DatasetSource,
    chunksize: int,
    loop: bool = True,
) -> Tuple[pd.DataFrame, int]:
    """
    Returns (chunk_df, new_offset). Keeps an iterator in Streamlit session_state-like dict.
    """
    it_key = f"{source.name}_iter"
    off_key = f"{source.name}_offset"

    if it_key not in state:
        state[it_key] = _open_csv_stream(project_root, source.url, chunksize=chunksize)
        state[off_key] = 0

    try:
        df = next(state[it_key])
        state[off_key] = int(state[off_key]) + len(df)
        return df, int(state[off_key])
    except StopIteration:
        if not loop:
            # Return empty frame at EOF
            return pd.DataFrame(), int(state.get(off_key, 0))
        state[it_key] = _open_csv_stream(project_root, source.url, chunksize=chunksize)
        state[off_key] = 0
        df = next(state[it_key])
        state[off_key] = len(df)
        return df, int(state[off_key])
