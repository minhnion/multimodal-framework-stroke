"""Reading the large gzip CSVs in chunks, and caching what was read."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

CHUNK_ROWS = 5_000_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_csv_filtered(
    path: Path,
    usecols: list,
    keep: Callable[[pd.DataFrame], pd.DataFrame],
    dtype: Optional[dict] = None,
    chunksize: int = CHUNK_ROWS,
) -> pd.DataFrame:
    """Stream a (gzip) CSV and keep only the rows `keep` returns from each chunk."""
    started = time.time()
    parts, n_rows = [], 0
    reader = pd.read_csv(path, usecols=usecols, dtype=dtype, chunksize=chunksize, low_memory=False)
    for chunk in reader:
        n_rows += len(chunk)
        kept = keep(chunk)
        if len(kept):
            parts.append(kept)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)
    log(f"read {Path(path).name}: {n_rows:,} rows, kept {len(out):,} ({time.time() - started:.0f}s)")
    return out


class Cache:
    """Pickle cache for slow extraction steps, keyed by a step name and its parameters."""

    def __init__(self, root: Optional[Path], enabled: bool = True):
        self.root = Path(root) if root else None
        self.enabled = enabled and self.root is not None
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str, params: dict) -> Path:
        key = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:10]
        return self.root / f"{name}-{key}.pkl"

    def get_or_build(self, name: str, params: dict, build: Callable[[], pd.DataFrame]) -> pd.DataFrame:
        if not self.enabled:
            return build()
        path = self._path(name, params)
        if path.exists():
            log(f"cache hit {path.name}")
            return pd.read_pickle(path)
        df = build()
        tmp = path.with_suffix(".tmp")
        df.to_pickle(tmp)
        tmp.replace(path)
        return df
