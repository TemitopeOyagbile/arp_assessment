from __future__ import annotations

import hashlib
import os
import pathlib
from dataclasses import dataclass
from typing import Optional

import requests

CACHE_DIR = pathlib.Path(os.getenv("APP_CACHE_DIR", ".cache")).resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ResolvedPath:
    uri: str
    local_path: pathlib.Path
    from_cache: bool


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def resolve_uri(project_root: pathlib.Path, uri: str) -> pathlib.Path:
    """
    Supported schemes:
      - local://relative/path  -> project_root / relative/path
      - http(s)://...          -> downloaded into CACHE_DIR
    """
    if uri.startswith("local://"):
        rel = uri.replace("local://", "", 1).lstrip("/")
        return (project_root / rel).resolve()

    if uri.startswith("http://") or uri.startswith("https://"):
        # store by hash to avoid collisions and allow cache reuse
        ext = pathlib.Path(uri.split("?")[0]).suffix or ".bin"
        return (CACHE_DIR / f"{_sha1(uri)}{ext}").resolve()

    raise ValueError(f"Unsupported uri scheme: {uri}")


def fetch_to_cache(project_root: pathlib.Path, uri: str, timeout_sec: int = 60) -> ResolvedPath:
    """
    For local:// URIs, returns the local path.
    For http(s):// URIs, downloads to cache if not present.
    """
    target = resolve_uri(project_root, uri)
    if uri.startswith("local://"):
        if not target.exists():
            raise FileNotFoundError(f"Missing local artifact: {target}")
        return ResolvedPath(uri=uri, local_path=target, from_cache=True)

    if target.exists() and target.stat().st_size > 0:
        return ResolvedPath(uri=uri, local_path=target, from_cache=True)

    target.parent.mkdir(parents=True, exist_ok=True)

    with requests.get(uri, stream=True, timeout=timeout_sec) as r:
        r.raise_for_status()
        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        tmp.replace(target)

    return ResolvedPath(uri=uri, local_path=target, from_cache=False)
