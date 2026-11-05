"""Shared utilities."""

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """Compute the content identity recorded by cache and checkpoint manifests."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
