"""Shared utilities."""

import os
from contextlib import suppress
from glob import glob


def read_text(path: str | os.PathLike[str], *, encoding: str | None = None) -> str:
    with open(path, encoding=encoding) as handle:
        return handle.read()


def write_text(path: str | os.PathLike[str], text: str, *, encoding: str | None = None) -> int:
    with open(path, "w", encoding=encoding) as handle:
        return handle.write(text)


def glob_paths(directory: str, pattern: str) -> list[str]:
    """Match paths relative to a literal directory, including hidden entries."""
    return [
        os.path.join(directory, name)
        for name in glob(pattern, root_dir=directory, include_hidden=True)
    ]


def unlink_if_exists(path: str) -> None:
    with suppress(FileNotFoundError):
        os.unlink(path)


def is_within_directory(path: str, directory: str) -> bool:
    """Check whether an absolute path is the directory or one of its descendants."""
    try:
        return os.path.normcase(os.path.commonpath((path, directory))) == os.path.normcase(
            directory
        )
    except ValueError:
        return False


def file_signature(path: str | os.PathLike[str]) -> list[int]:
    """Return the size and modification time of a local artifact."""
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns]


def matches_signature(path: str | os.PathLike[str], recorded: list[int] | None) -> bool:
    """Check a recorded signature when available, and open legacy manifests without one."""
    current = file_signature(path)
    return recorded is None or current == recorded
