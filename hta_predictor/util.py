"""Shared helpers: extended-length paths, hashing, path normalization, IDs.

All bytes I/O against the filesystem goes through :func:`to_long_path`, so the
pipeline is immune to the Windows 260-char MAX_PATH limit (some NICE files sit
at paths > 260 characters).
"""

from __future__ import annotations

import hashlib
import os

_DOUBLE_SLASH_PREFIX = "\\\\?\\"


def is_windows() -> bool:
    return os.name == "nt"


def to_long_path(path: str) -> str:
    """Return an absolute, extended-length (``\\\\?\\``) path on Windows.

    On non-Windows platforms the OS-native absolutised path is returned
    unchanged. Windows drive-relative extended paths (``\\\\?\\C:``) are
    normalised first.
    """
    if not is_windows():
        return os.path.abspath(path)
    abs_path = os.path.abspath(path)
    if abs_path.startswith(_DOUBLE_SLASH_PREFIX):
        return abs_path
    # \\?\UNC\host\share for UNC input to stay valid when extended.
    if abs_path.startswith("\\\\"):
        return _DOUBLE_SLASH_PREFIX + "UNC\\" + abs_path[2:]
    return _DOUBLE_SLASH_PREFIX + abs_path


def from_long_path(path: str) -> str:
    """Strip the extended-length prefix back to a normal absolute path."""
    if path.startswith(_DOUBLE_SLASH_PREFIX):
        if path.startswith(_DOUBLE_SLASH_PREFIX + "UNC\\"):
            return "\\\\" + path[len(_DOUBLE_SLASH_PREFIX) + 4 :]
        return path[len(_DOUBLE_SLASH_PREFIX) :]
    return path


def sha256_of_file(long_path: str, chunk_size: int = 1 << 16) -> str:
    """Hex SHA-256 digest of a file, streaming from an extended path."""
    digest = hashlib.sha256()
    with open(long_path, "rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize_relative_path(absolute_path: str, source_root: str) -> str:
    """Convert an absolute path into a POSIX relative path under *source_root*.

    *absolute_path* and *source_root* must be logical (unprefixed) absolute
    paths. The result uses ``/`` separators and is used verbatim to derive
    stable document IDs.
    """
    rel = os.path.relpath(os.path.abspath(absolute_path), os.path.abspath(source_root))
    return rel.replace(os.sep, "/")


def make_document_id(relative_path: str, sha256_hex: str) -> str:
    """Deterministic document id.

    ``SHA256(relative_path + ":" + file_sha256)`` where *relative_path* is a
    normalized POSIX path. Never client-dependent; absolute paths are never
    hashed.
    """
    material = f"{relative_path}:{sha256_hex}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()