"""Recursive scanner with system-file filtering and deterministic ordering."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from .config import (
    IGNORED_DIR_NAMES,
    HTML_EXTENSIONS,
    OFFICE_EXTENSIONS,
    PDF_EXTENSIONS,
    TEXT_EXTENSIONS,
)
from .models import ScanRecord
from .util import from_long_path, normalize_relative_path, sha256_of_file, to_long_path


def _is_ignored_name(name: str) -> bool:
    """Return True for system / temporary artifacts that must be skipped."""
    if name in IGNORED_DIR_NAMES:
        return True
    # AppleDouble resource forks, .DS_Store, hidden dot-files, Office locks.
    if name.startswith("._"):
        return True
    if name == ".DS_Store":
        return True
    if name.startswith(".") or name.startswith("~$") or name.endswith("~"):
        return True
    return False


def _classify(ext: str) -> str:
    ext = ext.lower()
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in HTML_EXTENSIONS:
        return "html"
    if ext in TEXT_EXTENSIONS:
        return ext  # txt / csv / json
    if ext in OFFICE_EXTENSIONS:
        return ext  # docx / xlsx
    return "unknown"


def resolve_content_root(source_dir: str | Path) -> str:
    """Descend through nested single-directory wrappers to the real content root.

    Some archives wrap content in a purely additive single sub-directory
    (e.g. ``<root>/Diet Nutrition and Obesity Produts 2/``) alongside only
    system artifacts. If a directory holds no regular files (only directories)
    and exactly one such directory, we descend for stable relative paths.
    """
    current = to_long_path(str(source_dir))
    for _ in range(8):
        entries = _real_entries(current)
        sub_dirs = [d for d, is_dir in entries if is_dir]
        files = [f for f, is_dir in entries if not is_dir]
        if files or len(sub_dirs) != 1:
            break
        current = to_long_path(os.path.join(from_long_path(current), sub_dirs[0]))
    return from_long_path(current)


def _real_entries(long_dir: str) -> list[tuple[str, bool]]:
    """Return (name, is_dir) for non-ignored entries under *long_dir*."""
    result: list[tuple[str, bool]] = []
    try:
        with os.scandir(long_dir) as it:
            for entry in it:
                if _is_ignored_name(entry.name):
                    continue
                try:
                    result.append((entry.name, entry.is_dir(follow_symlinks=True)))
                except OSError:
                    # Unreadable placeholder; treat as file and let parse fail.
                    result.append((entry.name, False))
    except OSError:
        result = []
    return result


def scan_directory(source_root: str | Path) -> list[ScanRecord]:
    """Recursively scan *source_root* and return deterministic ScanRecords.

    Order is lexicographic by relative POSIX path, giving a deterministic scan
    order (and therefore deterministic duplicate attribution).
    """
    content_root = resolve_content_root(source_root)
    content_root_long = to_long_path(content_root)
    records: list[ScanRecord] = []

    for root_long, dirs, _files in os.walk(content_root_long, topdown=True):
        root = from_long_path(root_long)
        try:
            raw_dirs = sorted(d for d in os.listdir(to_long_path(root)) if _is_dir(to_long_path(os.path.join(root, d))) and not _is_ignored_name(d))
        except OSError:
            raw_dirs = []
        dirs[:] = raw_dirs  # replace walk's list: pruned + sorted
        del _files

        relative_root = normalize_relative_path(root, content_root)
        relative_root = "" if relative_root == "." else relative_root

        for name in _sorted_regular_files(root):
            abs_path = os.path.join(root, name)
            long_path = to_long_path(abs_path)
            rel_path = f"{relative_root}/{name}" if relative_root else name

            ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
            file_type = _classify(ext)

            try:
                st = os.stat(long_path)
                size = st.st_size
                mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
            except OSError:
                # Cannot stat -> record it so it surfaces as a failure later.
                size = 0
                mtime = datetime.fromtimestamp(0, tz=timezone.utc)

            records.append(
                ScanRecord(
                    relative_path=rel_path,
                    abs_path=abs_path,
                    long_path=long_path,
                    filename=name,
                    file_type=file_type,
                    file_size_bytes=size,
                    modified_at=mtime,
                    sha256="",
                )
            )

    records.sort(key=lambda r: r.relative_path)
    return records


def _is_dir(long_path: str) -> bool:
    try:
        return os.path.isdir(long_path)
    except OSError:
        return False


def _sorted_regular_files(long_dir: str) -> list[str]:
    """Sorted names of regular (non-ignored, non-directory) files."""
    names = []
    try:
        with os.scandir(long_dir) as it:
            for entry in it:
                if _is_ignored_name(entry.name):
                    continue
                try:
                    if entry.is_file(follow_symlinks=True):
                        names.append(entry.name)
                except OSError:
                    names.append(entry.name)
    except OSError:
        pass
    return sorted(names)