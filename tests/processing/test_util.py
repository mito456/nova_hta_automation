"""Tests for hashing, document IDs, and path normalization."""

from __future__ import annotations

import hashlib
import os

from hta_predictor import util


def test_make_document_id_is_deterministic():
    rp = "NICE guidelines/sub/a.pdf"
    sha = "ab" * 32
    first = util.make_document_id(rp, sha)
    second = util.make_document_id(rp, sha)
    assert first == second
    assert len(first) == 64


def test_document_id_uses_relative_path_not_absolute():
    sha = "cd" * 32
    a = util.make_document_id("x/y.pdf", sha)
    b = util.make_document_id("x//y.pdf", sha)  # different rel path -> diff id
    assert a != b
    # same relative path, identical sha -> identical id regardless of cwd
    os.chdir(os.path.expanduser("~"))
    assert a == util.make_document_id("x/y.pdf", sha)


def test_document_id_changes_with_path_or_sha():
    sha1 = "11" * 32
    sha2 = "22" * 32
    assert util.make_document_id("a/b.pdf", sha1) != util.make_document_id("a/c.pdf", sha1)
    assert util.make_document_id("a/b.pdf", sha1) != util.make_document_id("a/b.pdf", sha2)


def test_sha256_of_file_matches_known_digest(tmp_path):
    f = tmp_path / "sample.bin"
    data = b"deterministic bytes for hashing"
    f.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert util.sha256_of_file(str(f)) == expected


def test_sha256_hex_helper():
    assert util.sha256_hex(b"abc") == hashlib.sha256(b"abc").hexdigest()


def test_normalize_relative_path_posix(tmp_path):
    root = tmp_path / "src"
    sub = tmp_path / "src" / "A" / "B"
    sub.mkdir(parents=True)
    rel = util.normalize_relative_path(str(sub / "file.pdf"), str(root))
    assert rel == "A/B/file.pdf"
    assert "/" in rel
    assert os.sep not in rel.replace("/", "")  # no native separator in result


def test_normalize_relative_path_root_is_dot(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    assert util.normalize_relative_path(str(root), str(root)) == "."


def test_to_long_path_roundtrip(tmp_path):
    p = str(tmp_path / "x.pdf")
    long_p = util.to_long_path(p)
    assert long_p.startswith("\\\\?\\") if util.is_windows() else True
    assert util.from_long_path(long_p) == os.path.abspath(p)


def test_to_long_path_existing(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("hi")
    # Asserts an extended path can actually be opened/stat'ed.
    assert util.sha256_of_file(util.to_long_path(str(f))) == hashlib.sha256(b"hi").hexdigest()