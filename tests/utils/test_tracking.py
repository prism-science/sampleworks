"""Tests for the file and code hashes recorded with trials and exports."""

import hashlib
from pathlib import Path

from sampleworks.utils.tracking import code_record, file_md5, source_md5


def test_file_md5_is_the_md5_of_the_bytes_and_follows_a_rewritten_file(tmp_path: Path) -> None:
    """A file that is replaced at the same path gets a new MD5."""
    structure = tmp_path / "structure.cif"
    structure.write_bytes(b"first")
    assert file_md5(structure) == hashlib.md5(b"first").hexdigest()

    structure.write_bytes(b"second, and longer")
    assert file_md5(structure) == hashlib.md5(b"second, and longer").hexdigest()


def test_code_record_describes_the_source_tree_that_is_running() -> None:
    """The source hash and the pixi.lock hash are MD5s, and the version is recorded."""
    record = code_record()

    assert set(record) == {
        "sampleworks_version",
        "sampleworks_commit",
        "source_md5",
        "pixi_lock_md5",
    }
    assert record["sampleworks_version"]
    assert record["source_md5"] == source_md5()
    assert len(record["source_md5"]) == len(record["pixi_lock_md5"]) == 32
