"""Tests for MSAManager and the MSA cache helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from sampleworks.utils import msa as msa_module
from sampleworks.utils.guidance_constants import StructurePredictor
from sampleworks.utils.msa import _compute_msa, MSAManager


# ============================================================================
# _hash_arguments (test 5)
# ============================================================================


def test_hash_arguments_is_deterministic_and_input_sensitive():
    data = {"A": "MKTAY", "B": "GGGAA"}
    base = MSAManager._hash_arguments(data, "greedy")

    assert base == MSAManager._hash_arguments({"A": "MKTAY", "B": "GGGAA"}, "greedy")

    # Different sequence -> different hash.
    assert base != MSAManager._hash_arguments({"A": "MKTAY", "B": "GGGAC"}, "greedy")
    # Different pairing strategy -> different hash.
    assert base != MSAManager._hash_arguments(data, "complete")
    # Different value order -> different hash (hash is over tuple(values)).
    assert base != MSAManager._hash_arguments({"B": "GGGAA", "A": "MKTAY"}, "greedy")


# ============================================================================
# __init__ cache directory handling (test 4)
# ============================================================================


def test_cache_dir_explicit_is_used(tmp_path: Path):
    manager = MSAManager(msa_cache_dir=tmp_path)

    assert manager.msa_dir == tmp_path
    assert manager.msa_dir.exists()


def test_cache_dir_explicit_string_converted_to_path(tmp_path: Path):
    manager = MSAManager(msa_cache_dir=str(tmp_path))

    assert isinstance(manager.msa_dir, Path)
    assert manager.msa_dir == tmp_path


def test_cache_dir_explicit_is_created_when_missing(tmp_path: Path):
    cache_dir = tmp_path / "nested" / "msa"

    manager = MSAManager(msa_cache_dir=cache_dir)

    assert manager.msa_dir == cache_dir
    assert cache_dir.is_dir()


@pytest.mark.parametrize("env_value", [None, "", "  "], ids=["unset", "empty", "blank"])
def test_cache_dir_default_created_under_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_value: str | None
):
    # Redirect Path.home() so we don't pollute the real home directory.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    if env_value is None:
        monkeypatch.delenv(msa_module.MSA_CACHE_DIR_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(msa_module.MSA_CACHE_DIR_ENV_VAR, env_value)

    manager = MSAManager(msa_cache_dir=None)

    expected = tmp_path / ".sampleworks" / "msa"
    assert manager.msa_dir == expected
    assert expected.exists()


def test_cache_dir_from_environment_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_dir = tmp_path / "shared" / "msa"
    monkeypatch.setenv(msa_module.MSA_CACHE_DIR_ENV_VAR, str(cache_dir))

    manager = MSAManager()

    assert manager.msa_dir == cache_dir
    assert cache_dir.is_dir()


def test_cache_dir_environment_variable_expands_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(msa_module.MSA_CACHE_DIR_ENV_VAR, "~/msa-cache")

    manager = MSAManager()

    assert manager.msa_dir == tmp_path / "msa-cache"
    assert manager.msa_dir.is_dir()


def test_cache_dir_explicit_overrides_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(msa_module.MSA_CACHE_DIR_ENV_VAR, str(tmp_path / "from_env"))

    manager = MSAManager(msa_cache_dir=tmp_path / "explicit")

    assert manager.msa_dir == tmp_path / "explicit"
    assert not (tmp_path / "from_env").exists()


# ============================================================================
# get_msa -> _compute_msa wiring (test 1)
# ============================================================================


def _write_valid_cache_files(msa_dir: Path, hash_key: str, sequences: list[str]) -> None:
    """Write a matching csv/a3m pair so _validate_msa_cache_contents passes."""
    csv_lines = ["key,sequence"] + [f"-1,{s}" for s in sequences]
    (msa_dir / f"{hash_key}_0.csv").write_text("\n".join(csv_lines))

    a3m_lines = []
    for i, s in enumerate(sequences):
        a3m_lines.append(f">{hash_key}_0_{i}")
        a3m_lines.append(s)
    (msa_dir / f"{hash_key}_0.a3m").write_text("\n".join(a3m_lines) + "\n")


def test_get_msa_calls_compute_when_cache_missing_and_skips_when_present(tmp_path: Path):
    manager = MSAManager(msa_cache_dir=tmp_path)
    data = {"A": "MKTAY"}
    pairing = "greedy"
    hash_key = MSAManager._hash_arguments(data, pairing)

    def fake_compute(data_arg, target_id, msa_dir, *args, **kwargs):
        _write_valid_cache_files(msa_dir, target_id, ["MKTAY", "MKTAC"])
        return {name: msa_dir / f"{target_id}_0.csv" for name in data_arg}

    with patch.object(msa_module, "_compute_msa", side_effect=fake_compute) as mock_compute:
        result = manager.get_msa(data, pairing, structure_predictor=StructurePredictor.BOLTZ_2)

        assert mock_compute.call_count == 1
        # First positional arg is data, second is the hash used as target_id.
        call_args = mock_compute.call_args
        assert call_args.args[0] == data
        assert call_args.args[1] == hash_key
        assert call_args.args[2] == tmp_path

        assert result == {"A": tmp_path / f"{hash_key}_0.csv"}
        assert manager._api_calls == 1
        assert manager._cache_hits == 0

        # Second call should hit the cache and not invoke compute again.
        mock_compute.reset_mock()
        manager.get_msa(data, pairing, structure_predictor=StructurePredictor.BOLTZ_2)
        mock_compute.assert_not_called()
        assert manager._cache_hits == 1


# ============================================================================
# _compute_msa argument forwarding to run_mmseqs2 (test 2)
# ============================================================================


def test_compute_msa_calls_run_mmseqs2_with_correct_arguments(tmp_path: Path):
    data = {"A": "AAA", "B": "BBB"}
    target_id = "tgt"
    fake_return = [">q\nAAA\n", ">q\nBBB\n"]

    with patch.object(msa_module, "run_mmseqs2", return_value=fake_return) as mock_run:
        _compute_msa(
            data=data,
            target_id=target_id,
            msa_dir=tmp_path,
            msa_server_url="https://example.org/api",
            msa_pairing_strategy="greedy",
            api_key_header="X-Custom-Key",
            api_key_value="secret",
        )

    # With len(data) == 2, both the paired and unpaired branches should fire.
    assert mock_run.call_count == 2

    paired_call, unpaired_call = mock_run.call_args_list

    # Paired call.
    assert paired_call.args[0] == ["AAA", "BBB"]
    assert paired_call.args[1] == str(tmp_path / f"{target_id}_paired_tmp")
    assert paired_call.kwargs["use_pairing"] is True
    assert paired_call.kwargs["use_env"] is True
    assert paired_call.kwargs["host_url"] == "https://example.org/api"
    assert paired_call.kwargs["pairing_strategy"] == "greedy"
    assert paired_call.kwargs["auth_headers"] == {
        "Content-Type": "application/json",
        "X-Custom-Key": "secret",
    }

    # Unpaired call: should forward the same env/auth flags as the paired call.
    assert unpaired_call.args[0] == ["AAA", "BBB"]
    assert unpaired_call.args[1] == str(tmp_path / f"{target_id}_unpaired_tmp")
    assert unpaired_call.kwargs["use_pairing"] is False
    assert unpaired_call.kwargs["use_env"] is True
    assert unpaired_call.kwargs["host_url"] == "https://example.org/api"
    assert unpaired_call.kwargs["pairing_strategy"] == "greedy"
    assert unpaired_call.kwargs["auth_headers"] == {
        "Content-Type": "application/json",
        "X-Custom-Key": "secret",
    }


# ============================================================================
# _compute_msa file output consistency (test 3)
# ============================================================================


def test_compute_msa_writes_matching_csv_and_a3m(tmp_path: Path):
    data = {"chainA": "MKTAY"}
    target_id = "thehash"
    # FASTA-style: alternating header / sequence lines. _compute_msa parses [1::2].
    fake_return = [">query\nMKTAY\n>hit1\nMKTAC\n>hit2\nMKTAG\n"]

    with patch.object(msa_module, "run_mmseqs2", return_value=fake_return):
        _compute_msa(
            data=data,
            target_id=target_id,
            msa_dir=tmp_path,
            msa_server_url="https://example.org/api",
            msa_pairing_strategy="greedy",
        )

    csv_path = tmp_path / f"{target_id}_0.csv"
    a3m_path = tmp_path / f"{target_id}_0.a3m"
    assert csv_path.exists()
    assert a3m_path.exists()

    csv_lines = csv_path.read_text().splitlines()
    assert csv_lines[0] == "key,sequence"
    csv_sequences = [line.split(",", 1)[1] for line in csv_lines[1:]]

    a3m_lines = a3m_path.read_text().splitlines()
    a3m_sequences = [line for i, line in enumerate(a3m_lines) if i % 2 == 1]

    assert csv_sequences == a3m_sequences == ["MKTAY", "MKTAC", "MKTAG"]


# ============================================================================
# get_msa Protenix path: ColabFold search written in Protenix's MSA layout
# ============================================================================

# Two chains as ColabFold returns them: each database chunk of an unpaired MSA opens with
# the query, and paired MSAs are row-aligned across chains (row 0 is the query).
_PROTENIX_DATA = {0: "MKTAY", 1: "GGGAA"}
_UNPAIRED_A3MS = [
    ">101\nMKTAY\n>UniRef100_A\t50\nMKTAC\n>101\nMKTAY\n>env_hit_1\nMKSAY\n",
    ">102\nGGGAA\n>UniRef100_B\t40\nGGGAC\n>102\nGGGAA\n",
]
_PAIRED_A3MS = [
    ">101\nMKTAY\n>UniRef100_P1\nMRTAY\n>UniRef100_P2\nMKTGY\n",
    ">102\nGGGAA\n>UniRef100_Q1\nGAGAA\n>UniRef100_Q2\n-----\n",
]


def _fake_colabfold_search(sequences, prefix, *, use_pairing, host_url, **kwargs):
    """Stand in for the ColabFold network call with fixed, ColabFold-shaped A3M output."""
    _fake_colabfold_search.host_urls.append(host_url)
    a3ms = _PAIRED_A3MS if use_pairing else _UNPAIRED_A3MS
    a3m_by_query = dict(zip(_PROTENIX_DATA.values(), a3ms))
    return [a3m_by_query[sequence] for sequence in sequences]


def _read_records(path: Path) -> list[tuple[str, str]]:
    """Return the ``(header, sequence)`` records of an A3M file."""
    lines = path.read_text().splitlines()
    return list(zip((line[1:] for line in lines[0::2]), lines[1::2]))


def _get_protenix_msa(tmp_path: Path) -> tuple[MSAManager, dict[str | int, Path]]:
    """Fetch the two-chain Protenix MSAs through ``MSAManager`` with the server faked."""
    _fake_colabfold_search.host_urls = []
    manager = MSAManager(msa_cache_dir=tmp_path)
    with patch.object(msa_module, "run_mmseqs2", side_effect=_fake_colabfold_search):
        msa_dirs = manager.get_msa(
            _PROTENIX_DATA, "greedy", structure_predictor=StructurePredictor.PROTENIX
        )
    return manager, msa_dirs


def test_get_msa_protenix_queries_the_configured_colabfold_server(tmp_path: Path):
    manager, msa_dirs = _get_protenix_msa(tmp_path)

    assert _fake_colabfold_search.host_urls == ["https://api.colabfold.com"] * 2
    hash_key = MSAManager._hash_arguments(_PROTENIX_DATA, "greedy")
    assert msa_dirs == {key: tmp_path / "protenix" / hash_key / str(key) for key in _PROTENIX_DATA}
    assert manager._api_calls == 1


def test_get_msa_protenix_writes_query_first_unpaired_msa(tmp_path: Path):
    _, msa_dirs = _get_protenix_msa(tmp_path)

    assert _read_records(msa_dirs[0] / "non_pairing.a3m") == [
        ("query", "MKTAY"),
        ("UniRef100_A\t50", "MKTAC"),
        ("env_hit_1", "MKSAY"),
    ]
    assert _read_records(msa_dirs[1] / "non_pairing.a3m") == [
        ("query", "GGGAA"),
        ("UniRef100_B\t40", "GGGAC"),
    ]


def test_get_msa_protenix_labels_paired_rows_so_protenix_pairs_them_by_row(tmp_path: Path):
    """Protenix pairs chains by the species id after the last ``_`` of a
    ``UniRef100_<id>_<species>/`` header; labelling each paired hit with its ColabFold row
    keeps that row aligned across chains. All-gap rows carry no information and are dropped.
    """
    _, msa_dirs = _get_protenix_msa(tmp_path)

    chain_a = _read_records(msa_dirs[0] / "pairing.a3m")
    chain_b = _read_records(msa_dirs[1] / "pairing.a3m")
    assert chain_a == [
        ("query", "MKTAY"),
        ("UniRef100_paired_1/ UniRef100_P1", "MRTAY"),
        ("UniRef100_paired_2/ UniRef100_P2", "MKTGY"),
    ]
    assert chain_b == [
        ("query", "GGGAA"),
        ("UniRef100_paired_1/ UniRef100_Q1", "GAGAA"),
    ]


def test_get_msa_protenix_single_chain_pairing_msa_holds_only_the_query(tmp_path: Path):
    manager = MSAManager(msa_cache_dir=tmp_path)
    data = {0: "MKTAY"}
    _fake_colabfold_search.host_urls = []
    with patch.object(msa_module, "run_mmseqs2", side_effect=_fake_colabfold_search):
        msa_dirs = manager.get_msa(data, "greedy", structure_predictor=StructurePredictor.PROTENIX)

    # A single chain has nothing to pair with, so only the unpaired search runs.
    assert len(_fake_colabfold_search.host_urls) == 1
    assert _read_records(msa_dirs[0] / "pairing.a3m") == [("query", "MKTAY")]


def test_get_msa_protenix_warm_cache_skips_the_server(tmp_path: Path):
    manager, first_dirs = _get_protenix_msa(tmp_path)

    with patch.object(msa_module, "run_mmseqs2", side_effect=_fake_colabfold_search) as search:
        second_dirs = manager.get_msa(
            _PROTENIX_DATA, "greedy", structure_predictor=StructurePredictor.PROTENIX
        )

    search.assert_not_called()
    assert second_dirs == first_dirs
    assert manager._api_calls == 1
    assert manager._cache_hits == 1


def test_get_msa_protenix_output_pairs_rows_under_protenix_parser(tmp_path: Path):
    """Read the written MSAs with Protenix's own A3M parser and species rule."""
    msa_utils = pytest.importorskip("protenix.data.msa_utils")
    _, msa_dirs = _get_protenix_msa(tmp_path)
    species_of = msa_utils.get_identifier_func("uniref100")

    def species_by_sequence(msa_dir: Path) -> dict[str, str]:
        sequences, descriptions = msa_utils.parse_a3m(str(msa_dir / "pairing.a3m"), -1)
        return {seq: species_of(desc).species_id for seq, desc in zip(sequences, descriptions)}

    assert species_by_sequence(msa_dirs[0]) == {"MKTAY": "", "MRTAY": "1", "MKTGY": "2"}
    assert species_by_sequence(msa_dirs[1]) == {"GGGAA": "", "GAGAA": "1"}
