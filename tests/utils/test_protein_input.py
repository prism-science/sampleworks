"""Tests for the grid-search ``proteins.csv`` reader."""

from pathlib import Path

import pytest
from sampleworks.eval.occupancy_utils import occupancy_to_str
from sampleworks.utils.protein_input import ProteinInput


HEADER = "name,structure,density,resolution"


@pytest.fixture
def inputs_dir(tmp_path: Path) -> Path:
    """A directory holding the files a CSV row can point at."""
    (tmp_path / "s.cif").write_text("")
    (tmp_path / "d.ccp4").write_text("")
    (tmp_path / "x.mtz").write_text("")
    (tmp_path / "chains.fasta").write_text(">A\nACDEFGHIKLMNPQRSTVWY\n")
    return tmp_path


def write_csv(directory: Path, header: str, row: str) -> Path:
    path = directory / "proteins.csv"
    path.write_text(f"{header}\n{row}\n")
    return path


class TestSequenceColumn:
    def test_is_optional(self, inputs_dir):
        csv_path = write_csv(inputs_dir, HEADER, "1ABC,s.cif,d.ccp4,1.8")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.sequence is None

    def test_resolves_fasta_to_sequence_string(self, inputs_dir):
        csv_path = write_csv(inputs_dir, f"{HEADER},sequence", "1ABC,s.cif,d.ccp4,1.8,chains.fasta")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.sequence == "ACDEFGHIKLMNPQRSTVWY"

    def test_resolves_absolute_fasta_path(self, inputs_dir):
        absolute = inputs_dir / "chains.fasta"
        csv_path = write_csv(inputs_dir, f"{HEADER},sequence", f"1ABC,s.cif,d.ccp4,1.8,{absolute}")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.sequence == "ACDEFGHIKLMNPQRSTVWY"

    def test_an_empty_cell_means_no_sequence(self, inputs_dir):
        csv_path = write_csv(inputs_dir, f"{HEADER},sequence", "1ABC,s.cif,d.ccp4,1.8,")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.sequence is None

    def test_rejects_a_nonexistent_path_as_invalid_sequence(self, inputs_dir):
        csv_path = write_csv(inputs_dir, f"{HEADER},sequence", "1ABC,s.cif,d.ccp4,1.8,absent.fasta")

        with pytest.raises(ValueError, match="Invalid protein sequence"):
            ProteinInput.from_csv(csv_path)

    def test_reports_an_empty_name_before_checking_the_sequence(self, inputs_dir):
        """Report the missing required name before an invalid optional sequence."""
        csv_path = write_csv(inputs_dir, f"{HEADER},sequence", ",s.cif,d.ccp4,1.8,absent.fasta")

        with pytest.raises(ValueError, match="Protein name must not be empty"):
            ProteinInput.from_csv(csv_path)


class TestDepositCifColumn:
    def test_is_optional(self, inputs_dir):
        csv_path = write_csv(inputs_dir, HEADER, "1ABC,s.cif,d.ccp4,1.8")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.deposit_cif is None

    def test_resolves_against_the_csv_directory(self, inputs_dir):
        (inputs_dir / "deposit.cif").write_text("")
        csv_path = write_csv(
            inputs_dir, f"{HEADER},deposit_cif", "1ABC,s.cif,d.ccp4,1.8,deposit.cif"
        )

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.deposit_cif == inputs_dir / "deposit.cif"

    def test_rejects_a_missing_file(self, inputs_dir):
        csv_path = write_csv(
            inputs_dir, f"{HEADER},deposit_cif", "1ABC,s.cif,d.ccp4,1.8,absent.cif"
        )

        with pytest.raises(FileNotFoundError, match="Deposit CIF does not exist"):
            ProteinInput.from_csv(csv_path)


class TestAltlocOccupanciesColumn:
    def test_is_optional(self, inputs_dir):
        csv_path = write_csv(inputs_dir, HEADER, "1ABC,s.cif,d.ccp4,1.8")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.altloc_occupancies is None

    def test_an_empty_cell_means_no_occupancies(self, inputs_dir):
        csv_path = write_csv(inputs_dir, f"{HEADER},altloc_occupancies", "1ABC,s.cif,d.ccp4,1.8,")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.altloc_occupancies is None

    def test_is_read_whatever_the_protein_is_named(self, inputs_dir):
        occupancy_dict = {"A": 0.25, "B": 0.75}
        csv_path = write_csv(
            inputs_dir,
            f"{HEADER},altloc_occupancies",
            f"lysozyme,s.cif,d.ccp4,1.8,{occupancy_to_str(**occupancy_dict)}",
        )

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.altloc_occupancies == occupancy_dict

    def test_rejects_an_invalid_cell_naming_the_row(self, inputs_dir):
        csv_path = write_csv(
            inputs_dir, f"{HEADER},altloc_occupancies", "1ABC,s.cif,d.ccp4,1.8,A=0.5"
        )

        with pytest.raises(ValueError, match="Row 2: protein '1ABC'"):
            ProteinInput.from_csv(csv_path)


class TestLossOptionColumns:
    def test_density_columns_become_typed_loss_options(self, inputs_dir):
        csv_path = write_csv(inputs_dir, HEADER, "1ABC,s.cif,d.ccp4,1.8")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.loss_options == {"density": str(inputs_dir / "d.ccp4"), "resolution": 1.8}

    def test_a_structure_factor_row_needs_no_density_column(self, inputs_dir):
        csv_path = write_csv(
            inputs_dir, "name,structure,mtzfile,bulk_solvent", "1ABC,s.cif,x.mtz,combined"
        )

        (protein,) = ProteinInput.from_csv(csv_path)

        assert protein.loss_options == {
            "mtzfile": str(inputs_dir / "x.mtz"),
            "bulk_solvent": "combined",
        }

    def test_an_empty_cell_leaves_the_option_unset(self, inputs_dir):
        csv_path = write_csv(inputs_dir, "name,structure,mtzfile,resolution", "1ABC,s.cif,x.mtz,")

        (protein,) = ProteinInput.from_csv(csv_path)

        assert "resolution" not in protein.loss_options

    def test_rejects_a_column_that_is_no_loss_option(self, inputs_dir):
        csv_path = write_csv(inputs_dir, "name,structure,mtz_file", "1ABC,s.cif,x.mtz")

        with pytest.raises(ValueError, match=r"column\(s\) \['mtz_file'\]"):
            ProteinInput.from_csv(csv_path)

    def test_rejects_a_missing_data_file(self, inputs_dir):
        csv_path = write_csv(inputs_dir, "name,structure,mtzfile", "1ABC,s.cif,absent.mtz")

        with pytest.raises(FileNotFoundError, match="mtzfile file does not exist"):
            ProteinInput.from_csv(csv_path)

    def test_reports_the_row_of_an_unparseable_value(self, inputs_dir):
        csv_path = write_csv(inputs_dir, HEADER, "1ABC,s.cif,d.ccp4,high")

        with pytest.raises(ValueError, match="Row 2: invalid resolution 'high'"):
            ProteinInput.from_csv(csv_path)
