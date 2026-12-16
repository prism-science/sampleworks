import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from loguru import logger

from sampleworks.core.forward_models.xray.real_space_density_deps.qfit.volume import XMap
from sampleworks.utils.guidance_constants import Losses
from sampleworks.utils.tracking import file_md5, hash_id


@dataclass(frozen=True)
class Reference:
    """The data used to evaluate a guidance output with a metric.

    This is one row of the ``references`` table.

    Attributes
    ----------
    structure
        Reference structure, or ``None`` when the reference is experimental data alone.
    experiment_files
        Experimental data files, such as a map or structure factors.
    settings
        Options used to prepare the reference, such as a map's resolution. For a synthetic
        map, ``settings["occupancies"]`` maps each altloc label to its occupancy used in
        generating the map.
    """

    structure: Path | None
    experiment_files: Sequence[Path] = ()
    settings: Mapping[str, object] = field(default_factory=dict)

    @property
    def paths(self) -> list[Path]:
        """Every file of the reference."""
        return [*self.experiment_files, *([self.structure] if self.structure else [])]

    @property
    def reference_id(self) -> str:
        """ID of the reference: a hash of its file IDs and its settings."""
        return str(self.row["reference_id"])

    @property
    def row(self) -> dict[str, object]:
        """The reference as a row of the ``references`` table."""
        described = {
            "experiment_file_ids": sorted(file_md5(path) for path in self.experiment_files),
            "structure_file_id": file_md5(self.structure) if self.structure else None,
            "settings": dict(self.settings),
        }
        return {"reference_id": hash_id(*described.values()), **described}


@dataclass
class Trial:
    """One successful trial of a grid search, and the reference data it is evaluated against.

    The settings of the trial (model, scaler, ensemble size, ...) are read from
    ``results.json``. ``reference`` is read from the ``protein_name`` in ``references.csv``.
    Every analysis job uses it, so that a trial has the same ``reference_id`` in every export.
    """

    trial_id: str
    # ID of the refined CIF in the ``trial_outputs`` table.
    output_id: str
    protein: str
    protein_name: str
    model: str
    method: str | None
    scaler: str
    ensemble_size: int
    guidance_weight: float | None
    gd_steps: int | None
    trial_dir: Path
    refined_cif_path: Path
    # Model numbers of the ensemble members in the refined CIF.
    ensemble_members: tuple[int, ...]
    reference: Reference = field(default_factory=lambda: Reference(structure=None))
    # Comma-separated loss names the trial was guided with.
    loss_type: str = Losses.REAL_SPACE_DENSITY.value

    @property
    def reference_structure_path(self) -> Path | None:
        """The structure to compare the refined CIF with."""
        return self.reference.structure

    @property
    def experiment_files(self) -> list[Path]:
        """The experimental data files, such as a density map or an MTZ file."""
        return list(self.reference.experiment_files)

    @property
    def resolution(self) -> float | None:
        """The resolution of the map in Å."""
        return cast("float | None", self.reference.settings.get("resolution"))

    @property
    def altloc_occupancies(self) -> dict[str, float]:
        """The occupancies used to generate a synthetic map, by altloc label."""
        return cast("dict[str, float]", self.reference.settings.get("occupancies", {}))

    def to_row(self) -> dict[str, Any]:
        """Return the trial as the columns of a results CSV.

        Returns
        -------
        dict[str, Any]
            The fields of the trial, with ``reference_structure_path``, ``experiment_files``,
            ``resolution`` and ``altloc_occupancies`` in place of ``reference``.
            ``ensemble_members`` is left out.
        """
        left_out = ("reference", "ensemble_members")
        row = {name: value for name, value in self.__dict__.items() if name not in left_out}
        return row | {
            "reference_structure_path": self.reference_structure_path,
            "experiment_files": self.experiment_files,
            "resolution": self.resolution,
            "altloc_occupancies": self.altloc_occupancies,
        }


class TrialList(list[Trial]):
    def summarize(self):
        logger.info(f"Proteins: {set(trial.protein for trial in self)}")
        logger.info(f"Models: {set(trial.model for trial in self)}")
        logger.info(f"Scalers: {set(trial.scaler for trial in self)}")
        logger.info(f"Losses: {set(trial.loss_type for trial in self)}")


@dataclass
class ProteinConfig:
    """The selections to evaluate for a protein, by its RCSB ID."""

    protein: str
    selection: list[str]

    def __post_init__(self):
        self.selection = [s.strip() for s in self.selection if s is not None and s.strip()]
        if not self.selection:
            raise ValueError(f"No valid selection provided for protein {self.protein}")

    @classmethod
    def from_csv(cls, csv_path: Path) -> dict[str, "ProteinConfig"]:
        """Load protein configurations from a CSV file.

        Parameters
        ----------
        csv_path : Path
            CSV file with the columns ``protein`` and ``selection``. Several selections of
            one protein are separated by ``;``. Other columns are ignored.

        Returns
        -------
        dict[str, ProteinConfig]
            Dictionary mapping protein names to ProteinConfig objects.

        Raises
        ------
        FileNotFoundError
            If the CSV file does not exist.
        ValueError
            If the CSV file is missing a column, a row has an empty cell, or the file has
            no rows.
        """
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        protein_configs = {}
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            missing_columns = {"protein", "selection"} - set(reader.fieldnames or ())
            if missing_columns:
                raise ValueError(
                    f"CSV file missing required columns: {missing_columns}. "
                    f"Found columns: {reader.fieldnames}"
                )
            for row_num, row in enumerate(reader, start=2):  # start=2 because row 1 is header
                protein = (row["protein"] or "").strip()
                try:
                    if not protein:
                        raise ValueError("Required field 'protein' is empty")
                    config = cls(protein=protein, selection=str(row["selection"] or "").split(";"))
                except ValueError as e:
                    raise ValueError(f"Error processing row {row_num} in {csv_path}: {e}") from e
                if protein in protein_configs:
                    logger.warning(
                        f"Row {row_num}: Duplicate protein name '{protein}'. "
                        "Overwriting previous entry."
                    )
                protein_configs[protein] = config

        if not protein_configs:
            raise ValueError(f"No valid protein configurations found in {csv_path}")

        logger.info(f"Loaded {len(protein_configs)} protein configurations from {csv_path}")
        return protein_configs


def load_map(
    map_path: Path,
    resolution: float,
    canonical_unit_cell: bool = True,
    selection_coords: np.ndarray | None = None,
    padding: float = 0.0,
) -> XMap:
    """Load a density map, optionally cut down to the region around some coordinates.

    The evaluation scripts pass the map and the resolution of a trial's row in
    ``references.csv`` (a density map in ``Trial.experiment_files``, and ``Trial.resolution``).

    Parameters
    ----------
    map_path
        CCP4 or MRC map file.
    resolution
        Resolution of the map in Å.
    canonical_unit_cell
        Whether to reorder the map axes to the canonical unit cell.
    selection_coords
        Coordinates to extract the map around. The whole map is returned if unset.
    padding
        Margin in Å around ``selection_coords``.

    Returns
    -------
    XMap
        The map.
    """
    xmap = XMap.fromfile(str(map_path), resolution=resolution)
    if canonical_unit_cell:
        xmap = xmap.canonical_unit_cell()
    if selection_coords is not None:
        xmap = xmap.extract(selection_coords, padding=padding)
    return xmap
