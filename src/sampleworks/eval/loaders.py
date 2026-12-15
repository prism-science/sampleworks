"""Load the trials of a run with the selections and references they are evaluated against.

The rscc, lddt and rmsd scripts compare each refined CIF with a reference. The loaders for
those scripts are defined here.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from loguru import logger

from sampleworks.eval.eval_dataclasses import ProteinConfig, Reference, Trial
from sampleworks.eval.export_utils import Selection
from sampleworks.eval.grid_search_eval_utils import (
    load_reference_conformers,
    protein_config_for,
    ReferenceConformers,
)


class SkippedMeasurement(NamedTuple):
    """A trial or selection that cannot be evaluated. It gets ``skipped`` rows in the export.

    Attributes
    ----------
    ids
        ``output_id``, ``selection_id`` and ``reference_id`` of the rows. ``selection_id``
        is ``None`` if the reference structure is missing. ``reference_id`` is ``None`` if
        any file of the reference is missing.
    altloc_ids
        Altloc IDs of the selection in the reference structure, or ``None`` if they are not
        known.
    reason
        Why it cannot be evaluated.
    """

    ids: dict[str, str | None]
    altloc_ids: list[str] | None
    reason: str


@dataclass
class TrialWithReferences:
    """A trial, with its selections and its reference.

    Attributes
    ----------
    trial
        The trial to evaluate.
    protein_config
        The protein configuration of the trial.
    selections
        The selections to evaluate. The keys are the selections as written in the protein
        configuration.
    reference_structure
        The structure to compare the refined CIF with.
    reference_id
        ID of the reference in the ``references`` table.
    """

    trial: Trial
    protein_config: ProteinConfig
    selections: dict[str, Selection]
    reference_structure: Path
    reference_id: str

    def ids(self, selection: str) -> dict[str, str | None]:
        """Return the ``output_id``, ``selection_id`` and ``reference_id`` for one selection."""
        return {
            "output_id": self.trial.output_id,
            "selection_id": self.selections[selection].selection_id,
            "reference_id": self.reference_id,
        }


@dataclass
class EvaluationTrials:
    """The trials of a run, split into those that can be evaluated and those that cannot.

    Attributes
    ----------
    trials
        The trials to evaluate.
    skipped
        The trials that cannot be evaluated because a reference file is missing.
    selections
        Every selection, for the ``selections`` table.
    references
        Every reference, for the ``references`` table.
    """

    trials: list[TrialWithReferences] = field(default_factory=list)
    skipped: list[SkippedMeasurement] = field(default_factory=list)
    selections: list[Selection] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)


def _skipped_selection(trial: Trial, selection: Selection, reason: str) -> SkippedMeasurement:
    """Skip one selection of a trial that has no ``reference_id``."""
    ids = {
        "output_id": trial.output_id,
        "selection_id": selection.selection_id,
        "reference_id": None,
    }
    return SkippedMeasurement(ids, list(selection.altloc_ids) or None, reason)


def load_evaluation_trials(
    all_trials: Sequence[Trial], protein_configs: Mapping[str, ProteinConfig]
) -> EvaluationTrials:
    """Find the selections and the reference of each trial.

    A trial is skipped if its reference structure or one of its experimental data files does
    not exist. An error is logged for each skipped trial.

    Parameters
    ----------
    all_trials
        The trials of the run.
    protein_configs
        Protein configurations by protein. A trial whose protein has none is left out.

    Returns
    -------
    EvaluationTrials
        The trials to evaluate and the skipped ones. A trial with no reference structure is
        skipped once. A trial with a missing experimental data file is skipped once per
        selection.
    """
    evaluation_trials = EvaluationTrials()
    selections: dict[tuple[Path, str], Selection] = {}
    for trial in all_trials:
        protein_config = protein_config_for(trial, protein_configs)
        if protein_config is None:
            continue
        reference_structure_path = trial.reference_structure_path
        if reference_structure_path is None or not reference_structure_path.exists():
            reason = f"no reference structure: {reference_structure_path}"
            logger.error(f"Skipping {trial.trial_dir}: {reason}")
            ids = {"output_id": trial.output_id, "selection_id": None, "reference_id": None}
            evaluation_trials.skipped.append(SkippedMeasurement(ids, None, reason))
            continue
        for selection in protein_config.selection:
            if (reference_structure_path, selection) not in selections:
                selections[(reference_structure_path, selection)] = Selection.of_structure(
                    reference_structure_path, selection
                )
        trial_selections = {
            selection: selections[(reference_structure_path, selection)]
            for selection in protein_config.selection
        }
        missing_files = [str(path) for path in trial.experiment_files if not path.exists()]
        # reference_id is a hash of the reference files, so all of them must exist.
        if missing_files:
            reason = f"experimental data file not found: {', '.join(missing_files)}"
            logger.error(f"Skipping {trial.trial_dir}: {reason}")
            evaluation_trials.skipped += [
                _skipped_selection(trial, selection, reason)
                for selection in trial_selections.values()
            ]
            continue
        evaluation_trials.trials.append(
            TrialWithReferences(
                trial,
                protein_config,
                trial_selections,
                reference_structure_path,
                trial.reference.reference_id,
            )
        )
        evaluation_trials.references.append(trial.reference)
    evaluation_trials.selections = list(selections.values())
    return evaluation_trials


class EvaluationSelection(NamedTuple):
    """One selection of one trial, with the reference conformers to compare it with.

    Attributes
    ----------
    trial
        The trial to evaluate.
    selection
        The selection, as written in the protein configuration.
    reference_conformers
        The conformers (altlocs or models) of the reference structure for this selection.
    ids
        ``output_id``, ``selection_id`` and ``reference_id`` for the rows of this selection.
    """

    trial: Trial
    selection: str
    reference_conformers: ReferenceConformers
    ids: dict[str, str | None]


def load_evaluation_selections(
    trials: Sequence[TrialWithReferences],
) -> tuple[list[EvaluationSelection], list[SkippedMeasurement]]:
    """Load the reference conformers for each selection of each trial.

    A selection is skipped if no conformers can be read for it from the reference
    structure. An error is logged for each skipped selection.

    Parameters
    ----------
    trials
        The trials to evaluate, from ``load_evaluation_trials``.

    Returns
    -------
    tuple[list[EvaluationSelection], list[SkippedMeasurement]]
        The selections to evaluate, and the skipped ones.
    """
    evaluation_selections, skipped = [], []
    for trial_with_references in trials:
        trial = trial_with_references.trial
        conformers_by_selection = load_reference_conformers(
            trial_with_references.reference_structure, tuple(trial_with_references.selections)
        )
        for selection_text, selection in trial_with_references.selections.items():
            ids = trial_with_references.ids(selection_text)
            if selection_text not in conformers_by_selection:
                reason = "the reference structure has no conformers for the selection"
                logger.error(
                    f"Skipping {trial.protein_name} selection '{selection_text}': {reason}."
                )
                altloc_ids = list(selection.altloc_ids) or None
                skipped.append(SkippedMeasurement(ids, altloc_ids, reason))
                continue
            evaluation_selections.append(
                EvaluationSelection(
                    trial, selection_text, conformers_by_selection[selection_text], ids
                )
            )
    return evaluation_selections, skipped
