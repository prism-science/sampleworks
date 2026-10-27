"""How much of a guidance weight applies at each step of the trajectory."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class WeightSchedule:
    r"""Fraction of a guidance weight in force at each point of the trajectory.

    ``progress`` is step ``i`` of ``N`` as ``i / N`` over the whole trajectory (see
    :func:`trajectory_progress`), the same unit as the guidance start. The weight is off
    before ``start``, full from ``end`` on, and rises in between: linearly, or along
    :math:`\sin^2(\pi x / 2)` of the linear fraction :math:`x` for ``shape="cosine"``.
    ``start == end`` switches it on in a single step.

    A schedule can weight a single loss term or the guidance as a whole.
    ``WeightSchedule(0, 1, "cosine")`` is the MLIPDiff guidance ramp
    :math:`\cos^2(\tfrac{\pi}{2} \cdot \tfrac{N - i}{N})`. The last step is at progress
    ``(N - 1) / N``, so this ramp stays just below 1.

    Scheduling a physical-plausibility prior late lets the data term fit first:
    a bond-geometry penalty applied from the start steers against the density
    while the structure is still coarse, but applied over the last steps
    it repairs geometry without costing fit.

    Parameters
    ----------
    start
        Progress at which the weight starts to apply, in [0, 1].
    end
        Progress from which the full weight applies, in [``start``, 1].
    shape
        How the weight rises between ``start`` and ``end``: ``"linear"`` or ``"cosine"``.

    Raises
    ------
    ValueError
        If the bounds are outside [0, 1], ``end`` precedes ``start``, or ``shape`` is unknown.

    References
    ----------
    Liao et al. "MLIPDiff: Guiding Denoising Diffusion Models for Structure-Based Drug Design
    via Machine-Learned Interatomic Potentials", Sec. 2.2. https://arxiv.org/abs/2610.33315
    """

    start: float
    end: float
    shape: Literal["linear", "cosine"] = "linear"

    def __post_init__(self):
        if not 0.0 <= self.start <= self.end <= 1.0:
            raise ValueError(
                f"A weight schedule needs 0 <= start <= end <= 1, got start={self.start}, "
                f"end={self.end}."
            )
        if self.shape not in ("linear", "cosine"):
            raise ValueError(
                f"A weight schedule's shape must be 'linear' or 'cosine', got {self.shape!r}."
            )

    def fraction(self, progress: float) -> float:
        """Fraction of the weight that applies at ``progress``.

        Parameters
        ----------
        progress
            Position in the trajectory, ``i / N`` for step ``i`` of ``N``.

        Returns
        -------
        float
            0 before ``start``, 1 from ``end`` on, rising along ``shape`` in between.
        """
        if progress >= self.end:
            return 1.0
        if progress < self.start:
            return 0.0
        linear = (progress - self.start) / (self.end - self.start)
        if self.shape == "cosine":
            return math.sin(0.5 * math.pi * linear) ** 2
        return linear


def trajectory_progress(step_index: int, num_steps: int) -> float:
    """Position of a step in the whole trajectory, ``step_index / num_steps``.

    Parameters
    ----------
    step_index
        Index of the current step in the full schedule, from 0.
    num_steps
        Number of steps in the full schedule.

    Returns
    -------
    float
        Progress in [0, 1): 0 at the first step and ``(num_steps - 1) / num_steps`` at the last.
    """
    return step_index / num_steps
