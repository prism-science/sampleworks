"""Tests for phasing a guidance weight in over the trajectory."""

import math

import pytest
from sampleworks.core.losses.weight_schedule import trajectory_progress, WeightSchedule


class TestWeightSchedule:
    def test_weight_is_off_before_start_and_full_from_end(self):
        schedule = WeightSchedule(start=0.6, end=1.0)

        assert schedule.fraction(0.0) == 0.0
        assert schedule.fraction(0.59) == 0.0
        assert schedule.fraction(1.0) == 1.0

    def test_weight_rises_linearly_between_start_and_end(self):
        schedule = WeightSchedule(start=0.6, end=1.0)

        assert schedule.fraction(0.6) == 0.0
        assert schedule.fraction(0.8) == pytest.approx(0.5)
        assert schedule.fraction(0.9) == pytest.approx(0.75)

    def test_equal_bounds_switch_the_weight_on_in_one_step(self):
        schedule = WeightSchedule(start=0.9, end=0.9)

        assert schedule.fraction(0.89) == 0.0
        assert schedule.fraction(0.9) == 1.0

    def test_full_range_ramps_over_the_whole_run(self):
        schedule = WeightSchedule(start=0.0, end=1.0)

        assert [schedule.fraction(p) for p in (0.0, 0.25, 1.0)] == [0.0, 0.25, 1.0]

    @pytest.mark.parametrize(
        ("start", "end"), [(-0.1, 0.5), (0.5, 1.1), (0.8, 0.6)], ids=["below", "above", "reversed"]
    )
    def test_bounds_outside_the_trajectory_or_reversed_are_rejected(self, start, end):
        with pytest.raises(ValueError, match="0 <= start <= end <= 1"):
            WeightSchedule(start=start, end=end)

    def test_cosine_shape_eases_in_along_sin_squared(self):
        schedule = WeightSchedule(start=0.0, end=1.0, shape="cosine")

        fractions = [schedule.fraction(p) for p in (0.0, 0.25, 0.5, 1.0)]

        assert fractions == pytest.approx([0.0, math.sin(math.pi / 8) ** 2, 0.5, 1.0])

    def test_unknown_shape_is_rejected(self):
        with pytest.raises(ValueError, match="shape"):
            WeightSchedule(start=0.0, end=1.0, shape="sigmoid")  # ty: ignore[invalid-argument-type]


class TestTrajectoryProgress:
    def test_runs_from_zero_at_the_first_step_to_just_short_of_one_at_the_last(self):
        assert [trajectory_progress(i, num_steps=200) for i in (0, 199)] == [0.0, 199 / 200]

    def test_cosine_schedule_over_the_trajectory_is_the_mlipdiff_ramp(self):
        """MLIPDiff ramps guidance by cos^2(pi/2 * t/T) for t = T..1, i.e. t = N - i."""
        num_steps = 200
        schedule = WeightSchedule(start=0.0, end=1.0, shape="cosine")

        ramp = [schedule.fraction(trajectory_progress(i, num_steps)) for i in range(num_steps)]

        mlipdiff = [
            math.cos(0.5 * math.pi * (num_steps - i) / num_steps) ** 2 for i in range(num_steps)
        ]
        assert ramp == pytest.approx(mlipdiff, abs=1e-12)
