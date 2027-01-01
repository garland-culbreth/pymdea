"""Tests for the core methods."""

import re
from typing import Self

import numpy as np
import pytest

from src.pymdea.core import DeaEngine, DeaLoader


class TestLoader:
    """Tests for the DeaLoader."""

    def test_make_sample_data(self: Self) -> None:
        """Test the make_sample_data method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        assert hasattr(dea_loader, "seed"), "Seed is missing."
        assert hasattr(dea_loader, "data"), "Data is missing."
        assert isinstance(dea_loader.seed, int), "Seed is not an int."
        assert isinstance(dea_loader.data, np.ndarray), "Data is not a numpy ndarray."
        assert np.all(np.isfinite(dea_loader.data)), "Data contains non-finite values."

    def test_make_diffusion_process(self: Self) -> None:
        """Test the make_diffusion_process method."""
        dea_loader = DeaLoader()
        dea_loader.make_diffusion_process()
        assert hasattr(dea_loader, "data"), "Data is missing."
        assert isinstance(dea_loader.data, np.ndarray), "Data is not a numpy ndarray."
        assert np.all(np.isfinite(dea_loader.data)), "Data contains non-finite values."


class TestEngine:
    """Tests for the DeaEngine."""

    @staticmethod
    def _check_mu(dea_engine: DeaEngine, mu_attr: float, mu_name: str) -> None:
        assert hasattr(dea_engine, mu_name), f"{mu_name} is missing"
        assert isinstance(mu_attr, float), f"{mu_name} is not a float."
        assert np.isfinite(mu_attr), f"{mu_name} is non-finite."
        assert mu_attr > 0, f"{mu_name} is negative."

    def test_windows_too_small(self: Self) -> None:
        """Test that exception is raised if windows is too small."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        too_small = -1
        expect_msg = re.escape(
            f"Parameter 'windows' must be greater than one: {too_small}",
        )
        with pytest.raises(ValueError, match=expect_msg):
            _ = DeaEngine(dea_loader, windows=too_small)

    def test_window_stop_too_large(self: Self) -> None:
        """Test that exception is raised if window_stop is too large."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        too_large = 1.0001
        expect_msg = re.escape(
            f"Parameter 'window_stop' must be in (0, 1], got: {too_large}",
        )
        with pytest.raises(ValueError, match=expect_msg):
            _ = DeaEngine(dea_loader, window_stop=too_large)

    def test_window_stop_too_small(self: Self) -> None:
        """Test that exception is raised if window_stop is too small."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        too_small = 0.0
        expect_msg = re.escape(
            f"Parameter 'window_stop' must be in (0, 1], got: {too_small}",
        )
        with pytest.raises(ValueError, match=expect_msg):
            _ = DeaEngine(dea_loader, window_stop=too_small)

    def test_apply_stripes(self: Self) -> None:
        """Test the _apply_stripes method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        dea_engine.number_of_stripes = 6
        dea_engine.fit_start = 0.2
        dea_engine.fit_stop = 0.8
        dea_engine._apply_stripes()
        assert hasattr(dea_engine, "series"), "Series is missing."
        assert isinstance(
            dea_engine.series,
            np.ndarray,
        ), "Series is not a numpy ndarray."
        assert np.all(
            np.isfinite(dea_engine.series),
        ), "Series contains non-finite values."
        assert len(dea_engine.data) == len(
            dea_engine.series,
        ), "Series does not have the same length as the data."

    def test_get_events(self: Self) -> None:
        """Test the _get_events method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        dea_engine.number_of_stripes = 6
        dea_engine.fit_start = 0.2
        dea_engine.fit_stop = 0.8
        dea_engine._apply_stripes()
        dea_engine._get_events()
        assert hasattr(dea_engine, "events"), "Events is missing."
        assert isinstance(
            dea_engine.events,
            np.ndarray,
        ), "Events is not a numpy ndarray."
        assert np.isfinite(
            dea_engine.events,
        ).all(), "Events contains non-finite values."
        assert np.isin(
            dea_engine.events,
            [0, 1],
        ).all(), "Events contains values other than 0 or 1."
        assert len(dea_engine.series) == len(
            dea_engine.events,
        ), "Events does not have the same length as the series."

    def test_make_trajectory(self: Self) -> None:
        """Test the _make_trajectory method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        dea_engine.number_of_stripes = 6
        dea_engine.fit_start = 0.2
        dea_engine.fit_stop = 0.8
        dea_engine._apply_stripes()
        dea_engine._get_events()
        dea_engine._make_trajectory()
        assert hasattr(dea_engine, "trajectory"), "Trajectory is missing."
        assert isinstance(
            dea_engine.trajectory,
            np.ndarray,
        ), "Trajectory is not a numpy ndarray."
        assert np.isfinite(
            dea_engine.trajectory,
        ).all(), "Trajectory contains non-finite values."
        assert len(dea_engine.events) == len(
            dea_engine.trajectory,
        ), "Trajectory does not have the same length as the events."

    def test_calculate_entropy(self: Self) -> None:
        """Test the _calculate_entropy method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        dea_engine.number_of_stripes = 6
        dea_engine.fit_start = 0.2
        dea_engine.fit_stop = 0.8
        dea_engine._apply_stripes()
        dea_engine._get_events()
        dea_engine._make_trajectory()
        dea_engine._calculate_entropy()
        assert hasattr(dea_engine, "window_lengths"), "Window lengths are missing."
        assert hasattr(dea_engine, "entropies"), "Entropies are missing."
        assert isinstance(
            dea_engine.window_lengths,
            np.ndarray,
        ), "Window lengths is not a numpy ndarray."
        assert isinstance(
            dea_engine.entropies,
            np.ndarray,
        ), "Entropies is not a numpy ndarray."
        assert np.isfinite(
            dea_engine.window_lengths,
        ).all(), "Window lengths contains non-finite values."
        assert np.isfinite(
            dea_engine.entropies,
        ).all(), "Entropies contains non-finite values."
        assert len(dea_engine.window_lengths) == len(
            dea_engine.entropies,
        ), "Entropies does not have the same length as window lengths."

    def test_calculate_scaling(self: Self) -> None:
        """Test the _calculate_scaling method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        dea_engine.number_of_stripes = 6
        dea_engine.fit_start = 0.2
        dea_engine.fit_stop = 0.8
        dea_engine.fit_method = "siegel"
        dea_engine._apply_stripes()
        dea_engine._get_events()
        dea_engine._make_trajectory()
        dea_engine._calculate_entropy()
        dea_engine._calculate_scaling()
        assert hasattr(dea_engine, "length_slice"), "Length slice is missing."
        assert hasattr(dea_engine, "fit_coefficients"), "Fit coefficients are missing."
        assert hasattr(dea_engine, "delta"), "Delta is missing."
        assert isinstance(dea_engine.delta, float), "Delta is not a float."
        assert isinstance(
            dea_engine.length_slice,
            np.ndarray,
        ), "Length slice is not a numpy ndarray."
        assert (
            len(dea_engine.fit_coefficients) == 2  # noqa: PLR2004
        ), "Fit coefficients does not have length 2."
        assert np.isfinite(
            dea_engine.fit_coefficients,
        ).all(), "Fit coefficients contains non-finite values."
        assert np.isfinite(dea_engine.delta), "Delta is non-finite."
        assert dea_engine.delta > 0, "Delta is negative."

    def test_calculate_mu(self: Self) -> None:
        """Test the _calculate_mu method."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        dea_engine.number_of_stripes = 6
        dea_engine.fit_start = 0.2
        dea_engine.fit_stop = 0.8
        dea_engine.fit_method = "siegel"
        dea_engine._apply_stripes()
        dea_engine._get_events()
        dea_engine._make_trajectory()
        dea_engine._calculate_entropy()
        dea_engine._calculate_scaling()
        dea_engine._calculate_mu()
        self._check_mu(dea_engine, dea_engine.mu1, "mu1")
        self._check_mu(dea_engine, dea_engine.mu2, "mu2")
        self._check_mu(dea_engine, dea_engine.mu3, "mu3")

    def test_stripes_too_small(self: Self) -> None:
        """Test that exception is raised if stripes is too small."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        expect_msg = re.escape("Parameter 'stripes' must be greater than 1")
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_with_stripes(
                stripes=1,
                fit_start=0.1,
                fit_stop=0.9,
            )

    def test_fit_start_too_small(self: Self) -> None:
        """Test that exception is raised if fit_start is too small."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        expect_msg = re.escape("Parameter 'fit_start' must be in range [0, 1]")
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_with_stripes(
                fit_start=-0.1,
                fit_stop=0.9,
            )
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_without_stripes(
                fit_start=-0.1,
                fit_stop=0.9,
            )

    def test_fit_start_too_large(self: Self) -> None:
        """Test that exception is raised if fit_start is too large."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        expect_msg = re.escape("Parameter 'fit_start' must be in range [0, 1]")
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_with_stripes(
                fit_start=1.1,
                fit_stop=0.9,
            )
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_without_stripes(
                fit_start=1.1,
                fit_stop=0.9,
            )

    def test_fit_stop_too_small(self: Self) -> None:
        """Test that exception is raised if fit_stop is too small."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        expect_msg = re.escape("Parameter 'fit_stop' must be in range [0, 1]")
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_with_stripes(
                fit_start=0.1,
                fit_stop=-0.1,
            )
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_without_stripes(
                fit_start=0.1,
                fit_stop=-0.1,
            )

    def test_fit_stop_too_large(self: Self) -> None:
        """Test that exception is raised if fit_stop is too large."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        expect_msg = re.escape("Parameter 'fit_stop' must be in range [0, 1]")
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_with_stripes(
                fit_start=0.1,
                fit_stop=1.1,
            )
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_without_stripes(
                fit_start=0.1,
                fit_stop=1.1,
            )

    def test_fit_start_less_than_fit_stop(self: Self) -> None:
        """Test that exception is raised if fit_stop is too large."""
        dea_loader = DeaLoader()
        dea_loader.make_sample_data(1000)
        dea_engine = DeaEngine(dea_loader)
        expect_msg = re.escape("Parameter 'fit_stop' must be greater than 'fit_start'")
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_with_stripes(
                fit_start=0.6,
                fit_stop=0.4,
            )
        with pytest.raises(ValueError, match=expect_msg):
            dea_engine.analyze_without_stripes(
                fit_start=0.6,
                fit_stop=0.4,
            )


if __name__ == "__main__":
    test_loader = TestLoader()
    test_loader.test_make_sample_data()

    test_engine = TestEngine()
    test_engine.test_apply_stripes()
    test_engine.test_get_events()
    test_engine.test_make_trajectory()
    test_engine.test_calculate_entropy()
    test_engine.test_calculate_scaling()
    test_engine.test_calculate_mu()
