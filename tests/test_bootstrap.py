import numpy as np
import pandas as pd
import pytest

import geo3dmodel  # noqa: F401
from geo3dmodel.geometry3d import orientation_confidence_polygon


@pytest.fixture
def plane_df():
    rng = np.random.default_rng(42)
    n = 200
    x = rng.uniform(-10, 10, n)
    y = rng.uniform(-10, 10, n)
    z = 0.5 * x + 0.3 * y + rng.normal(0, 0.1, n)
    return pd.DataFrame({"x": x, "y": y, "z": z})


@pytest.fixture
def orientations():
    rng = np.random.default_rng(42)
    strikes = 45.0 + rng.normal(0, 5, 100)
    dips = 30.0 + rng.normal(0, 3, 100)
    return strikes, dips


class TestBootstrapFitPlane:
    def test_output_shape(self, plane_df):
        result = plane_df.pcloud.bootstrap_fit_plane(n_realizations=50, random_state=42)
        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) == 11
        assert len(result) <= 50
        assert len(result) > 0

    def test_columns(self, plane_df):
        result = plane_df.pcloud.bootstrap_fit_plane(n_realizations=10, random_state=42)
        expected = [
            "strike",
            "dip",
            "dip_direction",
            "residual_rmse",
            "residual_sum",
            "centroid_x",
            "centroid_y",
            "centroid_z",
            "normal_x",
            "normal_y",
            "normal_z",
        ]
        assert list(result.columns) == expected

    def test_reproducibility(self, plane_df):
        r1 = plane_df.pcloud.bootstrap_fit_plane(n_realizations=20, random_state=123)
        r2 = plane_df.pcloud.bootstrap_fit_plane(n_realizations=20, random_state=123)
        pd.testing.assert_frame_equal(r1, r2)

    def test_sample_fraction(self, plane_df):
        result = plane_df.pcloud.bootstrap_fit_plane(
            n_realizations=30, sample_fraction=0.5, random_state=42
        )
        assert len(result) > 0

    def test_valid_ranges(self, plane_df):
        result = plane_df.pcloud.bootstrap_fit_plane(n_realizations=50, random_state=42)
        assert (result["strike"] >= 0).all() and (result["strike"] < 360).all()
        assert (result["dip"] >= 0).all() and (result["dip"] <= 90).all()

    def test_too_few_points(self):
        df_small = pd.DataFrame({"x": [1, 2], "y": [3, 4], "z": [5, 6]})
        with pytest.raises(ValueError):
            df_small.pcloud.bootstrap_fit_plane(n_realizations=10)

    def test_methods(self, plane_df):
        for method in ["pca", "svd", "least_squares"]:
            result = plane_df.pcloud.bootstrap_fit_plane(
                method=method, n_realizations=10, random_state=42
            )
            assert len(result) > 0

    def test_ransac(self, plane_df):
        result = plane_df.pcloud.bootstrap_fit_plane(
            method="ransac", n_realizations=10, random_state=42
        )
        assert len(result) > 0


class TestOrientationConfidencePolygon:
    def test_output_shape(self, orientations):
        strikes, dips = orientations
        polygon = orientation_confidence_polygon(strikes, dips)
        assert polygon.ndim == 2
        assert polygon.shape[1] == 2

    def test_confidence_values(self, orientations):
        strikes, dips = orientations
        p90 = orientation_confidence_polygon(strikes, dips, confidence=0.90)
        p50 = orientation_confidence_polygon(strikes, dips, confidence=0.50)
        assert p90 is not None
        assert p50 is not None

    def test_too_few_orientations(self):
        with pytest.raises(ValueError):
            orientation_confidence_polygon([10, 20], [30, 40])

    def test_invalid_confidence(self, orientations):
        strikes, dips = orientations
        with pytest.raises(ValueError):
            orientation_confidence_polygon(strikes, dips, confidence=1.5)
