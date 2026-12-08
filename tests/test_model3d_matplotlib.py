import pandas as pd
import pytest

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    plt = None

if HAS_MATPLOTLIB:
    from geo3dmodel.model3d_matplotlib import Model3D_matplotlib


@pytest.fixture
def mpl_model():
    model = Model3D_matplotlib()
    yield model
    plt.close(model.fig)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason="Missing matplotlib")
class TestModel3DMatplotlib:
    def test_initialization(self, mpl_model):
        assert mpl_model.fig is not None
        assert mpl_model.ax is not None

    def test_format_fig_white(self, mpl_model):
        mpl_model.format_fig(template="white", legend_separate=False)
        assert mpl_model.fig.patch.get_facecolor() == (1.0, 1.0, 1.0, 1.0)

    def test_format_fig_paraview(self, mpl_model):
        mpl_model.format_fig(template="paraview", legend_separate=False)
        assert mpl_model.fig.patch.get_facecolor() != (1.0, 1.0, 1.0, 1.0)

    def test_methods_exist(self, mpl_model):
        mpl_model.plot_borehole(None)
        survey = pd.DataFrame({
            "md": [0.0, 5.0, 10.0],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 0.5, 1.0],
            "z": [0.0, -5.0, -10.0],
        })
        mpl_model.add_borehole_interval(survey, md_start=0.0, md_end=5.0)
        df = pd.DataFrame({
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 1.0, 2.0],
            "z": [0.0, 0.5, 1.0],
        })
        mpl_model.plot_point_cloud(df)
        mpl_model.add_one_structure_as_disk(strike=45.0, dip=30.0, center=(0.0, 0.0, 0.0))
