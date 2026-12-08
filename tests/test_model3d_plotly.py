from unittest.mock import MagicMock

import numpy as np
import pytest

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    go = None

if HAS_PLOTLY:
    from geo3dmodel.geometry3d import Trimesh3d
    from geo3dmodel.model3d_plotly import Model3D_plotly


@pytest.fixture
def plotly_model():
    return Model3D_plotly(local_zero=(0, 0, 0))


@pytest.mark.skipif(not HAS_PLOTLY, reason="Missing plotly")
class TestModel3DPlotly:
    def test_initialization(self, plotly_model):
        assert plotly_model.local_zero == (0, 0, 0)
        assert isinstance(plotly_model.fig, go.Figure)
        assert plotly_model.traces == []

    def test_add_borehole_xyz(self, plotly_model):
        x = np.array([1, 2, 3])
        y = np.array([1, 2, 3])
        z = np.array([1, 2, 3])
        plotly_model.add_borehole_xyz(x=x, y=y, z=z)
        assert len(plotly_model.traces) == 1
        assert isinstance(plotly_model.traces[0], go.Scatter3d)

    def test_generate_default_color_dict(self, plotly_model):
        bh_dict = {"BH1": MagicMock(), "BH2": MagicMock()}
        color_dict = plotly_model.generate_default_color_dict(bh_dict)
        assert len(color_dict) == 2
        assert "BH1" in color_dict
        assert "BH2" in color_dict

    def test_merge_traces_and_remove(self, plotly_model):
        plotly_model.add_borehole_xyz(x=np.array([1]), y=np.array([1]), z=np.array([1]))
        plotly_model.merge_traces()
        assert len(plotly_model.fig.data) == 1
        plotly_model.remove_all_traces()
        assert len(plotly_model.fig.data) == 0

    def test_add_triangulated_surface(self, plotly_model):
        mesh = Trimesh3d(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
            faces=np.array([[0, 1, 2]]),
        )
        plotly_model.add_triangulated_surface(mesh)
        assert len(plotly_model.traces) == 1
        assert isinstance(plotly_model.traces[0], go.Mesh3d)

    def test_templates(self, plotly_model):
        pv_template = plotly_model.paraview_template()
        assert pv_template is not None
        paper_template = plotly_model.paper_template()
        assert paper_template is not None
