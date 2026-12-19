import json
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr

from geokitpy import geotensors as gkp

try:
    import open3d  # noqa: F401
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False

try:
    import trimesh  # noqa: F401
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False

try:
    import pyvista  # noqa: F401
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False
    gpd = None

from geo3dmodel.geometry3d import (
    SURFACE_EXPORT_VERSION,
    Trimesh3d,
    save_surfaces_to_json,
    load_surfaces_from_json,
    build_rectangular_mesh,
    build_surface_from_disks,
    build_vertical_surface,
    build_surface_from_polylines,
    build_vertical_surface_from_one_polyline_extrusion,
    build_triangulated_surface_from_lengths,
    build_vertical_surface_polyline_and_zlevels,
    compute_surface_boundary_polygon,
    generate_masked_surface_grid,
    fit_surface_z_weighted_avg,
    fit_surface_z_quadric,
    fit_surface_z_rbf,
    fit_surface_z_bspline,
    interpolate_surface_z_weighted_avg,
    interpolate_surface_z_quadric,
    interpolate_surface_z_rbf,
    interpolate_surface_z_bspline,
    build_transformed_trimesh3d,
    map_rgb_image_to_vertical_surface,
    map_datarray_to_vertical_surface,
    convert_path_to_orientation_vectors,
    project_structures_to_xsection,
    intersect_structures_and_xsection,
    generate_structural_vectors,
)


def test_basic():
    assert True


def test_trimesh3d_dataclass():
    verts = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    faces = [[0, 1, 2]]
    mesh = Trimesh3d(vertices=verts, faces=faces)
    assert isinstance(mesh.vertices, np.ndarray)
    assert isinstance(mesh.faces, np.ndarray)
    assert mesh.vertices.shape == (3, 3)
    assert mesh.faces.shape == (1, 3)
    assert np.array_equal(mesh.triangles, mesh.faces)

    x_flat, y_flat, z_flat, i, j, k = mesh.unpack()
    assert np.array_equal(x_flat, [0, 1, 0])
    assert np.array_equal(y_flat, [0, 0, 1])
    assert np.array_equal(z_flat, [0, 0, 0])
    assert np.array_equal(i, [0])
    assert np.array_equal(j, [1])
    assert np.array_equal(k, [2])

    for a, b in zip(mesh.to_xyz_ijk(), (x_flat, y_flat, z_flat, i, j, k)):
        assert np.array_equal(a, b)
    for a, b in zip(mesh.unpack_xyz_ijk(), (x_flat, y_flat, z_flat, i, j, k)):
        assert np.array_equal(a, b)


def test_build_surface_from_disks():
    disk1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    disk2 = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]])
    mesh = build_surface_from_disks([disk1, disk2])
    assert isinstance(mesh, Trimesh3d)
    assert mesh.vertices.shape[0] == 6


def test_build_vertical_surface():
    line = shapely.LineString([(0, 0), (10, 0)])
    mesh = build_vertical_surface(line)
    assert isinstance(mesh, Trimesh3d)
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert mesh.vertices.shape[1] == 3
    assert mesh.faces.shape[1] == 3


def test_build_surface_from_polylines():
    line1 = shapely.LineString([(0, 0, 10), (10, 0, 10)])
    line2 = shapely.LineString([(0, 0, 0), (10, 0, 0)])
    mesh = build_surface_from_polylines(line1, line2)
    assert isinstance(mesh, Trimesh3d)
    assert mesh.vertices.shape[1] == 3
    assert mesh.faces.shape[1] == 3
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert np.array_equal(mesh.triangles, mesh.faces)


def test_build_vertical_surface_from_one_polyline_extrusion():
    line = shapely.LineString([(0, 0, 10), (10, 5, 10)])
    mesh = build_vertical_surface_from_one_polyline_extrusion(line, extrusion_distance=-20)
    assert isinstance(mesh, Trimesh3d)
    assert mesh.vertices.shape[1] == 3
    assert mesh.faces.shape[1] == 3
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert np.array_equal(mesh.triangles, mesh.faces)


def test_build_triangulated_surface_from_lengths():
    mesh = build_triangulated_surface_from_lengths(n_horizontal=5, n_vertical=4)
    assert isinstance(mesh, Trimesh3d)
    assert mesh.vertices.shape == (20, 3)
    assert mesh.faces.shape[1] == 3
    assert np.array_equal(mesh.triangles, mesh.faces)


def test_build_vertical_surface_polyline_and_zlevels():
    x = np.array([0.0, 5.0, 10.0])
    y = np.array([0.0, 2.0, 4.0])
    z = np.array([0.0, -10.0, -20.0, -30.0])
    mesh = build_vertical_surface_polyline_and_zlevels(x=x, y=y, z=z)
    assert isinstance(mesh, Trimesh3d)
    assert mesh.vertices.shape == (12, 3)
    assert mesh.faces.shape[1] == 3
    assert np.array_equal(mesh.triangles, mesh.faces)


def test_map_rgb_image_to_vertical_surface():
    x = np.array([0.0, 5.0, 10.0])
    y = np.array([0.0, 2.0, 4.0])
    z = np.array([0.0, -10.0, -20.0, -30.0])
    rgb = np.ones((len(z), len(x), 4), dtype=float)
    x_flat, y_flat, z_flat, i_idx, j_idx, k_idx, rgb_flat = map_rgb_image_to_vertical_surface(
        rgb=rgb, x=x, y=y, z=z
    )
    assert len(x_flat) == 12
    assert len(i_idx) == len(j_idx)
    assert len(j_idx) == len(k_idx)
    assert rgb_flat.shape == (12, 4)


def test_map_datarray_to_vertical_surface():
    x = np.array([0.0, 5.0, 10.0])
    y = np.array([0.0, 2.0, 4.0])
    z = np.array([0.0, -10.0, -20.0, -30.0])
    data = np.ones((len(z), len(x)))
    da = xr.DataArray(data, coords={"z": z, "x": x, "y": ("x", y)}, dims=["z", "x"])
    x_flat, y_flat, z_flat, i_idx, j_idx, k_idx, colors = map_datarray_to_vertical_surface(
        datarray=da
    )
    assert len(x_flat) == 12
    assert len(i_idx) == len(j_idx)
    assert colors.shape == (12, 4)


def test_fit_with_weighted_avg_basic():
    np.random.seed(42)
    x = np.random.uniform(0, 10, 80)
    y = np.random.uniform(0, 10, 80)
    z = 0.5 * x + 0.2 * y + np.random.normal(0, 0.05, 80)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    mesh = df.pcloud.fit_with_weighted_avg(n_elements=15)
    assert isinstance(mesh, Trimesh3d)
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0
    assert mesh.vertices.shape[1] == 3
    assert mesh.faces.shape[1] == 3
    assert np.array_equal(mesh.triangles, mesh.faces)


def test_fit_with_weighted_avg_concave_boundary():
    np.random.seed(42)
    n = 50
    pts1 = np.c_[np.random.uniform(0, 10, n), np.random.uniform(0, 2, n), np.zeros(n)]
    pts2 = np.c_[np.random.uniform(0, 2, n), np.random.uniform(0, 10, n), np.zeros(n)]
    pts = np.vstack([pts1, pts2])
    df = pd.DataFrame(pts, columns=["x", "y", "z"])

    mesh_concave = df.pcloud.fit_with_weighted_avg(boundary="concave", concave_ratio=0.3, n_elements=15)
    assert isinstance(mesh_concave, Trimesh3d)
    assert len(mesh_concave.vertices) > 0
    assert len(mesh_concave.faces) > 0


def test_fit_with_weighted_avg_weightings():
    np.random.seed(42)
    x = np.random.uniform(-5, 5, 60)
    y = np.random.uniform(-5, 5, 60)
    z = np.sin(x) + np.cos(y)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    for w in ["idw", "gaussian", "exponential", "uniform"]:
        mesh = df.pcloud.fit_with_weighted_avg(n_elements=10, weighting=w)
        assert isinstance(mesh, Trimesh3d)
        assert len(mesh.vertices) > 0


def test_fit_with_weighted_avg_spacing():
    np.random.seed(42)
    x = np.random.uniform(0, 20, 50)
    y = np.random.uniform(0, 20, 50)
    z = np.zeros(50)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    mesh = df.pcloud.fit_with_weighted_avg(spacing=2.5)
    assert isinstance(mesh, Trimesh3d)
    assert len(mesh.vertices) > 0


def test_pcloud_pca():
    np.random.seed(42)
    x = np.random.uniform(0, 10, 50)
    y = np.random.uniform(0, 10, 50)
    z = 2.0 * x - 1.5 * y + 3.0
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    pca_obj = df.pcloud.pca(n_components=3)
    assert pca_obj.components_.shape == (3, 3)
    assert len(pca_obj.explained_variance_) == 3

    df_small = pd.DataFrame({"x": [1, 2], "y": [3, 4], "z": [5, 6]})
    with pytest.raises(ValueError):
        df_small.pcloud.pca()


def test_pcloud_svd():
    np.random.seed(42)
    x = np.random.uniform(0, 10, 50)
    y = np.random.uniform(0, 10, 50)
    z = 2.0 * x - 1.5 * y + 3.0
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    u, s, vt = df.pcloud.svd()
    assert u.shape[0] == 50
    assert len(s) == 3
    assert vt.shape == (3, 3)


def test_pcloud_ransac_standalone():
    np.random.seed(42)
    x = np.random.uniform(0, 10, 50)
    y = np.random.uniform(0, 10, 50)
    z = 0.5 * x + 1.0
    x_out = np.random.uniform(0, 10, 10)
    y_out = np.random.uniform(0, 10, 10)
    z_out = np.random.uniform(50, 100, 10)

    df = pd.DataFrame({
        "x": np.concatenate([x, x_out]),
        "y": np.concatenate([y, y_out]),
        "z": np.concatenate([z, z_out]),
    })

    plane, residual = df.pcloud.ransac(distance_threshold=0.1, random_state=42)
    assert isinstance(plane, gkp.Plane)
    assert isinstance(residual, float)

    plane2, residual2, inliers = df.pcloud.ransac(
        distance_threshold=0.1, random_state=42, return_inliers=True
    )
    assert isinstance(inliers, pd.Series)
    assert len(inliers) == 60
    assert list(inliers.index) == list(df.index)
    assert inliers.iloc[:50].sum() >= 45
    assert inliers.iloc[50:].sum() <= 2


def test_fit_plane_to_points_methods():
    np.random.seed(42)
    x = np.random.uniform(0, 10, 50)
    y = np.random.uniform(0, 10, 50)
    z = 0.5 * x + 2.0
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    for method in ["pca", "least_squares", "svd", "ransac"]:
        plane, residual = df.pcloud.fit_plane_to_points(method=method)
        assert isinstance(plane, gkp.Plane)
        assert isinstance(residual, float)
        assert residual >= 0.0
        assert plane.dip >= 0.0
        assert plane.dip <= 90.0


def test_fit_plane_to_points_exact_3points():
    pts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    df = pd.DataFrame(pts, columns=["x", "y", "z"])

    for method in ["pca", "least_squares", "svd"]:
        plane, residual = df.pcloud.fit_plane_to_points(method=method)
        assert isinstance(plane, gkp.Plane)
        assert isinstance(residual, float)
        assert residual == pytest.approx(0.0, abs=1e-5)
        assert plane.dip == pytest.approx(0.0, abs=1.0)


def test_fit_plane_to_points_vertical():
    y = np.linspace(0, 10, 20)
    z = np.linspace(0, 10, 20)
    x = np.full_like(y, 5.0)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    for method in ["pca", "svd"]:
        plane, residual = df.pcloud.fit_plane_to_points(method=method)
        assert isinstance(plane, gkp.Plane)
        assert residual == pytest.approx(0.0, abs=1e-4)
        assert plane.dip == pytest.approx(90.0, abs=1.0)


def test_distance_to_plane_immutable():
    df = pd.DataFrame({
        "x": [0.0, 1.0, 0.0, 0.0],
        "y": [0.0, 0.0, 1.0, 0.0],
        "z": [0.0, 0.0, 0.0, 2.0],
    })
    orig_cols = list(df.columns)
    plane, _ = df.iloc[:3].pcloud.fit_plane_to_points(method="pca")
    plane_point = df.iloc[:3].pcloud.centroid().values

    dists_signed = df.pcloud.distance_to_plane(plane, signed=True, plane_point=plane_point)
    assert isinstance(dists_signed, pd.Series)
    assert len(dists_signed) == 4
    assert list(df.columns) == orig_cols

    dists_abs = df.pcloud.distance_to_plane(plane, signed=False, plane_point=plane_point)
    assert np.all(dists_abs >= 0)
    assert dists_abs.iloc[3] == pytest.approx(2.0, abs=1e-4)


def test_evaluate_fit_plane():
    np.random.seed(42)
    x = np.random.uniform(0, 10, 40)
    y = np.random.uniform(0, 10, 40)
    z = np.random.normal(0, 0.1, 40)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    plane, _ = df.pcloud.fit_plane_to_points(method="pca")
    metrics = df.pcloud.evaluate_fit_plane(plane)
    assert isinstance(metrics, dict)
    for k in ["rmse", "mae", "mad", "max", "sum"]:
        assert k in metrics
        assert isinstance(metrics[k], float)
        assert metrics[k] >= 0.0


def test_fit_surface_to_points_methods():
    np.random.seed(42)
    x = np.random.uniform(-5, 5, 80)
    y = np.random.uniform(-5, 5, 80)
    z = 0.05 * (x**2 + y**2)
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    for method in ["weighted_avg", "quadric", "rbf", "bspline"]:
        mesh = df.pcloud.fit_surface_to_points(method=method, n_elements=10)
        assert isinstance(mesh, Trimesh3d)
        assert len(mesh.vertices) > 0
        assert len(mesh.faces) > 0

    mesh_cubic = df.pcloud.fit_surface_to_points(method="quadric", degree=3, n_elements=10)
    assert isinstance(mesh_cubic, Trimesh3d)


def test_distance_to_surface():
    df = pd.DataFrame({
        "x": [0.0, 2.0, 2.0, 0.0],
        "y": [0.0, 0.0, 2.0, 2.0],
        "z": [0.0, 0.0, 0.0, 0.0],
    })
    orig_cols = list(df.columns)
    mesh = df.pcloud.fit_surface_to_points(method="weighted_avg", n_elements=5)
    dists = df.pcloud.distance_to_surface(mesh)

    assert isinstance(dists, pd.Series)
    assert len(dists) == 4
    assert list(df.columns) == orig_cols


def test_pcloud_fit_surface_z_individual_methods():
    np.random.seed(42)
    x = np.random.uniform(-5, 5, 60)
    y = np.random.uniform(-5, 5, 60)
    z = 0.1 * x**2 + 0.1 * y**2
    df = pd.DataFrame({"x": x, "y": y, "z": z})

    mesh_quad = df.pcloud.fit_surface_z_quadric(n_elements=10)
    assert isinstance(mesh_quad, Trimesh3d)

    mesh_rbf = df.pcloud.fit_surface_z_rbf(n_elements=10, smooth=0.1)
    assert isinstance(mesh_rbf, Trimesh3d)

    mesh_bspline = df.pcloud.fit_surface_z_bspline(n_elements=10)
    assert isinstance(mesh_bspline, Trimesh3d)

    mesh_wavg = df.pcloud.fit_surface_z_weighted_avg(n_elements=10)
    assert isinstance(mesh_wavg, Trimesh3d)


def test_pcloud_interpolate_surface_z_aliases():
    gx, gy = np.meshgrid(np.linspace(0.0, 3.0, 4), np.linspace(0.0, 3.0, 4))
    df = pd.DataFrame({
        "x": gx.ravel(),
        "y": gy.ravel(),
        "z": 0.1 * gx.ravel() + 0.1 * gy.ravel(),
    })

    mesh_interp_quad = df.pcloud.interpolate_surface_z_quadric(n_elements=5)
    assert isinstance(mesh_interp_quad, Trimesh3d)

    mesh_interp_rbf = df.pcloud.interpolate_surface_z_rbf(n_elements=5)
    assert isinstance(mesh_interp_rbf, Trimesh3d)

    mesh_interp_bspline = df.pcloud.interpolate_surface_z_bspline(n_elements=5)
    assert isinstance(mesh_interp_bspline, Trimesh3d)

    mesh_interp_wavg = df.pcloud.interpolate_surface_z_weighted_avg(n_elements=5)
    assert isinstance(mesh_interp_wavg, Trimesh3d)

    mesh_with_quad = df.pcloud.fit_with_quadric(n_elements=5)
    assert isinstance(mesh_with_quad, Trimesh3d)

    mesh_with_rbf = df.pcloud.fit_with_rbf(n_elements=5)
    assert isinstance(mesh_with_rbf, Trimesh3d)

    mesh_with_bspline = df.pcloud.fit_with_bspline(n_elements=5)
    assert isinstance(mesh_with_bspline, Trimesh3d)


def test_module_level_surface_z_aliases():
    assert interpolate_surface_z_quadric is fit_surface_z_quadric
    assert interpolate_surface_z_rbf is fit_surface_z_rbf
    assert interpolate_surface_z_bspline is fit_surface_z_bspline
    assert interpolate_surface_z_weighted_avg is fit_surface_z_weighted_avg


@pytest.mark.skipif(not HAS_OPEN3D, reason="open3d not installed")
def test_open3d_feature():
    pass


@pytest.mark.skipif(not HAS_PYVISTA, reason="pyvista not installed")
def test_pyvista_feature():
    pass


@pytest.mark.skipif(not HAS_GEOPANDAS, reason="geopandas not installed")
def test_convert_path_to_orientation_vectors():
    pts = [shapely.Point(0, 0, 0), shapely.Point(10, 0, 0), shapely.Point(10, 10, 0)]
    gdf = gpd.GeoDataFrame({"geometry": pts})
    res = convert_path_to_orientation_vectors(gdf)
    assert "vx_xsection" in res.columns
    assert "vy_xsection" in res.columns
    assert "vz_xsection" in res.columns
    assert res["vx_xsection"].iloc[1] == 10.0
    assert res["vy_xsection"].iloc[2] == 10.0


@pytest.mark.skipif(not HAS_GEOPANDAS, reason="geopandas not installed")
def test_intersect_structures_and_xsection():
    pts = [shapely.Point(0, 0, 0), shapely.Point(10, 0, 0)]
    gdf = gpd.GeoDataFrame({
        "geometry": pts,
        "vx_xsection": [1.0, 1.0],
        "vy_xsection": [0.0, 0.0],
        "vz_xsection": [0.0, 0.0],
        "structure_strike": [90.0, 90.0],
        "structure_dip": [45.0, 45.0],
        "point_type": ["structure_measurement", "structure_contact"],
    })
    res = intersect_structures_and_xsection(gdf)
    assert "x_intersection" in res.columns
    assert "y_intersection" in res.columns
    assert "z_intersection" in res.columns
    assert "stru_apparent_dip" in res.columns


@pytest.mark.skipif(not HAS_GEOPANDAS, reason="geopandas not installed")
def test_generate_structural_vectors():
    pts = [shapely.Point(0, 0, 0), shapely.Point(10, 0, 0)]
    gdf = gpd.GeoDataFrame({
        "geometry": pts,
        "vx_xsection": [1.0, 1.0],
        "vy_xsection": [0.0, 0.0],
        "vz_xsection": [0.0, 0.0],
        "structure_strike": [90.0, 90.0],
        "structure_dip": [45.0, 45.0],
        "point_type": ["structure_measurement", "structure_contact"],
    })
    gdf = intersect_structures_and_xsection(gdf)
    gdf["hor_distance_geogis"] = [0.0, 10.0]
    res = generate_structural_vectors(gdf, symbol_size=50)
    assert "x0_stru_symbol" in res.columns
    assert "x1_stru_symbol" in res.columns
    assert "z0_stru_symbol" in res.columns
    assert "z1_stru_symbol" in res.columns


@pytest.mark.skipif(not (HAS_GEOPANDAS and HAS_TRIMESH), reason="geopandas or trimesh not installed")
def test_project_structures_to_xsection():
    path_pts = [shapely.Point(0, 0, 0), shapely.Point(100, 0, 0)]
    path_gdf = gpd.GeoDataFrame({"geometry": path_pts})
    stru_pts = [shapely.Point(50, 10, 0)]
    stru_gdf = gpd.GeoDataFrame({
        "geometry": stru_pts,
        "structure_strike": [90.0],
        "structure_dip": [45.0],
    })
    res = project_structures_to_xsection(path_gdf, stru_gdf)
    assert len(res) == 1
    assert isinstance(res.iloc[0], shapely.Point)


@pytest.mark.parametrize(
    "strike,dip",
    [
        (0.0, 0.0),
        (45.0, 0.0),
        (90.0, 0.0),
        (0.0, 90.0),
        (45.0, 90.0),
        (180.0, 45.0),
        (270.0, 30.0),
        (98.2, 61.8),
    ],
)
def test_build_rectangular_mesh_orientations(strike, dip):
    center = (10.0, 20.0, 30.0)
    i_length = 200.0
    j_length = 100.0
    nodes, triangles = build_rectangular_mesh(
        strike=strike,
        dip=dip,
        center=center,
        i_elements=2,
        i_length=i_length,
        j_elements=2,
        j_length=j_length,
    )
    assert nodes.shape == (4, 3)
    assert triangles.shape == (2, 3)
    assert np.allclose(nodes.mean(axis=0), center)

    strike_rad = np.radians(strike)
    dip_rad = np.radians(dip)
    u_expected = np.array([np.sin(strike_rad), np.cos(strike_rad), 0.0])
    v_expected = np.array(
        [-np.cos(strike_rad) * np.cos(dip_rad), np.sin(strike_rad) * np.cos(dip_rad), np.sin(dip_rad)]
    )
    n_expected = np.array(
        [np.cos(strike_rad) * np.sin(dip_rad), -np.sin(strike_rad) * np.sin(dip_rad), np.cos(dip_rad)]
    )

    assert np.allclose((nodes - np.array(center)) @ n_expected, 0.0, atol=1e-12)
    i_edge = nodes[2] - nodes[0]
    j_edge = nodes[1] - nodes[0]
    assert np.allclose(i_edge, i_length * u_expected, atol=1e-12)
    assert np.allclose(j_edge, j_length * v_expected, atol=1e-12)

    for tri_idx in triangles:
        p0, p1, p2 = nodes[tri_idx]
        tri_normal = np.cross(p1 - p0, p2 - p0)
        tri_normal /= np.linalg.norm(tri_normal)
        assert np.allclose(tri_normal, n_expected, atol=1e-12)


def test_build_rectangular_mesh_grid_and_validation():
    nodes, triangles = build_rectangular_mesh(
        strike=30.0,
        dip=45.0,
        center=(0.0, 0.0, 0.0),
        i_elements=4,
        i_length=120.0,
        j_elements=3,
        j_length=60.0,
    )
    assert nodes.shape == (12, 3)
    assert triangles.shape == (12, 3)

    with pytest.raises(ValueError):
        build_rectangular_mesh(strike=0.0, dip=45.0, center=(0, 0, 0), i_elements=1, i_length=10, j_elements=2, j_length=10)
    with pytest.raises(ValueError):
        build_rectangular_mesh(strike=0.0, dip=45.0, center=(0, 0, 0), i_elements=2, i_length=0, j_elements=2, j_length=10)
    with pytest.raises(ValueError):
        build_rectangular_mesh(strike=0.0, dip=45.0, center=(0, 0), i_elements=2, i_length=10, j_elements=2, j_length=10)
    with pytest.raises(TypeError):
        build_rectangular_mesh(strike=np.nan, dip=45.0, center=(0, 0, 0), i_elements=2, i_length=10, j_elements=2, j_length=10)


def test_trimesh3d_metadata_and_dict_roundtrip():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]])
    faces = np.array([[0, 1, 2]])

    # Backward compatibility: default metadata is empty dict
    default_mesh = Trimesh3d(vertices=verts, faces=faces)
    assert default_mesh.metadata == {}

    # Custom metadata with NumPy scalars/arrays
    meta = {
        "id": "g_abc123",
        "name": "Plane 1 (PCA)",
        "strike": np.float64(45.5),
        "inliers": np.int64(10),
        "centroid": np.array([1.0, 2.0, 3.0]),
        "nested": {"rmse": np.float32(0.25)},
    }
    mesh = Trimesh3d(vertices=verts, faces=faces, metadata=meta)
    as_dict = mesh.to_dict()
    assert isinstance(as_dict["strike"], float)
    assert isinstance(as_dict["inliers"], int)
    assert as_dict["centroid"] == [1.0, 2.0, 3.0]
    assert np.allclose(as_dict["vertices"], verts)
    assert as_dict["faces"] == [[0, 1, 2]]
    json.dumps(as_dict)  # Must be strictly JSON-serializable

    reloaded = Trimesh3d.from_dict(as_dict)
    assert np.allclose(reloaded.vertices, verts)
    assert np.array_equal(reloaded.faces, faces)
    assert reloaded.metadata["id"] == "g_abc123"
    assert reloaded.metadata["name"] == "Plane 1 (PCA)"
    assert reloaded.metadata["strike"] == 45.5
    assert reloaded.metadata["inliers"] == 10
    assert reloaded.metadata["centroid"] == [1.0, 2.0, 3.0]

    # Nested "metadata" dict style
    nested_dict = {
        "vertices": verts.tolist(),
        "faces": faces.tolist(),
        "metadata": {"name": "Nested"},
    }
    reloaded_nested = Trimesh3d.from_dict(nested_dict)
    assert reloaded_nested.metadata == {"name": "Nested"}

    # Empty arrays handled cleanly
    empty_mesh = Trimesh3d.from_dict({"vertices": [], "faces": []})
    assert empty_mesh.vertices.shape == (0, 3)
    assert empty_mesh.faces.shape == (0, 3)

    # Validation errors
    with pytest.raises(ValueError):
        Trimesh3d.from_dict({"vertices": verts.tolist()})
    with pytest.raises(ValueError):
        Trimesh3d.from_dict({"vertices": [[0, 1]], "faces": faces.tolist()})
    with pytest.raises(ValueError):
        Trimesh3d.from_dict({"vertices": verts.tolist(), "faces": [[0, 1]]})


def test_save_and_load_surfaces_json(tmp_path):
    s1 = Trimesh3d(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        faces=[[0, 1, 2]],
        metadata={"name": "S1", "geom_type": "plane", "dip": 30.0},
    )
    s2 = Trimesh3d(
        vertices=[[1, 1, 1], [2, 1, 1], [1, 2, 1], [2, 2, 1]],
        faces=[[0, 1, 2], [1, 3, 2]],
        metadata={"name": "S2", "geom_type": "surface", "method": "rbf"},
    )

    out_file = tmp_path / "nested" / "surfaces.json"
    saved = save_surfaces_to_json([s1, s2], out_file)
    assert saved == out_file
    assert out_file.is_file()

    loaded = load_surfaces_from_json(out_file)
    assert len(loaded) == 2
    assert np.allclose(loaded[0].vertices, s1.vertices)
    assert np.array_equal(loaded[0].faces, s1.faces)
    assert loaded[0].metadata == s1.metadata
    assert np.allclose(loaded[1].vertices, s2.vertices)
    assert np.array_equal(loaded[1].faces, s2.faces)
    assert loaded[1].metadata == s2.metadata

    # Single surface dict JSON
    single_file = tmp_path / "single.json"
    single_file.write_text(json.dumps(s1.to_dict()), encoding="utf-8")
    loaded_single = load_surfaces_from_json(single_file)
    assert len(loaded_single) == 1
    assert np.allclose(loaded_single[0].vertices, s1.vertices)
    assert loaded_single[0].metadata["name"] == "S1"

    # Raw JSON list
    list_file = tmp_path / "list.json"
    list_file.write_text(json.dumps([s1.to_dict(), s2.to_dict()]), encoding="utf-8")
    loaded_list = load_surfaces_from_json(list_file)
    assert len(loaded_list) == 2

    # Unsupported future version
    future_file = tmp_path / "future.json"
    future_file.write_text(
        json.dumps({"version": SURFACE_EXPORT_VERSION + 99, "surfaces": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="version"):
        load_surfaces_from_json(future_file)

    # Invalid structure
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_surfaces_from_json(bad_file)

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_surfaces_from_json(tmp_path / "does_not_exist.json")
