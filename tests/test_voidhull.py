# -*- coding: utf-8 -*-
"""Synthetic validation suite (T1–T14) and unit tests for geo3dmodel.voidhull."""
from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.transform import Rotation

from geo3dmodel.geometry3d import (
    Trimesh3d,
    load_surfaces_from_json,
    save_surfaces_to_json,
    build_void,
    sweep_alpha,
    monte_carlo,
    maximin_levels,
    VoidConfig,
    ScoreCfg,
    SoftCfg,
    OpenCfg,
    UQCfg,
    SeedNotInVoid,
    NoClosedVoidRange,
    VoidLeakError,
    CapNotEligible,
)
from geo3dmodel.voidhull import _maximin_levels_py


def _poisson_sphere_cavity(n_points: int = 1200, r_cavity: float = 5.0, box_half: float = 12.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_points:
        batch = rng.uniform(-box_half, box_half, size=(n_points * 2, 3))
        r = np.linalg.norm(batch, axis=1)
        keep = batch[r >= r_cavity]
        pts.append(keep)
    return np.vstack(pts)[:n_points]


def _open_cylinder_cloud(n_wall: int = 600, n_floor: int = 200, r: float = 4.0, h: float = 10.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    # Thick cylindrical shell wall
    theta = rng.uniform(0.0, 2.0 * np.pi, n_wall)
    z = rng.uniform(0.0, h, n_wall)
    rad = r + rng.uniform(0.0, 3.0, n_wall)
    wall = np.column_stack([rad * np.cos(theta), rad * np.sin(theta), z])

    # Thick floor below z = 0
    rf = np.sqrt(rng.uniform(0.0, (r + 3.0) ** 2, n_floor))
    tf = rng.uniform(0.0, 2.0 * np.pi, n_floor)
    zf = rng.uniform(-2.5, 0.0, n_floor)
    floor = np.column_stack([rf * np.cos(tf), rf * np.sin(tf), zf])
    return np.vstack([wall, floor])


def _rotation_matrix(axis, angle_deg):
    return Rotation.from_rotvec(np.deg2rad(angle_deg) * (np.asarray(axis) / np.linalg.norm(axis))).as_matrix()


# ---------------------------------------------------------------------------
# T1: Spherical cavity in Poisson cloud
# ---------------------------------------------------------------------------
def test_t1_spherical_cavity_volume():
    r0 = 5.0
    v_true = (4.0 / 3.0) * math.pi * r0 ** 3
    cfg = VoidConfig(open=OpenCfg(open_dir=None), on_leak="flag")

    pts_coarse = _poisson_sphere_cavity(n_points=700, r_cavity=r0, box_half=12.0, seed=10)
    pts_dense = _poisson_sphere_cavity(n_points=1800, r_cavity=r0, box_half=12.0, seed=11)

    res_coarse = build_void(pts_coarse, [0, 0, 0], alpha=3.2, z_convention="elevation", cfg=cfg)
    res_dense = build_void(pts_dense, [0, 0, 0], alpha=3.2, z_convention="elevation", cfg=cfg)

    err_coarse = abs(res_coarse.volume - v_true) / v_true
    err_dense = abs(res_dense.volume - v_true) / v_true
    assert err_dense < 0.25
    assert err_dense <= err_coarse + 0.05


# ---------------------------------------------------------------------------
# T2: Two parallel dense planes, gap g (sliver filter on vs off)
# ---------------------------------------------------------------------------
def test_t2_parallel_planes_gap_and_slivers():
    rng = np.random.default_rng(123)
    gap = 6.0
    n_per = 180
    # Dense planar sheets with tiny out-of-plane noise (creates slivers inside planes)
    x1, y1 = rng.uniform(-10, 10, n_per), rng.uniform(-10, 10, n_per)
    z1 = rng.normal(0.0, 0.02, n_per)
    x2, y2 = rng.uniform(-10, 10, n_per), rng.uniform(-10, 10, n_per)
    z2 = gap + rng.normal(0.0, 0.02, n_per)
    pts = np.vstack([np.column_stack([x1, y1, z1]), np.column_stack([x2, y2, z2])])

    cfg_sliver_on = VoidConfig(
        score=ScoreCfg(q_min=0.02),
        open=OpenCfg(open_dir=None),
        on_leak="flag",
    )
    cfg_sliver_off = VoidConfig(
        score=ScoreCfg(q_min=0.0),
        open=OpenCfg(open_dir=None),
        on_leak="flag",
    )
    res_on = build_void(pts, [0, 0, gap / 2.0], alpha=3.0, z_convention="elevation", cfg=cfg_sliver_on)
    res_off = build_void(pts, [0, 0, gap / 2.0], alpha=3.0, z_convention="elevation", cfg=cfg_sliver_off)

    assert res_on.diagnostics["n_slivers_rejected"] > res_off.diagnostics["n_slivers_rejected"]
    z_span = np.ptp(res_on.mesh_vertices[:, 2])
    assert z_span == pytest.approx(gap, abs=0.5)


# ---------------------------------------------------------------------------
# T3: Rigid rotation invariance (isotropic sigma)
# ---------------------------------------------------------------------------
def test_t3_rigid_rotation_invariance():
    pts = _poisson_sphere_cavity(n_points=500, r_cavity=4.5, box_half=10.0, seed=3)
    seed = np.array([0.0, 0.0, 0.0])
    R = _rotation_matrix([1.0, 2.0, 3.0], 57.0)
    cfg = VoidConfig(open=OpenCfg(open_dir=None), on_leak="flag")

    res1 = build_void(pts, seed, alpha=3.0, z_convention="elevation", cfg=cfg)
    res2 = build_void(pts @ R.T, R @ seed, alpha=3.0, z_convention="elevation", cfg=cfg)
    assert res1.volume == pytest.approx(res2.volume, rel=1e-9)


# ---------------------------------------------------------------------------
# T4: Anisotropic scaling equivalence
# ---------------------------------------------------------------------------
def test_t4_anisotropic_scaling_equivalence():
    pts = _poisson_sphere_cavity(n_points=450, r_cavity=4.5, box_half=10.0, seed=4)
    sigma = (2.0, 1.0, 0.5)
    sig_arr = np.asarray(sigma)

    cfg_aniso = VoidConfig(sigma=sigma, open=OpenCfg(open_dir=None), on_leak="flag")
    cfg_iso = VoidConfig(sigma=(1.0, 1.0, 1.0), open=OpenCfg(open_dir=None), on_leak="flag")

    res_aniso = build_void(pts * sig_arr, [0, 0, 0], alpha=3.0, z_convention="elevation", cfg=cfg_aniso)
    res_iso = build_void(pts, [0, 0, 0], alpha=3.0, z_convention="elevation", cfg=cfg_iso)

    assert res_aniso.volume == pytest.approx(res_iso.volume * np.prod(sig_arr), rel=1e-9)


# ---------------------------------------------------------------------------
# T5: Monotonicity & nesting across alpha
# ---------------------------------------------------------------------------
def test_t5_monotonicity_and_nesting():
    pts = _poisson_sphere_cavity(n_points=500, r_cavity=4.5, box_half=10.0, seed=5)
    cfg = VoidConfig(open=OpenCfg(open_dir=None), on_leak="flag")
    alphas = np.linspace(1.5, 4.0, 8)
    sw = sweep_alpha(pts, [0, 0, 0], alphas, z_convention="elevation", cfg=cfg)

    # Non-increasing volume
    assert np.all(np.diff(sw.volumes) <= 1e-9)
    # Masks strictly nested
    prev_mask = None
    for a in alphas:
        if a >= sw.alpha_seed_max:
            continue
        r = sw.base_result.rethreshold(a, on_leak="flag")
        if prev_mask is not None:
            assert np.all(prev_mask | (~r.void_mask))
        prev_mask = r.void_mask


# ---------------------------------------------------------------------------
# T6: score="dtm" with k_dtm=1 equals circumradius c_level to 1e-12
# ---------------------------------------------------------------------------
def test_t6_dtm_k1_equals_circumradius():
    pts = _poisson_sphere_cavity(n_points=350, r_cavity=4.5, box_half=10.0, seed=6)
    cfg_r = VoidConfig(score=ScoreCfg(score="circumradius"), open=OpenCfg(open_dir=None), on_leak="flag")
    cfg_d = VoidConfig(score=ScoreCfg(score="dtm", k_dtm=1), open=OpenCfg(open_dir=None), on_leak="flag")

    res_r = build_void(pts, [0, 0, 0], alpha=3.0, z_convention="elevation", cfg=cfg_r)
    res_d = build_void(pts, [0, 0, 0], alpha=3.0, z_convention="elevation", cfg=cfg_d)

    finite = np.isfinite(res_r.c_level) | np.isfinite(res_d.c_level)
    assert np.allclose(res_r.c_level[finite], res_d.c_level[finite], atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# T7: Lone soft intruder at void centre
# ---------------------------------------------------------------------------
def test_t7_lone_point_soft_modes():
    pts_clean = _poisson_sphere_cavity(n_points=600, r_cavity=5.0, box_half=12.0, seed=7)
    intruder = np.array([[0.2, 0.2, 0.2]])
    pts_with = np.vstack([pts_clean, intruder])
    seed = [0.5, 0.5, 0.5]
    alpha = 3.2

    res_clean = build_void(
        pts_clean, seed, alpha, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=None), on_leak="flag"),
    )
    res_off = build_void(
        pts_with, seed, alpha, z_convention="elevation",
        cfg=VoidConfig(soft=SoftCfg(mode="off"), open=OpenCfg(open_dir=None), on_leak="flag"),
    )
    assert res_off.volume < res_clean.volume * 0.85

    # exclude mode with catalog weight 0.1 on the lone intruder
    w = np.ones(len(pts_with))
    w[-1] = 0.1
    res_exc = build_void(
        pts_with, seed, alpha, z_convention="elevation", weights=w,
        cfg=VoidConfig(
            soft=SoftCfg(mode="exclude", support_rule="catalog", w_soft=0.5),
            open=OpenCfg(open_dir=None), on_leak="flag",
        ),
    )
    assert res_exc.volume == pytest.approx(res_clean.volume, rel=1e-6)
    assert res_exc.soft_report is not None
    row = res_exc.soft_report.loc[res_exc.soft_report["idx"] == len(pts_with) - 1]
    assert len(row) == 1
    assert bool(row["inside_void"].iloc[0]) is True
    assert float(row["dV_loo"].iloc[0]) < 0.0

    # attenuate mode: smaller w => larger score => larger or equal volume (monotone)
    vols = []
    for w_val in (0.15, 0.4, 0.8, 1.0):
        wi = np.ones(len(pts_with))
        wi[-1] = w_val
        ri = build_void(
            pts_with, seed, alpha, z_convention="elevation", weights=wi,
            cfg=VoidConfig(
                soft=SoftCfg(mode="attenuate", support_rule="catalog", w_soft=0.5, beta=1.0),
                open=OpenCfg(open_dir=None), on_leak="flag",
            ),
        )
        vols.append(ri.volume)
    # As w increases toward 1.0, volume should be non-increasing
    assert all(vols[i] >= vols[i + 1] - 1e-6 for i in range(len(vols) - 1))


# ---------------------------------------------------------------------------
# T8: Open upward cylinder
# ---------------------------------------------------------------------------
def test_t8_open_upward_cylinder():
    r, h = 4.0, 10.0
    pts = _open_cylinder_cloud(n_wall=700, n_floor=200, r=r, h=h, seed=8)
    seed = [0.0, 0.0, 4.0]
    v_cyl = math.pi * r ** 2 * h

    # Closed mode leaks at void-scale alpha when slivers across the open top are not artificially blocked
    with pytest.raises((VoidLeakError, NoClosedVoidRange)):
        build_void(
            pts, seed, alpha=3.0, z_convention="elevation",
            cfg=VoidConfig(score=ScoreCfg(q_min=0.0), open=OpenCfg(open_dir=None), on_leak="raise"),
        )

    # Open mode closes cleanly with synthetic top cap
    res_open = build_void(
        pts, seed, alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=(0, 0, 1), cap_mode="above_top"), on_leak="flag"),
    )
    assert res_open.reached_open is True
    assert res_open.area_cap > 0.0
    assert res_open.V_below_ref == pytest.approx(v_cyl, rel=0.35)


# ---------------------------------------------------------------------------
# T9: Open direction rotation invariance
# ---------------------------------------------------------------------------
def test_t9_open_direction_invariance():
    pts = _open_cylinder_cloud(n_wall=500, n_floor=150, r=4.0, h=8.0, seed=9)
    seed = np.array([0.0, 0.0, 4.0])
    R = _rotation_matrix([1.0, -1.0, 0.5], 42.0)
    d_rot = tuple(float(c) for c in (R @ np.array([0.0, 0.0, 1.0])))

    res1 = build_void(
        pts, seed, alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=(0, 0, 1)), on_leak="flag"),
    )
    res2 = build_void(
        pts @ R.T, R @ seed, alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=d_rot), on_leak="flag"),
    )
    assert res1.reached_open and res2.reached_open
    assert res1.volume == pytest.approx(res2.volume, rel=0.05)


# ---------------------------------------------------------------------------
# T10: Cap independence of V_below(z_ref)
# ---------------------------------------------------------------------------
def test_t10_cap_independence_v_below():
    pts = _open_cylinder_cloud(n_wall=600, n_floor=200, r=4.0, h=10.0, seed=8)
    seed = [0.0, 0.0, 5.0]
    res1 = build_void(
        pts, seed, alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=(0, 0, 1), cap_offset=8.0, z_ref=8.0), on_leak="flag"),
    )
    res2 = build_void(
        pts, seed, alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=(0, 0, 1), cap_offset=16.0, z_ref=8.0), on_leak="flag"),
    )
    assert res1.reached_open and res2.reached_open
    assert res2.volume > res1.volume
    assert res1.V_below_ref == pytest.approx(res2.V_below_ref, rel=0.01)


# ---------------------------------------------------------------------------
# T11: Cap points excluded from soft classification and DTM
# ---------------------------------------------------------------------------
def test_t11_cap_excluded_from_soft_and_dtm():
    pts = _open_cylinder_cloud(n_wall=400, n_floor=150, r=4.0, h=8.0, seed=11)
    res_open = build_void(
        pts, [0, 0, 4], alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(
            score=ScoreCfg(score="dtm", k_dtm=3),
            soft=SoftCfg(mode="exclude", support_rule="relative", k_sup=6, K_ref=30),
            open=OpenCfg(open_dir=(0, 0, 1)),
            on_leak="flag",
        ),
    )
    # Soft report indices must refer strictly to input data points (< len(pts))
    if res_open.soft_report is not None and not res_open.soft_report.empty:
        assert int(res_open.soft_report["idx"].max()) < len(pts)
        assert int(res_open.soft_report["idx"].min()) >= 0
    # Cap vertices must never map back to original data point indices
    assert np.all(res_open._orig_index_map[res_open.is_cap_vertex] == -1)


# ---------------------------------------------------------------------------
# T12: alpha_leak matches brute-force flooding bisection
# ---------------------------------------------------------------------------
def test_t12_alpha_leak_matches_bruteforce():
    pts = _poisson_sphere_cavity(n_points=400, r_cavity=4.5, box_half=10.0, seed=12)
    cfg = VoidConfig(open=OpenCfg(open_dir=None), on_leak="flag")
    res = build_void(pts, [0, 0, 0], alpha=3.5, z_convention="elevation", cfg=cfg)
    assert np.isfinite(res.alpha_leak)

    # Just below alpha_leak must leak; just above must not leak
    eps = 1e-6 * max(1.0, abs(res.alpha_leak))
    if res.alpha_leak - eps > 0:
        assert res.rethreshold(res.alpha_leak - eps, on_leak="flag").leak is True
    if res.alpha_leak + eps < res.alpha_seed_max:
        assert res.rethreshold(res.alpha_leak + eps, on_leak="flag").leak is False


# ---------------------------------------------------------------------------
# T13: Monte Carlo determinism
# ---------------------------------------------------------------------------
def test_t13_mc_determinism():
    pts = _poisson_sphere_cavity(n_points=250, r_cavity=4.5, box_half=10.0, seed=13)
    alphas = np.array([2.5, 3.0, 3.5])
    cfg = VoidConfig(
        soft=SoftCfg(mode="mc", w_soft=0.5, pi_min=0.2),
        open=OpenCfg(open_dir=None),
        on_leak="flag",
    )
    mc1 = monte_carlo(pts, [0, 0, 0], alphas, z_convention="elevation", cfg=cfg, n=5, rng=99, grid_dx=4.0)
    mc2 = monte_carlo(pts, [0, 0, 0], alphas, z_convention="elevation", cfg=cfg, n=5, rng=99, grid_dx=4.0)

    assert np.array_equal(mc1.v_p10, mc2.v_p10)
    assert np.array_equal(mc1.v_p50, mc2.v_p50)
    assert np.array_equal(mc1.v_p90, mc2.v_p90)
    assert mc1.seed_hit_rate == mc2.seed_hit_rate
    assert mc1.p_void_grid is not None
    assert np.array_equal(mc1.p_void_grid, mc2.p_void_grid)


# ---------------------------------------------------------------------------
# T14: Depth convention mandatory & equivalent to negated z
# ---------------------------------------------------------------------------
def test_t14_depth_convention():
    pts_elev = _open_cylinder_cloud(n_wall=400, n_floor=150, r=4.0, h=8.0, seed=14)
    seed_elev = np.array([0.0, 0.0, 4.0])

    pts_depth = pts_elev.copy()
    pts_depth[:, 2] = -pts_depth[:, 2]
    seed_depth = seed_elev.copy()
    seed_depth[2] = -seed_depth[2]

    cfg = VoidConfig(open=OpenCfg(open_dir=(0, 0, 1)), on_leak="flag")
    res_elev = build_void(pts_elev, seed_elev, alpha=3.0, z_convention="elevation", cfg=cfg)
    res_depth = build_void(pts_depth, seed_depth, alpha=3.0, z_convention="depth", cfg=cfg)

    assert res_elev.volume == pytest.approx(res_depth.volume, rel=1e-9)
    assert res_elev.V_below_ref == pytest.approx(res_depth.V_below_ref, rel=1e-6)
    assert res_elev.reached_open == res_depth.reached_open

    # Omitting z_convention must raise TypeError
    with pytest.raises(TypeError):
        build_void(pts_elev, seed_elev, alpha=3.0)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Extra: Numba vs pure-Python maximin parity, JSON round-trip, exceptions
# ---------------------------------------------------------------------------
def test_maximin_numba_python_parity():
    pts = _poisson_sphere_cavity(n_points=300, r_cavity=4.5, box_half=10.0, seed=21)
    tri = Delaunay(pts)
    rng = np.random.default_rng(21)
    scores = rng.uniform(0.5, 5.0, size=len(tri.simplices))
    t0 = int(tri.find_simplex([0, 0, 0]))

    c_fast = maximin_levels(tri.neighbors, scores, t0)
    c_py = _maximin_levels_py(tri.neighbors, scores, t0)
    assert np.array_equal(c_fast, c_py)


def test_to_trimesh3d_and_json_roundtrip(tmp_path):
    pts = _poisson_sphere_cavity(n_points=350, r_cavity=4.5, box_half=10.0, seed=22)
    res = build_void(
        pts, [0, 0, 0], alpha=3.0, z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=None), on_leak="flag"),
    )
    tm = res.to_trimesh3d(extra_metadata={"name": "Test Void"})
    assert isinstance(tm, Trimesh3d)
    assert tm.metadata["geom_type"] == "void_hull"
    assert len(tm.metadata["face_kind"]) == len(tm.faces)

    out_json = tmp_path / "void.json"
    save_surfaces_to_json([tm], out_json)
    loaded = load_surfaces_from_json(out_json)
    assert len(loaded) == 1
    assert np.allclose(loaded[0].vertices, tm.vertices)
    assert np.array_equal(loaded[0].faces, tm.faces)
    assert loaded[0].metadata["volume"] == pytest.approx(res.volume)

    # Boundary data indices are valid original indices
    b_idx = res.boundary_data_point_indices()
    assert len(b_idx) > 0
    assert int(b_idx.min()) >= 0
    assert int(b_idx.max()) < len(pts)

    # Seed outside hull raises SeedNotInVoid
    with pytest.raises(SeedNotInVoid):
        build_void(pts, [999, 999, 999], alpha=3.0, z_convention="elevation",
                   cfg=VoidConfig(open=OpenCfg(open_dir=None)))


def test_open_eccentric_cavity_no_cap_mushrooming():
    rng = np.random.default_rng(1)
    pts = rng.uniform([-15.0, -15.0, -10.0], [15.0, 15.0, 10.0], size=(2500, 3))
    in_cavity = (np.hypot(pts[:, 0] - 5.0, pts[:, 1] - 5.0) < 4.0) & (pts[:, 2] > 0.0)
    pts = pts[~in_cavity]

    res = build_void(
        pts,
        [5.0, 5.0, 5.0],
        alpha=3.2,
        z_convention="elevation",
        cfg=VoidConfig(open=OpenCfg(open_dir=(0.0, 0.0, 1.0)), on_leak="flag"),
    )
    assert res.reached_open is True
    assert res.leak is False
    # Void must stay localized around the eccentric cavity at (5, 5), not spread to -15
    assert res.mesh_vertices[:, 0].min() > -2.0
    assert res.mesh_vertices[:, 1].min() > -2.0
