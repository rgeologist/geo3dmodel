"""Unit tests for explicit simplex-by-simplex geo3dmodel.manual_surface."""

from collections import Counter

import numpy as np
import pytest

from geo3dmodel.geometry3d import (
    ManualSurfaceError,
    ManualSurfaceResult,
    build_manual_surface,
    load_surfaces_from_json,
    save_surfaces_to_json,
    validate_and_add_tetrahedron,
    validate_and_add_triangle,
)


def _assert_manifold_consistent(faces: np.ndarray, *, closed: bool) -> None:
    directed = Counter()
    undirected = Counter()
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        assert len({a, b, c}) == 3, f"Degenerate triangle {f}"
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            undirected[(min(u, v), max(u, v))] += 1

    assert all(cnt == 1 for cnt in directed.values()), f"Duplicate half-edge: {directed}"
    if closed:
        assert all(cnt == 2 for cnt in undirected.values()), f"Non-closed edge: {undirected}"
        assert all(directed[(v, u)] == 1 for (u, v) in directed), "Inconsistent winding"
    else:
        assert all(cnt in (1, 2) for cnt in undirected.values()), f"Non-manifold edge: {undirected}"


def _tet_vol(pts: np.ndarray, t) -> float:
    a, b, c, d = [pts[i] for i in t]
    return abs(float(np.linalg.det(np.column_stack((b - a, c - a, d - a))))) / 6.0


def test_validation_and_empty_inputs():
    with pytest.raises(ValueError, match="topology"):
        build_manual_surface(np.zeros((4, 3)), topology="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        build_manual_surface(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        build_manual_surface(np.array([[0.0, 0.0, np.nan]]))

    empty = build_manual_surface(np.zeros((5, 3)), [], topology="open")
    assert empty.vertices.shape == (0, 3)
    assert empty.faces.shape == (0, 3)
    assert empty.simplices == ()
    assert empty.point_indices == ()
    assert empty.area == 0.0
    assert empty.volume == 0.0
    assert not empty.watertight


def test_open_triangle_by_triangle_rules():
    pts = np.array([
        [0.0, 0.0, 0.0],  # 0
        [1.0, 0.0, 0.0],  # 1
        [0.0, 1.0, 0.0],  # 2
        [1.0, 1.0, 0.2],  # 3
        [2.0, 0.0, 0.0],  # 4
        [0.5, 0.0, 0.0],  # 5 (collinear with 0, 1)
        [5.0, 5.0, 0.0],  # 6 (far disconnected)
        [6.0, 5.0, 0.0],  # 7
        [5.0, 6.0, 0.0],  # 8
    ])

    # Collinear 1st triangle rejected
    with pytest.raises(ManualSurfaceError, match="collinear"):
        validate_and_add_triangle(pts, [], [0, 1, 5])

    # 1st triangle succeeds
    faces = validate_and_add_triangle(pts, [], [0, 1, 2])
    assert len(faces) == 1

    # Disconnected triangle (0 shared or 1 shared vertex) rejected
    with pytest.raises(ManualSurfaceError, match="boundary edge"):
        validate_and_add_triangle(pts, faces, [6, 7, 8])
    with pytest.raises(ManualSurfaceError, match="boundary edge"):
        validate_and_add_triangle(pts, faces, [1, 4, 6])

    # Duplicate triangle rejected
    with pytest.raises(ManualSurfaceError, match="already exists"):
        validate_and_add_triangle(pts, faces, [2, 0, 1])

    # 2nd triangle sharing edge (1, 2) + new pt 3 succeeds regardless of click order
    res2 = build_manual_surface(pts, [[0, 1, 2], [1, 2, 3]], topology="open")
    assert len(res2.faces) == 2
    _assert_manifold_consistent(res2.faces, closed=False)
    res2_alt = build_manual_surface(pts, [[0, 1, 2], [3, 2, 1]], topology="open")
    _assert_manifold_consistent(res2_alt.faces, closed=False)

    # 3rd triangle attached to interior edge (1, 2) already shared by 2 triangles rejected
    with pytest.raises(ManualSurfaceError, match="already shared by 2 triangles"):
        validate_and_add_triangle(pts, res2.simplices, [1, 2, 4])

    # Bridging 2 existing boundary edges around a corner (1, 3, 4 and 1, 4) works
    res3 = build_manual_surface(pts, [[0, 1, 2], [1, 2, 3], [1, 3, 4]], topology="open")
    assert len(res3.faces) == 3
    _assert_manifold_consistent(res3.faces, closed=False)

    # Verify closing a corner with 3 existing vertices (sharing 2 open boundary edges)
    corner_pts = np.array([
        [0.0, 0.0, 0.0],   # 0 (center)
        [1.0, 0.0, 0.0],   # 1
        [0.0, 1.0, 0.0],   # 2
        [-1.0, -0.5, 0.0], # 3
    ])
    fan = build_manual_surface(
        corner_pts,
        [[0, 1, 2], [0, 2, 3], [0, 3, 1]],
        topology="open",
    )
    assert len(fan.faces) == 3
    _assert_manifold_consistent(fan.faces, closed=False)


def test_closed_tetrahedron_by_tetrahedron_rules_and_concave_hull():
    pts = np.array([
        [0.0, 0.0, 0.0],   # 0
        [2.0, 0.0, 0.0],   # 1
        [0.0, 2.0, 0.0],   # 2
        [0.0, 0.0, 2.0],   # 3
        [2.0, 2.0, 2.0],   # 4 (outside face (1,2,3))
        [0.3, 0.3, 0.3],   # 5 (inward inside tet 1)
        [-2.0, 0.5, 0.5],  # 6 (outside face (0,2,3) -> makes concave L-shape)
        [0.5, -2.0, 0.5],  # 7 (outside face (0,1,3))
        [1.0, 1.0, 0.0],   # 8 (coplanar with 0,1,2)
        [10.0, 0.0, 0.0],  # 9 (disconnected)
        [11.0, 0.0, 0.0],  # 10
        [10.0, 1.0, 0.0],  # 11
        [10.0, 0.0, 1.0],  # 12
    ])

    # Coplanar 1st tetrahedron rejected
    with pytest.raises(ManualSurfaceError, match="coplanar"):
        validate_and_add_tetrahedron(pts, [], [0, 1, 2, 8])

    # 1st tetrahedron succeeds
    tets1, b1 = validate_and_add_tetrahedron(pts, [], [0, 1, 2, 3])
    assert len(tets1) == 1
    assert len(b1) == 4

    # Disconnected tetrahedron rejected
    with pytest.raises(ManualSurfaceError, match="exposed triangular face"):
        validate_and_add_tetrahedron(pts, tets1, [9, 10, 11, 12])

    # Inward 4th point rejected
    with pytest.raises(ManualSurfaceError, match="inward side"):
        validate_and_add_tetrahedron(pts, tets1, [1, 2, 3, 5])

    # Duplicate tetrahedron rejected
    with pytest.raises(ManualSurfaceError, match="already exists"):
        validate_and_add_tetrahedron(pts, tets1, [3, 2, 1, 0])

    # 2nd outward tetrahedron cancels internal face (1,2,3) -> 6 outer faces, additive volume
    res2 = build_manual_surface(
        pts,
        [[0, 1, 2, 3], [1, 2, 3, 4]],
        topology="closed",
    )
    assert isinstance(res2, ManualSurfaceResult)
    assert res2.watertight
    assert len(res2.faces) == 6
    assert np.isclose(
        res2.volume,
        _tet_vol(pts, (0, 1, 2, 3)) + _tet_vol(pts, (1, 2, 3, 4)),
        atol=1e-9,
    )
    _assert_manifold_consistent(res2.faces, closed=True)

    # Attaching to now-interior face (1,2,3) rejected
    with pytest.raises(ManualSurfaceError, match="interior face"):
        validate_and_add_tetrahedron(pts, res2.simplices, [1, 2, 3, 6])

    # Add 3rd and 4th outward tetrahedra forming a non-convex multi-branch hull
    res4 = build_manual_surface(
        pts,
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [0, 2, 3, 6],
            [0, 1, 3, 7],
        ],
        topology="closed",
    )
    assert res4.watertight
    assert len(res4.faces) == 10  # 4*4 - 2*3 interior faces
    expected_vol = sum(_tet_vol(pts, t) for t in res4.simplices)
    assert np.isclose(res4.volume, expected_vol, atol=1e-9)
    _assert_manifold_consistent(res4.faces, closed=True)


def test_closed_overlap_rejection():
    # Two adjacent tetrahedra where a 3rd tet shares a face on the outward side
    # but has its 4th vertex positioned inside the 1st tetrahedron / piercing a face
    pts = np.array([
        [0.0, 0.0, 0.0],  # 0
        [2.0, 0.0, 0.0],  # 1
        [0.0, 2.0, 0.0],  # 2
        [0.0, 0.0, 2.0],  # 3
        [2.0, 2.0, 2.0],  # 4
        [0.1, 0.1, 0.1],  # 5 strictly inside tet (0,1,2,3), outside face (1,2,4)? No -> test piercing
        [-0.2, 0.4, 0.4], # 6 outside (0,2,3)
    ])
    tets, _ = validate_and_add_tetrahedron(pts, [], [0, 1, 2, 3])
    tets, _ = validate_and_add_tetrahedron(pts, tets, [1, 2, 3, 4])
    # Point 6 is on the outward side of (1,2,4)? Wait: let's check segment piercing directly
    # Place point 7 across tet0 from face (1,2,4)
    pts_pierce = np.vstack([pts, [[0.2, 0.2, 0.2]]])
    with pytest.raises(ManualSurfaceError):
        validate_and_add_tetrahedron(pts_pierce, tets, [1, 2, 4, 7])


def test_compact_vertices_and_json_roundtrip(tmp_path):
    pts = np.array([
        [99.0, 99.0, 99.0],  # 0 unused
        [0.0, 0.0, 0.0],     # 1
        [1.0, 0.0, 0.0],     # 2
        [0.0, 1.0, 0.0],     # 3
        [0.0, 0.0, 1.0],     # 4
        [88.0, 88.0, 88.0],  # 5 unused
    ])
    res = build_manual_surface(pts, [[1, 2, 3, 4]], topology="closed")
    assert set(res.point_indices) == {1, 2, 3, 4}
    assert res.vertices.shape == (4, 3)
    assert np.allclose(res.vertices, pts[list(res.point_indices)])

    tm = res.to_trimesh3d(extra_metadata={"id": "manual_1", "name": "Picked Tet"})
    assert tm.metadata["geom_type"] == "manual_surface"
    assert len(tm.metadata["simplices"]) == 1
    assert set(tm.metadata["simplices"][0]) == {1, 2, 3, 4}
    assert set(tm.metadata["point_indices"]) == {1, 2, 3, 4}
    assert tm.metadata["watertight"] is True

    out = tmp_path / "manual.json"
    save_surfaces_to_json([tm], out)
    loaded = load_surfaces_from_json(out)
    assert len(loaded) == 1
    assert np.allclose(loaded[0].vertices, res.vertices)
    assert np.array_equal(loaded[0].faces, res.faces)
    assert set(loaded[0].metadata["simplices"][0]) == {1, 2, 3, 4}
