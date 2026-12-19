"""Explicit simplex-by-simplex manual surface construction.

Builds open manifold triangle surfaces and closed watertight tetrahedral hulls
from an explicit sequence of user-picked simplices:

- ``topology="open"``:
  - 1st simplex: 3 non-collinear points forming the initial triangle.
  - Subsequent simplices: 3 points sharing at least one open boundary edge
    (2 vertices) with an existing triangle, plus a 3rd vertex (either new or
    existing to bridge a corner/hole). Each new triangle is automatically
    oriented to match opposite half-edge winding with every matched boundary
    edge.

- ``topology="closed"``:
  - 1st simplex: 4 non-coplanar points forming an outward-oriented watertight
    tetrahedron.
  - Subsequent simplices: 4 points sharing at least one exposed outer
    triangular face (3 vertices) with an existing tetrahedron, with the 4th
    point strictly on the outward side of every matched outer face and without
    overlapping the existing hull. Shared internal faces cancel automatically
    to keep a watertight 2-manifold boundary with exact additive volume.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from .geometry3d import Trimesh3d

Topology = Literal["open", "closed"]

_EPS_AREA = 1e-12
_EPS_VOL = 1e-12
_EPS_OUTWARD = 1e-9
_EPS_BARY = 1e-7
_EPS_SEG = 1e-7


class ManualSurfaceError(ValueError):
    """Raised when a picked triangle or tetrahedron violates topology or geometry rules."""


@dataclass(frozen=True)
class ManualSurfaceResult:
    """Result of explicit simplex-by-simplex manual surface construction.

    Attributes:
        vertices: Compact ``(K, 3)`` float64 array of unique referenced vertices
            in first-appearance order.
        faces: ``(M, 3)`` int64 boundary triangle array indexed into ``vertices``
            (``0..K-1``), consistently / outward oriented.
        simplices: Validated simplices in the caller's original point-index
            space (3-tuples for ``"open"``, 4-tuples for ``"closed"``).
        point_indices: Length-``K`` tuple mapping compact vertex index ``0..K-1``
            back to the caller's original point index.
        topology: ``"open"`` or ``"closed"``.
        area: Total boundary surface area.
        volume: Enclosed volume when ``topology == "closed"`` and watertight,
            else ``0.0``.
        watertight: ``True`` if the boundary is a closed 2-manifold where every
            undirected edge has exactly two opposite directed half-edges.
    """

    vertices: np.ndarray
    faces: np.ndarray
    simplices: Tuple[Tuple[int, ...], ...]
    point_indices: Tuple[int, ...]
    topology: Topology
    area: float
    volume: float
    watertight: bool

    def to_trimesh3d(
        self, extra_metadata: Optional[Dict[str, Any]] = None
    ) -> "Trimesh3d":
        """Convert this result to a ``Trimesh3d`` carrying manual metadata."""
        from .geometry3d import Trimesh3d

        meta: Dict[str, Any] = {
            "geom_type": "manual_surface",
            "topology": self.topology,
            "point_indices": list(self.point_indices),
            "simplices": [list(s) for s in self.simplices],
            "area": float(self.area),
            "volume": float(self.volume),
            "watertight": bool(self.watertight),
        }
        if extra_metadata:
            meta.update(extra_metadata)
        return Trimesh3d(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            metadata=meta,
        )


def _validate_points_and_topology(
    points: Sequence[Sequence[float]] | np.ndarray,
    topology: Topology,
) -> np.ndarray:
    if topology not in ("open", "closed"):
        raise ValueError(
            f"Invalid topology {topology!r}; expected 'open' or 'closed'."
        )
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must contain only finite values.")
    return pts


def _triangle_normal(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> np.ndarray:
    return np.cross(v1 - v0, v2 - v0)


def _check_indices(
    n_points: int, indices: Sequence[int], expected: int, label: str
) -> Tuple[int, ...]:
    if len(indices) != expected:
        raise ManualSurfaceError(
            f"{label} requires exactly {expected} distinct points, got {len(indices)}."
        )
    clean = tuple(int(i) for i in indices)
    if len(set(clean)) != expected:
        raise ManualSurfaceError(
            f"{label} points must all be distinct."
        )
    for i in clean:
        if i < 0 or i >= n_points:
            raise ManualSurfaceError(
                f"Point index {i} is out of range [0, {n_points})."
            )
    return clean


def _is_watertight_manifold(faces: Sequence[Tuple[int, int, int]]) -> bool:
    if len(faces) < 4:
        return False
    undirected: Counter = Counter()
    directed: Counter = Counter()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            undirected[(min(u, v), max(u, v))] += 1
            directed[(u, v)] += 1
    return all(cnt == 2 for cnt in undirected.values()) and all(
        cnt == 1 and directed.get((v, u), 0) == 1
        for (u, v), cnt in directed.items()
    )


def _compute_metrics(
    pts: np.ndarray, faces: np.ndarray, topology: Topology
) -> Tuple[float, float, bool]:
    if len(faces) == 0:
        return 0.0, 0.0, False

    v0 = pts[faces[:, 0]]
    v1 = pts[faces[:, 1]]
    v2 = pts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))

    face_tuples = [(int(f[0]), int(f[1]), int(f[2])) for f in faces]
    watertight = _is_watertight_manifold(face_tuples)

    volume = 0.0
    if topology == "closed" and watertight:
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        volume = abs(signed_vol)

    return area, volume, watertight


def validate_and_add_triangle(
    points_all: np.ndarray,
    existing_faces: Sequence[Tuple[int, int, int]],
    tri_indices: Sequence[int],
) -> List[Tuple[int, int, int]]:
    """Validate and append one triangle to an open manifold surface.

    Args:
        points_all: ``(N, 3)`` array of all available 3D points.
        existing_faces: Previously accepted oriented triangles (global indices).
        tri_indices: 3 distinct point indices defining the candidate triangle.

    Returns:
        New list of oriented triangles including the appended triangle.

    Raises:
        ManualSurfaceError: If the triangle is degenerate, duplicate,
            disconnected, attaches to an interior edge, or has conflicting
            boundary orientations.
    """
    pts = np.asarray(points_all, dtype=np.float64)
    p0, p1, p2 = _check_indices(len(pts), tri_indices, 3, "Triangle")

    n = _triangle_normal(pts[p0], pts[p1], pts[p2])
    if 0.5 * float(np.linalg.norm(n)) <= _EPS_AREA:
        raise ManualSurfaceError(
            "Picked points are collinear and cannot form a triangle."
        )

    if not existing_faces:
        return [(p0, p1, p2)]

    cand_set = frozenset((p0, p1, p2))
    for f in existing_faces:
        if frozenset(f) == cand_set:
            raise ManualSurfaceError(
                "This triangle already exists in the surface."
            )

    edge_owners: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for a, b, c in existing_faces:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edge_owners.setdefault(key, []).append((u, v))

    cand_edges = [
        (p0, p1),
        (p1, p2),
        (p2, p0),
    ]
    matched_orientations: List[Tuple[int, int, int]] = []
    for x, y in cand_edges:
        key = (min(x, y), max(x, y))
        owners = edge_owners.get(key)
        if not owners:
            continue
        if len(owners) >= 2:
            raise ManualSurfaceError(
                "Selected edge is already shared by 2 triangles; pick 2 points on an open boundary edge."
            )
        # Single owner with directed half-edge (u, v); new triangle must use (v, u, w)
        u, v = owners[0]
        w = next(idx for idx in (p0, p1, p2) if idx != u and idx != v)
        matched_orientations.append((v, u, w))

    if not matched_orientations:
        raise ManualSurfaceError(
            "New triangle must share an open boundary edge (2 points) with an existing triangle."
        )

    # Canonicalize cyclic rotations to check orientation consistency
    def _cyclic(t: Tuple[int, int, int]) -> Tuple[int, int, int]:
        m = min(t)
        i = t.index(m)
        return (t[i], t[(i + 1) % 3], t[(i + 2) % 3])

    base_cyclic = _cyclic(matched_orientations[0])
    for ori in matched_orientations[1:]:
        if _cyclic(ori) != base_cyclic:
            raise ManualSurfaceError(
                "Selected boundary edges have conflicting orientations."
            )

    return [*existing_faces, matched_orientations[0]]


def _oriented_tet_faces(
    pts: np.ndarray, t4: Tuple[int, int, int, int]
) -> List[Tuple[int, int, int]]:
    """Return the 4 strictly outward-oriented triangular faces of a tetrahedron."""
    a, b, c, d = t4
    n_base = _triangle_normal(pts[a], pts[b], pts[c])
    if float(np.dot(pts[d] - pts[a], n_base)) > 0.0:
        b, c = c, b
    return [
        (a, b, c),
        (b, a, d),
        (c, b, d),
        (a, c, d),
    ]


def _canonical_tet(
    pts: np.ndarray, t4: Tuple[int, int, int, int]
) -> Tuple[int, int, int, int]:
    a, b, c, d = t4
    n_base = _triangle_normal(pts[a], pts[b], pts[c])
    if float(np.dot(pts[d] - pts[a], n_base)) > 0.0:
        return (a, c, b, d)
    return (a, b, c, d)


def _extract_tet_boundary(
    pts: np.ndarray, tets: Sequence[Tuple[int, int, int, int]]
) -> List[Tuple[int, int, int]]:
    """Extract surviving outward-oriented boundary faces after canceling internal pairs."""
    face_map: Dict[frozenset, List[Tuple[int, int, int]]] = {}
    for t in tets:
        for f in _oriented_tet_faces(pts, t):
            key = frozenset(f)
            face_map.setdefault(key, []).append(f)
    return [owners[0] for owners in face_map.values() if len(owners) == 1]


def _point_strictly_inside_tet(
    p: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    tol: float = _EPS_BARY,
) -> bool:
    """Return True if point ``p`` lies strictly inside tetrahedron ``(v0, v1, v2, v3)``."""
    mat = np.column_stack((v1 - v0, v2 - v0, v3 - v0))
    det = float(np.linalg.det(mat))
    if abs(det) <= 1e-18:
        return False
    try:
        w1, w2, w3 = np.linalg.solve(mat, p - v0)
    except np.linalg.LinAlgError:
        return False
    w0 = 1.0 - float(w1) - float(w2) - float(w3)
    return min(w0, float(w1), float(w2), float(w3)) > tol


def _segment_strictly_intersects_triangle(
    s0: np.ndarray,
    s1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    tol: float = _EPS_SEG,
) -> bool:
    """Moller-Trumbore strict open-segment vs open-triangle intersection test."""
    d = s1 - s0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) <= 1e-15:
        return False
    f = 1.0 / a
    s = s0 - v0
    u = f * float(np.dot(s, h))
    if u <= tol or u >= 1.0 - tol:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v <= tol or (u + v) >= 1.0 - tol:
        return False
    t = f * float(np.dot(e2, q))
    return tol < t < 1.0 - tol


def validate_and_add_tetrahedron(
    points_all: np.ndarray,
    existing_tets: Sequence[Tuple[int, int, int, int]],
    tet_indices: Sequence[int],
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int]]]:
    """Validate and attach one tetrahedron to a closed watertight hull.

    Args:
        points_all: ``(N, 3)`` array of all available 3D points.
        existing_tets: Previously accepted tetrahedra (global indices).
        tet_indices: 4 distinct point indices defining the candidate tetrahedron.

    Returns:
        ``(new_tets, new_boundary_faces)`` in global index space.

    Raises:
        ManualSurfaceError: If the tetrahedron is coplanar, duplicate,
            disconnected, attaches to an interior face, points inward, overlaps
            the existing hull, or creates a non-manifold edge.
    """
    pts = np.asarray(points_all, dtype=np.float64)
    raw = _check_indices(len(pts), tet_indices, 4, "Tetrahedron")
    p0, p1, p2, p3 = raw

    mat = np.column_stack((pts[p1] - pts[p0], pts[p2] - pts[p0], pts[p3] - pts[p0]))
    vol = abs(float(np.linalg.det(mat))) / 6.0
    if vol <= _EPS_VOL:
        raise ManualSurfaceError(
            "The 4 picked points are coplanar and cannot form a tetrahedron."
        )

    t_new = _canonical_tet(pts, raw)
    if not existing_tets:
        return [t_new], _oriented_tet_faces(pts, t_new)

    new_set = frozenset(t_new)
    for t_old in existing_tets:
        if frozenset(t_old) == new_set:
            raise ManualSurfaceError(
                "This tetrahedron already exists in the hull."
            )

    face_counts: Counter = Counter()
    face_oriented: Dict[frozenset, Tuple[int, int, int]] = {}
    for t_old in existing_tets:
        for f in _oriented_tet_faces(pts, t_old):
            key = frozenset(f)
            face_counts[key] += 1
            face_oriented[key] = f

    cur_boundary = {k: f for k, f in face_oriented.items() if face_counts[k] == 1}

    matched_keys: List[frozenset] = []
    for f in _oriented_tet_faces(pts, t_new):
        key = frozenset(f)
        cnt = face_counts.get(key, 0)
        if cnt >= 2:
            raise ManualSurfaceError(
                "Those 3 points form an interior face already shared by 2 tetrahedra; "
                "pick 3 points on an exposed outer face."
            )
        if cnt == 1:
            matched_keys.append(key)

    if not matched_keys:
        raise ManualSurfaceError(
            "New tetrahedron must share an exposed triangular face (3 points) "
            "with an existing tetrahedron."
        )

    # Every matched outer face must see the opposite 4th vertex strictly on its outward side
    for key in matched_keys:
        fa, fb, fc = cur_boundary[key]
        opp = next(idx for idx in t_new if idx not in key)
        n = _triangle_normal(pts[fa], pts[fb], pts[fc])
        n_len = float(np.linalg.norm(n))
        if n_len <= 1e-18:
            continue
        if float(np.dot(pts[opp] - pts[fa], n)) <= _EPS_OUTWARD * n_len:
            raise ManualSurfaceError(
                "The 4th point lies on the inward side of the selected face and would "
                "overlap the existing hull. Pick a point outside that face."
            )

    # Non-overlap checks against existing tetrahedra & boundary faces
    new_centroid = np.mean(pts[list(t_new)], axis=0)
    existing_verts = {idx for t_old in existing_tets for idx in t_old}
    new_only_verts = [idx for idx in t_new if idx not in existing_verts]

    for t_old in existing_tets:
        ov0, ov1, ov2, ov3 = pts[t_old[0]], pts[t_old[1]], pts[t_old[2]], pts[t_old[3]]
        if _point_strictly_inside_tet(new_centroid, ov0, ov1, ov2, ov3):
            raise ManualSurfaceError("New tetrahedron overlaps the existing hull.")
        for vi in new_only_verts:
            if _point_strictly_inside_tet(pts[vi], ov0, ov1, ov2, ov3):
                raise ManualSurfaceError("New tetrahedron overlaps the existing hull.")

    nv0, nv1, nv2, nv3 = pts[t_new[0]], pts[t_new[1]], pts[t_new[2]], pts[t_new[3]]
    for vi in existing_verts - new_set:
        if _point_strictly_inside_tet(pts[vi], nv0, nv1, nv2, nv3):
            raise ManualSurfaceError("New tetrahedron overlaps the existing hull.")

    # Check edges of t_new against non-adjacent existing boundary faces
    t_new_edges = [
        (t_new[i], t_new[j])
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    for ea, eb in t_new_edges:
        sa, sb = pts[ea], pts[eb]
        for bkey, (fa, fb, fc) in cur_boundary.items():
            if ea in bkey or eb in bkey:
                continue
            if _segment_strictly_intersects_triangle(sa, sb, pts[fa], pts[fb], pts[fc]):
                raise ManualSurfaceError("New tetrahedron overlaps the existing hull.")

    new_tets = [*existing_tets, t_new]
    new_boundary = _extract_tet_boundary(pts, new_tets)
    if not _is_watertight_manifold(new_boundary):
        raise ManualSurfaceError(
            "Adding this tetrahedron would create a non-manifold edge on the hull boundary."
        )

    return new_tets, new_boundary


def build_manual_surface(
    points: Sequence[Sequence[float]] | np.ndarray,
    simplices: Sequence[Sequence[int]] = (),
    *,
    topology: Topology = "open",
) -> ManualSurfaceResult:
    """Replay and validate explicit simplices into a compact manual surface mesh.

    Args:
        points: ``(N, 3)`` array-like of finite 3D point coordinates.
        simplices: Ordered sequence of picked triangles (3 indices each for
            ``topology="open"``) or tetrahedra (4 indices each for
            ``topology="closed"``) referencing rows of ``points``.
        topology: ``"open"`` for triangle-by-triangle open surfaces or
            ``"closed"`` for tetrahedron-by-tetrahedron closed watertight hulls.

    Returns:
        ``ManualSurfaceResult`` with compact ``vertices``, remapped boundary
        ``faces``, validated ``simplices``, ``point_indices``, and metrics.

    Raises:
        ValueError: On invalid ``points`` shape/values or unknown ``topology``.
        ManualSurfaceError: If any simplex violates the construction rules.
    """
    pts = _validate_points_and_topology(points, topology)
    simp_list = [tuple(int(i) for i in s) for s in simplices]

    if not simp_list:
        return ManualSurfaceResult(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            simplices=(),
            point_indices=(),
            topology=topology,
            area=0.0,
            volume=0.0,
            watertight=False,
        )

    if topology == "open":
        faces_global: List[Tuple[int, int, int]] = []
        for s in simp_list:
            faces_global = validate_and_add_triangle(pts, faces_global, s)
        validated_simplices: Tuple[Tuple[int, ...], ...] = tuple(faces_global)
        boundary_global = faces_global
    else:
        tets_global: List[Tuple[int, int, int, int]] = []
        boundary_global = []
        for s in simp_list:
            tets_global, boundary_global = validate_and_add_tetrahedron(
                pts, tets_global, s
            )
        validated_simplices = tuple(tets_global)

    # Compact referenced vertices in first-appearance order
    remap: Dict[int, int] = {}
    point_indices: List[int] = []
    for s in validated_simplices:
        for idx in s:
            if idx not in remap:
                remap[idx] = len(point_indices)
                point_indices.append(idx)

    compact_verts = pts[point_indices].copy()
    compact_faces = np.array(
        [[remap[a], remap[b], remap[c]] for a, b, c in boundary_global],
        dtype=np.int64,
    )
    area, volume, watertight = _compute_metrics(compact_verts, compact_faces, topology)

    return ManualSurfaceResult(
        vertices=compact_verts,
        faces=compact_faces,
        simplices=validated_simplices,
        point_indices=tuple(point_indices),
        topology=topology,
        area=area,
        volume=volume,
        watertight=watertight,
    )
