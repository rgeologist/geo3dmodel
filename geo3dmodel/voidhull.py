# -*- coding: utf-8 -*-
"""Seeded 3D alpha-complement void extraction (``voidhull``).

Extracts the connected void containing a seed point from a 3D point cloud
(primarily hypocentre catalogues) as the face-adjacent union of Delaunay
tetrahedra whose score exceeds a threshold ``alpha``.

Key capabilities:
- Centroid conditioning and optional anisotropic scaling (``sigma``).
- Mandatory ``z_convention`` (``"elevation"`` or ``"depth"``).
- Circumradius and distance-to-measure (DTM) tetrahedron scoring.
- Sliver filtering via normalized tetrahedron quality ``q_t >= q_min``.
- Single-pass widest-path (maximin) flood yielding exact nested voids for
  all thresholds ``alpha``, ``alpha_leak``, ``alpha_seed_max``, and ``V(alpha)``.
- Numba-accelerated max-heap maximin loop with pure-Python fallback.
- Soft control points (``"off"``, ``"exclude"``, ``"attenuate"``, ``"mc"``)
  with leave-one-in intruder diagnostics (``soft_report``).
- Open-direction closure via a synthetic planar cap lattice excluded from
  soft classification and DTM queries, with cap-independent ``V_below_ref``.
- Self-contained Monte Carlo ``P(void | seed)`` and marching-cubes iso-surfaces.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree
import shapely
from shapely.geometry import MultiPoint, Point, Polygon

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    trimesh = None
    HAS_TRIMESH = False

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    njit = None
    HAS_NUMBA = False

try:
    from skimage.measure import marching_cubes
    HAS_SKIMAGE = True
except ImportError:
    marching_cubes = None
    HAS_SKIMAGE = False


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class VoidHullError(RuntimeError):
    """Base exception for voidhull errors."""


class SeedNotInVoid(VoidHullError):
    """Raised when the seed point is outside the hull or not void-eligible."""


class NoClosedVoidRange(VoidHullError):
    """Raised when alpha_leak >= alpha_seed_max (no non-leaking alpha range)."""


class VoidLeakError(VoidHullError):
    """Raised when a single-alpha void reaches a closed domain boundary."""


class CapNotEligible(VoidHullError):
    """Raised when synthetic cap tetrahedra fail eligibility requirements."""


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------

_REGULAR_TET_QUALITY_FACTOR = 8.0 * math.sqrt(3.0) / 27.0
_VALID_SCORES = ("circumradius", "dtm")
_VALID_SOFT_MODES = ("off", "exclude", "attenuate", "mc")
_VALID_SUPPORT_RULES = ("relative", "absolute", "catalog")
_VALID_CAP_MODES = ("above_top", "plane")
_VALID_FOOTPRINTS = ("convex", "alpha", "polygon")
_VALID_ON_LEAK = ("raise", "flag")
_VALID_SEED_POLICIES = ("strict", "snap")
_VALID_Z_CONVENTIONS = ("elevation", "depth")


def _normalize_support_rules(
    rule: Union[str, Sequence[str]],
) -> Tuple[str, ...]:
    if isinstance(rule, str):
        rules = (rule,)
    else:
        rules = tuple(rule)
    if not rules:
        raise ValueError("support_rule must contain at least one rule.")
    for r in rules:
        if r not in _VALID_SUPPORT_RULES:
            raise ValueError(
                f"Invalid support_rule {r!r}; expected one of {_VALID_SUPPORT_RULES}."
            )
    return rules


@dataclass(frozen=True)
class ScoreCfg:
    """Tetrahedron scoring and sliver-filter configuration."""

    score: Literal["circumradius", "dtm"] = "circumradius"
    k_dtm: int = 1
    q_min: float = 0.02

    def __post_init__(self) -> None:
        if self.score not in _VALID_SCORES:
            raise ValueError(f"Invalid score {self.score!r}; expected one of {_VALID_SCORES}.")
        if not isinstance(self.k_dtm, int) or isinstance(self.k_dtm, bool) or self.k_dtm < 1:
            raise ValueError(f"k_dtm must be an integer >= 1, got {self.k_dtm!r}.")
        if self.q_min < 0.0 or self.q_min > 1.0:
            raise ValueError(f"q_min must be in [0, 1], got {self.q_min!r}.")


@dataclass(frozen=True)
class SoftCfg:
    """Soft control point classification and handling configuration."""

    mode: Literal["off", "exclude", "attenuate", "mc"] = "off"
    support_rule: Union[str, Tuple[str, ...], Sequence[str]] = "relative"
    k_sup: int = 6
    K_ref: int = 50
    s_0: float = 3.0
    q: float = 4.0
    w_soft: float = 0.5
    rho: float = 1.0
    alpha_ref: Optional[float] = None
    m_min: int = 3
    beta: float = 1.0
    pi_min: float = 0.05
    max_loo: int = 200

    def __post_init__(self) -> None:
        if self.mode not in _VALID_SOFT_MODES:
            raise ValueError(f"Invalid soft mode {self.mode!r}; expected one of {_VALID_SOFT_MODES}.")
        rules = _normalize_support_rules(self.support_rule)
        object.__setattr__(self, "support_rule", rules)
        if self.k_sup < 1:
            raise ValueError(f"k_sup must be >= 1, got {self.k_sup!r}.")
        if self.K_ref < 1:
            raise ValueError(f"K_ref must be >= 1, got {self.K_ref!r}.")
        if self.s_0 <= 0.0:
            raise ValueError(f"s_0 must be > 0, got {self.s_0!r}.")
        if self.q <= 0.0:
            raise ValueError(f"q must be > 0, got {self.q!r}.")
        if not (0.0 <= self.w_soft <= 1.0):
            raise ValueError(f"w_soft must be in [0, 1], got {self.w_soft!r}.")
        if self.rho <= 0.0:
            raise ValueError(f"rho must be > 0, got {self.rho!r}.")
        if self.alpha_ref is not None and self.alpha_ref <= 0.0:
            raise ValueError(f"alpha_ref must be > 0 if given, got {self.alpha_ref!r}.")
        if self.m_min < 1:
            raise ValueError(f"m_min must be >= 1, got {self.m_min!r}.")
        if self.beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {self.beta!r}.")
        if not (0.0 <= self.pi_min <= 1.0):
            raise ValueError(f"pi_min must be in [0, 1], got {self.pi_min!r}.")
        if self.max_loo < 0:
            raise ValueError(f"max_loo must be >= 0, got {self.max_loo!r}.")


@dataclass(frozen=True)
class OpenCfg:
    """Open-direction planar cap closure configuration."""

    open_dir: Optional[Tuple[float, float, float]] = (0.0, 0.0, 1.0)
    cap_mode: Literal["above_top", "plane"] = "above_top"
    cap_offset: float = 0.0
    cap_z: Optional[float] = None
    footprint: Literal["convex", "alpha", "polygon"] = "convex"
    footprint_margin: float = 0.0
    footprint_alpha: Optional[float] = None
    footprint_polygon: Optional[Any] = None
    n_cap_max: int = 40
    z_ref: Optional[float] = None

    def __post_init__(self) -> None:
        if self.open_dir is not None:
            vec = np.asarray(self.open_dir, dtype=float)
            if vec.shape != (3,) or not np.all(np.isfinite(vec)):
                raise ValueError(f"open_dir must be a finite 3-vector or None, got {self.open_dir!r}.")
            norm = float(np.linalg.norm(vec))
            if norm < 1e-12:
                raise ValueError("open_dir must be non-zero.")
            unit = tuple(float(c) for c in (vec / norm))
            object.__setattr__(self, "open_dir", unit)
        if self.cap_mode not in _VALID_CAP_MODES:
            raise ValueError(f"Invalid cap_mode {self.cap_mode!r}; expected one of {_VALID_CAP_MODES}.")
        if self.cap_mode == "plane" and self.cap_z is None and self.open_dir is not None:
            raise ValueError("cap_z must be specified when cap_mode='plane'.")
        if self.cap_offset < 0.0:
            raise ValueError(f"cap_offset must be >= 0, got {self.cap_offset!r}.")
        if self.footprint not in _VALID_FOOTPRINTS:
            raise ValueError(f"Invalid footprint {self.footprint!r}; expected one of {_VALID_FOOTPRINTS}.")
        if self.footprint == "polygon" and self.footprint_polygon is None and self.open_dir is not None:
            raise ValueError("footprint_polygon must be provided when footprint='polygon'.")
        if self.footprint_margin < 0.0:
            raise ValueError(f"footprint_margin must be >= 0, got {self.footprint_margin!r}.")
        if self.footprint_alpha is not None and not (0.0 < self.footprint_alpha <= 1.0):
            raise ValueError(
                f"footprint_alpha must be in (0, 1] if given, got {self.footprint_alpha!r}."
            )
        if self.n_cap_max < 2:
            raise ValueError(f"n_cap_max must be >= 2, got {self.n_cap_max!r}.")


@dataclass(frozen=True)
class UQCfg:
    """Monte Carlo uncertainty quantification configuration."""

    n: int = 200
    grid_dx: Optional[float] = None
    iso_levels: Tuple[float, ...] = (0.1, 0.5, 0.9)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n!r}.")
        if self.grid_dx is not None and self.grid_dx <= 0.0:
            raise ValueError(f"grid_dx must be > 0 if given, got {self.grid_dx!r}.")
        levels = tuple(float(lv) for lv in self.iso_levels)
        for lv in levels:
            if not (0.0 < lv < 1.0):
                raise ValueError(f"iso_levels entries must be in (0, 1), got {lv!r}.")
        object.__setattr__(self, "iso_levels", levels)


@dataclass(frozen=True)
class VoidConfig:
    """Top-level configuration for seeded 3D alpha-complement void extraction."""

    score: ScoreCfg = field(default_factory=ScoreCfg)
    soft: SoftCfg = field(default_factory=SoftCfg)
    open: OpenCfg = field(default_factory=OpenCfg)
    uq: UQCfg = field(default_factory=UQCfg)
    sigma: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    dedupe_tol: float = 0.0
    jitter: float = 0.0
    on_leak: Literal["raise", "flag"] = "raise"
    seed_policy: Literal["strict", "snap"] = "strict"
    snap_max: Optional[float] = None
    repair: bool = False

    def __post_init__(self) -> None:
        sig = np.asarray(self.sigma, dtype=float)
        if sig.shape != (3,) or not np.all(np.isfinite(sig)) or np.any(sig <= 0.0):
            raise ValueError(f"sigma must be 3 positive finite numbers, got {self.sigma!r}.")
        object.__setattr__(self, "sigma", tuple(float(c) for c in sig))
        if self.dedupe_tol < 0.0:
            raise ValueError(f"dedupe_tol must be >= 0, got {self.dedupe_tol!r}.")
        if self.jitter < 0.0:
            raise ValueError(f"jitter must be >= 0, got {self.jitter!r}.")
        if self.on_leak not in _VALID_ON_LEAK:
            raise ValueError(f"Invalid on_leak {self.on_leak!r}; expected one of {_VALID_ON_LEAK}.")
        if self.seed_policy not in _VALID_SEED_POLICIES:
            raise ValueError(
                f"Invalid seed_policy {self.seed_policy!r}; expected one of {_VALID_SEED_POLICIES}."
            )
        if self.snap_max is not None and self.snap_max <= 0.0:
            raise ValueError(f"snap_max must be > 0 if given, got {self.snap_max!r}.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config to a JSON-compatible dictionary."""
        d = asdict(self)
        fp_poly = d.get("open", {}).get("footprint_polygon")
        if fp_poly is not None and hasattr(fp_poly, "wkt"):
            d["open"]["footprint_polygon"] = fp_poly.wkt
        return d

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "VoidConfig":
        """Reconstruct a VoidConfig from a serialized dictionary."""
        if not data:
            return cls()
        score_d = dict(data.get("score") or {})
        soft_d = dict(data.get("soft") or {})
        if "support_rule" in soft_d and isinstance(soft_d["support_rule"], list):
            soft_d["support_rule"] = tuple(soft_d["support_rule"])
        open_d = dict(data.get("open") or {})
        if open_d.get("open_dir") is not None:
            open_d["open_dir"] = tuple(open_d["open_dir"])
        fp_poly = open_d.get("footprint_polygon")
        if isinstance(fp_poly, str):
            from shapely import wkt
            open_d["footprint_polygon"] = wkt.loads(fp_poly)
        uq_d = dict(data.get("uq") or {})
        if "iso_levels" in uq_d and isinstance(uq_d["iso_levels"], list):
            uq_d["iso_levels"] = tuple(uq_d["iso_levels"])
        return cls(
            score=ScoreCfg(**score_d),
            soft=SoftCfg(**soft_d),
            open=OpenCfg(**open_d),
            uq=UQCfg(**uq_d),
            sigma=tuple(data.get("sigma", (1.0, 1.0, 1.0))),
            dedupe_tol=float(data.get("dedupe_tol", 0.0)),
            jitter=float(data.get("jitter", 0.0)),
            on_leak=data.get("on_leak", "raise"),
            seed_policy=data.get("seed_policy", "strict"),
            snap_max=data.get("snap_max"),
            repair=bool(data.get("repair", False)),
        )


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VoidResult:
    """Result of seeded 3D alpha-complement void extraction."""

    alpha: float
    config: Dict[str, Any]
    tri_simplices: np.ndarray
    points_used: np.ndarray
    is_cap_vertex: np.ndarray
    c_level: np.ndarray
    void_mask: np.ndarray
    volume: float
    mesh_vertices: np.ndarray
    mesh_faces: np.ndarray
    face_kind: np.ndarray  # 0=data, 1=cap, 2=domain
    area: float
    area_data: float
    area_cap: float
    V_below_ref: float
    reached_open: bool
    leak: bool
    alpha_seed_max: float
    alpha_leak: float
    soft_report: Optional[pd.DataFrame]
    watertight: bool
    diagnostics: Dict[str, Any]

    # Internal cached fields for zero-retriangulation rethresholding and cluster extraction
    _neighbors: np.ndarray = field(repr=False)
    _tet_volumes_world: np.ndarray = field(repr=False)
    _exit_closed: np.ndarray = field(repr=False)
    _exit_open: np.ndarray = field(repr=False)
    _cap_tet_mask: np.ndarray = field(repr=False)
    _orig_index_map: np.ndarray = field(repr=False)
    _mesh_used_vertex_indices: np.ndarray = field(repr=False)
    _open_dir_world: Optional[np.ndarray] = field(repr=False, default=None)
    _z_ref_world: Optional[float] = field(repr=False, default=None)
    _z_convention: str = field(repr=False, default="elevation")
    _repair: bool = field(repr=False, default=False)
    _sigma: Tuple[float, float, float] = field(repr=False, default=(1.0, 1.0, 1.0))

    @property
    def supported_area_fraction(self) -> float:
        """Fraction of total boundary area supported by real data points."""
        if self.area <= 0.0:
            return 0.0
        return float(self.area_data / self.area)

    def to_trimesh3d(self, extra_metadata: Optional[Dict[str, Any]] = None) -> Any:
        """Convert the void boundary mesh into a ``geo3dmodel.geometry3d.Trimesh3d``."""
        from .geometry3d import Trimesh3d

        meta: Dict[str, Any] = {
            "geom_type": "void_hull",
            "alpha": float(self.alpha),
            "volume": float(self.volume),
            "V_below_ref": float(self.V_below_ref),
            "area": float(self.area),
            "area_data": float(self.area_data),
            "area_cap": float(self.area_cap),
            "alpha_seed_max": float(self.alpha_seed_max),
            "alpha_leak": float(self.alpha_leak),
            "reached_open": bool(self.reached_open),
            "leak": bool(self.leak),
            "watertight": bool(self.watertight),
            "face_kind": self.face_kind.astype(int).tolist(),
            "z_convention": self._z_convention,
        }
        if extra_metadata:
            meta.update(extra_metadata)
        return Trimesh3d(
            vertices=np.asarray(self.mesh_vertices, dtype=float),
            faces=np.asarray(self.mesh_faces, dtype=int),
            metadata=meta,
        )

    def boundary_data_point_indices(self) -> np.ndarray:
        """Return sorted unique original input indices on data-supported void faces."""
        data_faces = self.mesh_faces[self.face_kind == 0]
        if data_faces.size == 0:
            return np.empty(0, dtype=int)
        used_local = np.unique(data_faces.ravel())
        points_used_idx = self._mesh_used_vertex_indices[used_local]
        orig_idx = self._orig_index_map[points_used_idx]
        valid = orig_idx[orig_idx >= 0]
        return np.unique(valid).astype(int)

    def rethreshold(
        self,
        alpha: float,
        *,
        on_leak: Literal["raise", "flag"] = "flag",
    ) -> "VoidResult":
        """Re-extract the void mesh at a new threshold ``alpha`` without re-triangulating."""
        if on_leak not in _VALID_ON_LEAK:
            raise ValueError(f"Invalid on_leak {on_leak!r}; expected one of {_VALID_ON_LEAK}.")
        alpha_f = float(alpha)
        if not np.isfinite(alpha_f):
            raise ValueError(f"alpha must be finite, got {alpha!r}.")
        if alpha_f >= self.alpha_seed_max:
            raise SeedNotInVoid(
                f"alpha={alpha_f} >= alpha_seed_max={self.alpha_seed_max:.6g}; seed is not in void."
            )

        void_mask = self.c_level > alpha_f
        leak = bool(np.any(self._exit_closed & void_mask))
        reached_open = bool(np.any(self._cap_tet_mask & void_mask))
        if leak and on_leak == "raise":
            raise VoidLeakError(
                f"Void leaks to closed domain boundary at alpha={alpha_f} "
                f"(alpha_leak={self.alpha_leak:.6g})."
            )

        volume = float(np.sum(self._tet_volumes_world[void_mask]))
        (
            mesh_verts,
            mesh_faces,
            face_kind,
            used_vert_idx,
            area,
            area_data,
            area_cap,
            watertight,
            v_below_ref,
        ) = _extract_boundary_and_metrics(
            points_world=self.points_used,
            simplices=self.tri_simplices,
            neighbors=self._neighbors,
            is_cap_vertex=self.is_cap_vertex,
            void_mask=void_mask,
            volume=volume,
            tet_volumes_world=self._tet_volumes_world,
            open_dir_world=self._open_dir_world,
            z_ref_world=self._z_ref_world,
            z_convention=self._z_convention,
            repair=self._repair,
        )

        # Update inside_void flag in soft_report if present (keeping precomputed dV_loo)
        soft_report = self.soft_report
        if soft_report is not None and len(soft_report) > 0:
            sr = soft_report.copy()
            sr["inside_void"] = sr["c_local"].to_numpy(dtype=float) > alpha_f
            soft_report = sr

        diag = dict(self.diagnostics)
        diag["n_void_tets"] = int(np.sum(void_mask))

        return VoidResult(
            alpha=alpha_f,
            config=self.config,
            tri_simplices=self.tri_simplices,
            points_used=self.points_used,
            is_cap_vertex=self.is_cap_vertex,
            c_level=self.c_level,
            void_mask=void_mask,
            volume=volume,
            mesh_vertices=mesh_verts,
            mesh_faces=mesh_faces,
            face_kind=face_kind,
            area=area,
            area_data=area_data,
            area_cap=area_cap,
            V_below_ref=v_below_ref,
            reached_open=reached_open,
            leak=leak,
            alpha_seed_max=self.alpha_seed_max,
            alpha_leak=self.alpha_leak,
            soft_report=soft_report,
            watertight=watertight,
            diagnostics=diag,
            _neighbors=self._neighbors,
            _tet_volumes_world=self._tet_volumes_world,
            _exit_closed=self._exit_closed,
            _exit_open=self._exit_open,
            _cap_tet_mask=self._cap_tet_mask,
            _orig_index_map=self._orig_index_map,
            _mesh_used_vertex_indices=used_vert_idx,
            _open_dir_world=self._open_dir_world,
            _z_ref_world=self._z_ref_world,
            _z_convention=self._z_convention,
            _repair=self._repair,
            _sigma=self._sigma,
        )


@dataclass(frozen=True)
class AlphaSweepResult:
    """Exact threshold sweep results derived from a single maximin pass."""

    alphas: np.ndarray
    volumes: np.ndarray
    areas: np.ndarray
    leaks: np.ndarray
    reached_open: np.ndarray
    alpha_leak: float
    alpha_seed_max: float
    exact_alphas: np.ndarray
    exact_volumes: np.ndarray
    config: Dict[str, Any]
    base_result: VoidResult


@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo uncertainty quantification results for a seeded void."""

    alphas: np.ndarray
    volumes_all: np.ndarray
    v_p10: np.ndarray
    v_p50: np.ndarray
    v_p90: np.ndarray
    seed_hit_rate: float
    leak_rate: np.ndarray
    reached_open_rate: np.ndarray
    grid_origin: Optional[np.ndarray]
    grid_dx: Optional[float]
    p_void_grid: Optional[np.ndarray]
    iso_meshes: Dict[float, Any]
    config: Dict[str, Any]
    diagnostics: Dict[str, Any]


# ---------------------------------------------------------------------------
# Maximin Widest-Path Flood (Numba fast path + pure-Python fallback)
# ---------------------------------------------------------------------------

def _maximin_levels_py(
    nbrs: np.ndarray,
    score: np.ndarray,
    t0: int,
    cap_tet_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pure-Python max-heap widest-path flood over tetrahedron face adjacency."""
    n = len(score)
    c = np.full(n, -np.inf, dtype=np.float64)
    s0 = float(score[t0])
    c[t0] = s0
    if not np.isfinite(s0) and s0 < 0:
        return c
    use_cap = cap_tet_mask is not None
    h: List[Tuple[float, int]] = [(-s0, int(t0))]
    while h:
        negc, t = heapq.heappop(h)
        ct = -negc
        if ct < c[t]:
            continue
        t_is_cap = bool(cap_tet_mask[t]) if use_cap else False
        row = nbrs[t]
        for f in range(4):
            nb = int(row[f])
            if nb < 0:
                continue
            if use_cap and t_is_cap and not cap_tet_mask[nb] and t != t0:
                continue
            s_nb = float(score[nb])
            cn = ct if ct < s_nb else s_nb
            if cn > c[nb]:
                c[nb] = cn
                heapq.heappush(h, (-cn, nb))
    return c


if HAS_NUMBA:
    @njit(cache=True)
    def _heap_push(heap_val, heap_idx, size, val, idx):
        i = size
        heap_val[i] = val
        heap_idx[i] = idx
        while i > 0:
            p = (i - 1) >> 1
            if heap_val[p] >= heap_val[i]:
                break
            tv = heap_val[p]
            heap_val[p] = heap_val[i]
            heap_val[i] = tv
            ti = heap_idx[p]
            heap_idx[p] = heap_idx[i]
            heap_idx[i] = ti
            i = p
        return size + 1

    @njit(cache=True)
    def _heap_pop(heap_val, heap_idx, size):
        out_val = heap_val[0]
        out_idx = heap_idx[0]
        size -= 1
        if size > 0:
            heap_val[0] = heap_val[size]
            heap_idx[0] = heap_idx[size]
            i = 0
            while True:
                l = (i << 1) + 1
                r = l + 1
                largest = i
                if l < size and heap_val[l] > heap_val[largest]:
                    largest = l
                if r < size and heap_val[r] > heap_val[largest]:
                    largest = r
                if largest == i:
                    break
                tv = heap_val[i]
                heap_val[i] = heap_val[largest]
                heap_val[largest] = tv
                ti = heap_idx[i]
                heap_idx[i] = heap_idx[largest]
                heap_idx[largest] = ti
                i = largest
        return out_val, out_idx, size

    @njit(cache=True)
    def _maximin_levels_numba(nbrs, score, t0, cap_mask, use_cap_mask):
        n = score.shape[0]
        c = np.full(n, -np.inf, dtype=np.float64)
        s0 = score[t0]
        c[t0] = s0
        if s0 == -np.inf:
            return c
        cap = n * 4 + 16
        heap_val = np.empty(cap, dtype=np.float64)
        heap_idx = np.empty(cap, dtype=np.int64)
        size = 0
        size = _heap_push(heap_val, heap_idx, size, s0, t0)
        while size > 0:
            ct, t, size = _heap_pop(heap_val, heap_idx, size)
            if ct < c[t]:
                continue
            t_is_cap = use_cap_mask and cap_mask[t]
            for f in range(4):
                nb = nbrs[t, f]
                if nb < 0:
                    continue
                if t_is_cap and (not cap_mask[nb]) and t != t0:
                    continue
                s_nb = score[nb]
                cn = ct if ct < s_nb else s_nb
                if cn > c[nb]:
                    c[nb] = cn
                    if size >= cap:
                        new_cap = cap * 2
                        nv = np.empty(new_cap, dtype=np.float64)
                        ni = np.empty(new_cap, dtype=np.int64)
                        for j in range(size):
                            nv[j] = heap_val[j]
                            ni[j] = heap_idx[j]
                        heap_val = nv
                        heap_idx = ni
                        cap = new_cap
                    size = _heap_push(heap_val, heap_idx, size, cn, nb)
        return c


def maximin_levels(
    nbrs: np.ndarray,
    score: np.ndarray,
    t0: int,
    cap_tet_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute widest-path connection levels from seed tetrahedron ``t0``.

    When ``cap_tet_mask`` is supplied, prevents flooding from synthetic cap
    tetrahedra back into data tetrahedra (except when the seed itself lies
    inside a cap tetrahedron).
    """
    nbrs_arr = np.asarray(nbrs, dtype=np.int64)
    score_arr = np.asarray(score, dtype=np.float64)
    if t0 < 0 or t0 >= len(score_arr):
        raise IndexError(f"Seed tetrahedron index {t0} out of bounds for {len(score_arr)} tets.")
    if HAS_NUMBA and len(score_arr) >= 200:
        if cap_tet_mask is not None:
            cap_arr = np.asarray(cap_tet_mask, dtype=np.bool_)
            use_cap = True
        else:
            cap_arr = np.zeros(0, dtype=np.bool_)
            use_cap = False
        return _maximin_levels_numba(nbrs_arr, score_arr, np.int64(t0), cap_arr, use_cap)
    return _maximin_levels_py(nbrs_arr, score_arr, int(t0), cap_tet_mask=cap_tet_mask)


# ---------------------------------------------------------------------------
# Internal Geometry Helpers
# ---------------------------------------------------------------------------

def _validate_z_convention(z_convention: str) -> str:
    if z_convention not in _VALID_Z_CONVENTIONS:
        raise ValueError(
            f"z_convention must be one of {_VALID_Z_CONVENTIONS}, got {z_convention!r}."
        )
    return z_convention


def _validate_points_and_seed(
    points: np.ndarray,
    seed: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (n, 3), got {pts.shape}.")
    if len(pts) < 4:
        raise ValueError(f"At least 4 points are required for 3D Delaunay triangulation, got {len(pts)}.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must contain only finite coordinates.")
    sd = np.asarray(seed, dtype=np.float64)
    if sd.shape != (3,) or not np.all(np.isfinite(sd)):
        raise ValueError(f"seed must be a finite 3-element coordinate, got {seed!r}.")
    return pts, sd


def _deduplicate_points(
    points: np.ndarray,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Deduplicate coincident or near-coincident points.

    Returns ``(unique_pts, input_to_unique, unique_to_orig, n_deduped)``.
    """
    n = len(points)
    if tol <= 0.0:
        _, first_idx, inv = np.unique(points, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first_idx)
        remap = np.empty(len(first_idx), dtype=int)
        remap[order] = np.arange(len(first_idx), dtype=int)
        unique_to_orig = first_idx[order].astype(int)
        input_to_unique = remap[inv].astype(int)
        unique_pts = points[unique_to_orig]
        return unique_pts, input_to_unique, unique_to_orig, int(n - len(unique_pts))

    tree = cKDTree(points)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    if len(pairs) == 0:
        idx = np.arange(n, dtype=int)
        return points.copy(), idx, idx, 0

    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=False)

    unique_pts = np.zeros((n_comp, 3), dtype=np.float64)
    unique_to_orig = np.full(n_comp, -1, dtype=int)
    for comp in range(n_comp):
        members = np.flatnonzero(labels == comp)
        unique_pts[comp] = points[members].mean(axis=0)
        unique_to_orig[comp] = int(members[0])

    return unique_pts, labels.astype(int), unique_to_orig, int(n - n_comp)


def _compute_support_weights(
    data_pts_scaled: np.ndarray,
    soft_cfg: SoftCfg,
    *,
    catalog_weights: Optional[np.ndarray] = None,
    alpha_for_absolute: Optional[float] = None,
) -> np.ndarray:
    """Compute multiplicative support weights ``w_i in [0, 1]`` on data points only."""
    n = len(data_pts_scaled)
    weights = np.ones(n, dtype=np.float64)
    rules: Tuple[str, ...] = soft_cfg.support_rule  # type: ignore[assignment]

    tree: Optional[cKDTree] = None

    for rule in rules:
        if rule == "relative":
            if n <= 2:
                continue
            if tree is None:
                tree = cKDTree(data_pts_scaled)
            k_sup = min(soft_cfg.k_sup, n - 1)
            k_ref = min(soft_cfg.K_ref, n - 1)
            k_query = max(k_sup, k_ref) + 1
            dists, idxs = tree.query(data_pts_scaled, k=k_query)
            d_k = dists[:, k_sup]
            nbr_ref = idxs[:, 1 : k_ref + 1]
            med_d = np.median(d_k[nbr_ref], axis=1)
            s_i = d_k / np.maximum(med_d, 1e-15)
            w_rel = 1.0 / (1.0 + np.power(s_i / soft_cfg.s_0, soft_cfg.q))
            weights *= w_rel

        elif rule == "absolute":
            a_ref = soft_cfg.alpha_ref if soft_cfg.alpha_ref is not None else alpha_for_absolute
            if a_ref is None or a_ref <= 0.0:
                raise ValueError(
                    "support_rule='absolute' requires soft.alpha_ref (or positive alpha)."
                )
            if tree is None:
                tree = cKDTree(data_pts_scaled)
            r_sup = soft_cfg.rho * a_ref
            counts = tree.query_ball_point(data_pts_scaled, r=r_sup, return_length=True)
            m_i = np.maximum(np.asarray(counts, dtype=np.float64) - 1.0, 0.0)
            w_abs = np.minimum(1.0, m_i / float(soft_cfg.m_min))
            weights *= w_abs

        elif rule == "catalog":
            if catalog_weights is None:
                raise ValueError("support_rule='catalog' requires a 'weights' array.")
            wc = np.asarray(catalog_weights, dtype=np.float64)
            if wc.shape != (n,):
                raise ValueError(
                    f"catalog weights must have length {n}, got {wc.shape}."
                )
            if not np.all(np.isfinite(wc)) or np.any(wc < 0.0) or np.any(wc > 1.0):
                raise ValueError("catalog weights must be finite values in [0, 1].")
            weights *= wc

    return np.clip(weights, 0.0, 1.0)


def _orthonormal_basis_from_direction(d: np.ndarray) -> np.ndarray:
    """Return 3x3 orthonormal basis ``R`` whose rows are ``[e_u, e_v, e_w]`` with ``e_w = d/||d||``."""
    e_w = d / np.linalg.norm(d)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e_w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e_u = np.cross(ref, e_w)
    e_u /= np.linalg.norm(e_u)
    e_v = np.cross(e_w, e_u)
    e_v /= np.linalg.norm(e_v)
    return np.vstack([e_u, e_v, e_w])


def _build_cap_lattice(
    hard_pts_scaled: np.ndarray,
    open_cfg: OpenCfg,
    sigma: Tuple[float, float, float],
    centroid: np.ndarray,
    alpha_max_scaled: float,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Construct synthetic planar cap lattice points in scaled space.

    Returns ``(cap_pts_scaled, w_top_world, open_dir_world_unit, basis)``.
    """
    assert open_cfg.open_dir is not None
    sig = np.asarray(sigma, dtype=np.float64)
    d_world = np.asarray(open_cfg.open_dir, dtype=np.float64)
    d_world = d_world / np.linalg.norm(d_world)

    # In scaled space x' = (x - centroid) / sigma, a world plane d · x = c becomes
    # (S @ d) · x' = c - d · centroid, so the normal in scaled space is d' = S d / ||S d||.
    d_scaled = sig * d_world
    d_scaled_norm = float(np.linalg.norm(d_scaled))
    d_scaled_unit = d_scaled / d_scaled_norm

    basis = _orthonormal_basis_from_direction(d_scaled_unit)
    # Transform hard points to (u, v, w) frame
    uvw = hard_pts_scaled @ basis.T
    uv = uvw[:, :2]
    w_vals = uvw[:, 2]
    w_top_scaled = float(np.max(w_vals))

    # Map w back to world projection along d_world: d_world · x = d_world · centroid + ||S d|| * w_scaled
    w_top_world = float(np.dot(d_world, centroid) + d_scaled_norm * w_top_scaled)

    # Compute cap plane elevation w_cap_scaled
    if open_cfg.cap_mode == "above_top":
        # Convert cap_offset (world meters along d_world) to scaled units along d_scaled_unit
        offset_scaled = open_cfg.cap_offset / d_scaled_norm
        delta = max(offset_scaled, 2.05 * alpha_max_scaled)
        w_cap_scaled = w_top_scaled + delta
    else:
        assert open_cfg.cap_z is not None
        w_cap_scaled = (float(open_cfg.cap_z) - float(np.dot(d_world, centroid))) / d_scaled_norm
        if w_cap_scaled - w_top_scaled < 2.0 * alpha_max_scaled:
            raise CapNotEligible(
                f"cap_z ({open_cfg.cap_z}) is too close to hard-point top ({w_top_world:.4g}); "
                f"need clearance >= 2 * alpha_max ({2.0 * alpha_max_scaled * d_scaled_norm:.4g})."
            )

    # 2D footprint polygon in (u, v) plane
    if open_cfg.footprint == "convex":
        poly = MultiPoint(uv).convex_hull
    elif open_cfg.footprint == "alpha":
        from geokitpy import geogis
        ratio = open_cfg.footprint_alpha if open_cfg.footprint_alpha is not None else 0.35
        try:
            arr = geogis.concave_hull_2d(uv, ratio=ratio, as_array=True)
            poly = Polygon(arr) if len(arr) >= 3 else MultiPoint(uv).convex_hull
        except Exception:
            poly = MultiPoint(uv).convex_hull
    else:
        # User-supplied Shapely polygon in world (x, y) or (u, v)
        raw_poly = open_cfg.footprint_polygon
        if not isinstance(raw_poly, Polygon):
            raise ValueError("footprint_polygon must be a shapely.geometry.Polygon.")
        coords_2d = np.asarray(raw_poly.exterior.coords, dtype=np.float64)
        # If polygon matches world XY (3D lifted at w_top_world), project into (u, v)
        if coords_2d.shape[1] == 3:
            pts_3d_scaled = (coords_2d - centroid) / sig
            poly_uv = (pts_3d_scaled @ basis.T)[:, :2]
        else:
            # Treat 2D polygon as XY coordinates on plane perpendicular to d_world if z is aligned
            if abs(abs(d_world[2]) - 1.0) < 1e-6:
                pts_3d = np.column_stack([coords_2d, np.full(len(coords_2d), w_top_world)])
                pts_3d_scaled = (pts_3d - centroid) / sig
                poly_uv = (pts_3d_scaled @ basis.T)[:, :2]
            else:
                poly_uv = coords_2d
        poly = Polygon(poly_uv)

    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
        poly = MultiPoint(uv).convex_hull

    if open_cfg.footprint_margin > 0.0:
        margin_scaled = open_cfg.footprint_margin / float(np.mean(sig))
        poly = poly.buffer(margin_scaled)

    # Ensure cap polygon also covers a generous ring around the footprint for clean closure
    min_u, min_v, max_u, max_v = poly.bounds
    extent = max(max_u - min_u, max_v - min_v, 1e-6)
    h_cap = max(2.0 * alpha_max_scaled, extent / float(open_cfg.n_cap_max))

    # Build boundary vertices + interior lattice on F
    cap_uv_list: List[np.ndarray] = []
    polygons = [poly] if isinstance(poly, Polygon) else list(poly.geoms)
    for pg in polygons:
        ext_coords = np.asarray(pg.exterior.coords[:-1], dtype=np.float64)
        # Densify long edges to ~h_cap
        ring_pts: List[np.ndarray] = []
        n_ext = len(ext_coords)
        for i in range(n_ext):
            a = ext_coords[i]
            b = ext_coords[(i + 1) % n_ext]
            seg_len = float(np.linalg.norm(b - a))
            n_seg = max(1, int(math.ceil(seg_len / h_cap)))
            for s in range(n_seg):
                ring_pts.append(a + (s / n_seg) * (b - a))
        if ring_pts:
            cap_uv_list.append(np.asarray(ring_pts, dtype=np.float64))

    us = np.arange(min_u + 0.5 * h_cap, max_u, h_cap)
    vs = np.arange(min_v + 0.5 * h_cap, max_v, h_cap)
    if len(us) > 0 and len(vs) > 0:
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        grid_pts = np.column_stack([uu.ravel(), vv.ravel()])
        inside = np.array([poly.covers(Point(px, py)) for px, py in grid_pts], dtype=bool)
        if np.any(inside):
            cap_uv_list.append(grid_pts[inside])

    if not cap_uv_list:
        # Fallback: corners of bounding box
        cap_uv = np.array(
            [[min_u, min_v], [max_u, min_v], [max_u, max_v], [min_u, max_v]],
            dtype=np.float64,
        )
    else:
        cap_uv = np.vstack(cap_uv_list)
        cap_uv = np.unique(np.round(cap_uv, decimals=10), axis=0)

    cap_uvw = np.column_stack([cap_uv, np.full(len(cap_uv), w_cap_scaled, dtype=np.float64)])
    cap_pts_scaled = cap_uvw @ basis
    return cap_pts_scaled, w_top_world, d_world, basis


def _compute_tet_scores(
    points_scaled: np.ndarray,
    simplices: np.ndarray,
    is_cap_vertex: np.ndarray,
    data_pts_scaled: np.ndarray,
    score_cfg: ScoreCfg,
    soft_cfg: SoftCfg,
    point_weights_used: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute vectorized tetrahedron scores, scaled volumes, and diagnostics.

    Returns ``(scores, volumes_scaled, circumcenters, n_degenerate, n_slivers)``.
    """
    n_tet = len(simplices)
    p0 = points_scaled[simplices[:, 0]]
    p1 = points_scaled[simplices[:, 1]]
    p2 = points_scaled[simplices[:, 2]]
    p3 = points_scaled[simplices[:, 3]]

    u = p1 - p0
    v = p2 - p0
    w = p3 - p0

    det = np.einsum("ij,ij->i", u, np.cross(v, w))
    vol_scaled = np.abs(det) / 6.0

    max_e = np.maximum(
        np.linalg.norm(u, axis=1),
        np.maximum(np.linalg.norm(v, axis=1), np.linalg.norm(w, axis=1)),
    )
    degen_mask = (np.abs(det) < 1e-12 * np.power(max_e, 3)) | (max_e == 0.0)
    n_degenerate = int(np.sum(degen_mask))

    scores = np.full(n_tet, -np.inf, dtype=np.float64)
    circumcenters = np.full((n_tet, 3), np.nan, dtype=np.float64)

    valid_idx = np.flatnonzero(~degen_mask)
    n_slivers = 0

    if len(valid_idx) > 0:
        uv_m = np.empty((len(valid_idx), 3, 3), dtype=np.float64)
        uv_m[:, 0, :] = 2.0 * u[valid_idx]
        uv_m[:, 1, :] = 2.0 * v[valid_idx]
        uv_m[:, 2, :] = 2.0 * w[valid_idx]

        rhs = np.empty((len(valid_idx), 3), dtype=np.float64)
        rhs[:, 0] = np.einsum("ij,ij->i", u[valid_idx], u[valid_idx])
        rhs[:, 1] = np.einsum("ij,ij->i", v[valid_idx], v[valid_idx])
        rhs[:, 2] = np.einsum("ij,ij->i", w[valid_idx], w[valid_idx])

        offsets = np.linalg.solve(uv_m, rhs[..., None])[..., 0]
        r_c = np.linalg.norm(offsets, axis=1)
        cc = p0[valid_idx] + offsets
        circumcenters[valid_idx] = cc

        # Sliver quality filter: q_t = V_t / (8*sqrt(3)/27 * R_c^3)
        denom = _REGULAR_TET_QUALITY_FACTOR * np.power(r_c, 3)
        q_t = np.where(denom > 0.0, vol_scaled[valid_idx] / denom, 0.0)
        good_q = q_t >= score_cfg.q_min
        n_slivers = int(np.sum(~good_q))

        keep_local = np.flatnonzero(good_q)
        keep_tet = valid_idx[keep_local]

        if len(keep_tet) > 0:
            if score_cfg.score == "circumradius":
                tet_score = r_c[keep_local]
            else:
                # DTM evaluated strictly against retained data points (never cap vertices)
                k = min(score_cfg.k_dtm, len(data_pts_scaled))
                tree = cKDTree(data_pts_scaled)
                dists, _ = tree.query(cc[keep_local], k=k)
                if k == 1:
                    tet_score = np.asarray(dists, dtype=np.float64)
                else:
                    tet_score = np.sqrt(np.mean(np.square(dists), axis=1))

            if soft_cfg.mode == "attenuate" and point_weights_used is not None:
                # Minimum weight among data vertices of each kept tet
                w_verts = point_weights_used[simplices[keep_tet]]
                w_min = np.min(w_verts, axis=1)
                w_min = np.maximum(w_min, 1e-6)
                tet_score = tet_score * np.power(w_min, -soft_cfg.beta)

            scores[keep_tet] = tet_score

    return scores, vol_scaled, circumcenters, n_degenerate, n_slivers


def _compute_exit_masks(
    simplices: np.ndarray,
    neighbors: np.ndarray,
    is_cap_vertex: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tag tetrahedra as ``cap_tet_mask``, ``exit_open``, and ``exit_closed``."""
    n_tet = len(simplices)
    cap_tet_mask = np.any(is_cap_vertex[simplices], axis=1)
    exit_open = np.zeros(n_tet, dtype=bool)
    exit_closed = np.zeros(n_tet, dtype=bool)

    face_local = (
        (1, 2, 3),
        (0, 2, 3),
        (0, 1, 3),
        (0, 1, 2),
    )
    for f_idx, (a, b, c) in enumerate(face_local):
        hull_mask = neighbors[:, f_idx] < 0
        if not np.any(hull_mask):
            continue
        has_cap_face = (
            is_cap_vertex[simplices[hull_mask, a]]
            | is_cap_vertex[simplices[hull_mask, b]]
            | is_cap_vertex[simplices[hull_mask, c]]
        )
        t_idx = np.flatnonzero(hull_mask)
        exit_open[t_idx[has_cap_face]] = True
        exit_closed[t_idx[~has_cap_face]] = True

    return cap_tet_mask, exit_open, exit_closed


def _clip_tets_volume_below_plane(
    points_world: np.ndarray,
    simplices: np.ndarray,
    tet_volumes_world: np.ndarray,
    plane_normal: np.ndarray,
    plane_offset: float,
) -> float:
    """Compute exact volume of void tetrahedra in the half-space ``plane_normal . x <= plane_offset``."""
    from scipy.spatial import ConvexHull

    if len(simplices) == 0:
        return 0.0

    # Signed height above plane for every vertex of selected tets
    heights = points_world @ plane_normal - plane_offset
    tet_h = heights[simplices]  # (m, 4)

    all_below = np.all(tet_h <= 0.0, axis=1)
    all_above = np.all(tet_h >= 0.0, axis=1)
    straddle = ~(all_below | all_above)

    total_vol = float(np.sum(tet_volumes_world[all_below]))
    if not np.any(straddle):
        return total_vol

    s_idx = np.flatnonzero(straddle)
    edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for k in s_idx:
        simp = simplices[k]
        h = tet_h[k]
        pts = points_world[simp]
        clipped_pts = [pts[i] for i in range(4) if h[i] <= 0.0]
        for i, j in edges:
            hi, hj = h[i], h[j]
            if (hi < 0.0 < hj) or (hj < 0.0 < hi):
                t = hi / (hi - hj)
                clipped_pts.append(pts[i] + t * (pts[j] - pts[i]))
        if len(clipped_pts) >= 4:
            try:
                total_vol += float(ConvexHull(np.asarray(clipped_pts, dtype=np.float64)).volume)
            except Exception:
                pass
    return total_vol


def _extract_boundary_and_metrics(
    points_world: np.ndarray,
    simplices: np.ndarray,
    neighbors: np.ndarray,
    is_cap_vertex: np.ndarray,
    void_mask: np.ndarray,
    volume: float,
    tet_volumes_world: np.ndarray,
    open_dir_world: Optional[np.ndarray],
    z_ref_world: Optional[float],
    z_convention: str,
    repair: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, bool, float]:
    """Extract outward-oriented boundary triangles, face kinds, areas, watertightness, and V_below_ref."""
    empty_verts = np.empty((0, 3), dtype=np.float64)
    empty_faces = np.empty((0, 3), dtype=int)
    empty_kind = np.empty(0, dtype=np.int8)
    empty_used = np.empty(0, dtype=int)

    void_idx = np.flatnonzero(void_mask)
    if len(void_idx) == 0:
        return empty_verts, empty_faces, empty_kind, empty_used, 0.0, 0.0, 0.0, True, 0.0

    # Local face indices opposite vertex f
    face_local = (
        (1, 2, 3),
        (0, 2, 3),
        (0, 1, 3),
        (0, 1, 2),
    )

    face_chunks: List[np.ndarray] = []
    kind_chunks: List[np.ndarray] = []

    sub_simp = simplices[void_idx]
    sub_nbrs = neighbors[void_idx]

    for f_idx, (a, b, c) in enumerate(face_local):
        nb = sub_nbrs[:, f_idx]
        is_hull = nb < 0
        is_ext = is_hull.copy()
        valid_nb = ~is_hull
        if np.any(valid_nb):
            is_ext[valid_nb] = ~void_mask[nb[valid_nb]]
        if not np.any(is_ext):
            continue

        sel_simp = sub_simp[is_ext]
        sel_hull = is_hull[is_ext]

        va = sel_simp[:, a]
        vb = sel_simp[:, b]
        vc = sel_simp[:, c]
        vo = sel_simp[:, f_idx]

        # Orient face outward: normal = (vb - va) x (vc - va) must point away from opposite vertex vo
        pa = points_world[va]
        pb = points_world[vb]
        pc = points_world[vc]
        po = points_world[vo]
        normal = np.cross(pb - pa, pc - pa)
        flip = np.einsum("ij,ij->i", normal, po - pa) > 0.0

        faces = np.column_stack([va, vb, vc])
        if np.any(flip):
            tmp = faces[flip, 1].copy()
            faces[flip, 1] = faces[flip, 2]
            faces[flip, 2] = tmp

        # Face kind: 1=cap, 2=domain, 0=data
        cap_a = is_cap_vertex[va]
        cap_b = is_cap_vertex[vb]
        cap_c = is_cap_vertex[vc]
        all_cap = cap_a & cap_b & cap_c
        any_cap = cap_a | cap_b | cap_c

        kinds = np.zeros(len(faces), dtype=np.int8)
        kinds[any_cap] = 1
        kinds[sel_hull & (~any_cap)] = 2

        face_chunks.append(faces)
        kind_chunks.append(kinds)

    if not face_chunks:
        return empty_verts, empty_faces, empty_kind, empty_used, 0.0, 0.0, 0.0, True, 0.0

    all_faces = np.vstack(face_chunks).astype(int)
    all_kinds = np.concatenate(kind_chunks).astype(np.int8)

    # Compact to used vertex indices
    used_vert_idx, inv = np.unique(all_faces.ravel(), return_inverse=True)
    mesh_verts = points_world[used_vert_idx].astype(np.float64)
    mesh_faces = inv.reshape(-1, 3).astype(int)

    # Areas in world coordinates
    v0 = mesh_verts[mesh_faces[:, 0]]
    v1 = mesh_verts[mesh_faces[:, 1]]
    v2 = mesh_verts[mesh_faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    area = float(np.sum(tri_areas))
    area_data = float(np.sum(tri_areas[all_kinds == 0]))
    area_cap = float(np.sum(tri_areas[all_kinds == 1]))

    watertight = False
    v_below_ref = float(volume)
    if HAS_TRIMESH and trimesh is not None and len(mesh_faces) > 0:
        tm = trimesh.Trimesh(vertices=mesh_verts, faces=mesh_faces, process=False)
        if repair and not tm.is_watertight:
            try:
                trimesh.repair.fill_holes(tm)
            except Exception:
                pass
        watertight = bool(tm.is_watertight)

    if open_dir_world is not None and z_ref_world is not None:
        d_plane = np.asarray(open_dir_world, dtype=np.float64).copy()
        d_plane = d_plane / np.linalg.norm(d_plane)
        if z_convention == "depth":
            d_plane[2] = -d_plane[2]
        v_below_ref = _clip_tets_volume_below_plane(
            points_world=points_world,
            simplices=simplices[void_mask],
            tet_volumes_world=tet_volumes_world[void_mask],
            plane_normal=d_plane,
            plane_offset=float(z_ref_world),
        )

    return (
        mesh_verts,
        mesh_faces,
        all_kinds,
        used_vert_idx.astype(int),
        area,
        area_data,
        area_cap,
        watertight,
        v_below_ref,
    )


def _locate_seed_tet(
    tri: Delaunay,
    seed_scaled: np.ndarray,
    scores: np.ndarray,
    points_scaled: np.ndarray,
    cfg: VoidConfig,
) -> Tuple[int, Optional[float]]:
    """Locate seed tetrahedron index; optionally snap to nearest eligible tet."""
    t0 = int(tri.find_simplex(seed_scaled))
    if t0 >= 0 and np.isfinite(scores[t0]) and scores[t0] > -np.inf:
        return t0, None

    if cfg.seed_policy != "snap":
        if t0 < 0:
            raise SeedNotInVoid("Seed point lies outside the Delaunay convex hull.")
        raise SeedNotInVoid("Seed tetrahedron is degenerate or rejected by sliver filter (q_min).")

    eligible = np.flatnonzero(scores > -np.inf)
    if len(eligible) == 0:
        raise SeedNotInVoid("No eligible tetrahedra exist for snapping the seed.")
    centroids = points_scaled[tri.simplices[eligible]].mean(axis=1)
    dists = np.linalg.norm(centroids - seed_scaled, axis=1)
    best_i = int(np.argmin(dists))
    best_dist = float(dists[best_i])
    if cfg.snap_max is not None and best_dist > cfg.snap_max:
        raise SeedNotInVoid(
            f"Nearest eligible tetrahedron is at distance {best_dist:.4g} > snap_max={cfg.snap_max}."
        )
    return int(eligible[best_i]), best_dist


# ---------------------------------------------------------------------------
# Public Core Pipeline
# ---------------------------------------------------------------------------

def _run_single_pass(
    pts_elev: np.ndarray,
    seed_elev: np.ndarray,
    alpha: float,
    alpha_max_cap: float,
    *,
    z_convention: str,
    cfg: VoidConfig,
    weights: Optional[np.ndarray],
    rng: Optional[np.random.Generator],
    on_leak_override: Optional[str] = None,
    compute_soft_report: bool = True,
) -> VoidResult:
    t_start = time.perf_counter()
    on_leak = on_leak_override if on_leak_override is not None else cfg.on_leak
    sig = np.asarray(cfg.sigma, dtype=np.float64)

    # 1. Deduplicate coincident / near-coincident points
    unique_pts, _in_to_u, u_to_orig, n_deduped = _deduplicate_points(pts_elev, cfg.dedupe_tol)
    n_data = len(unique_pts)
    if n_data < 4:
        raise ValueError(f"Only {n_data} unique points remain after deduplication (need >= 4).")

    unique_weights: Optional[np.ndarray] = None
    if weights is not None:
        w_in = np.asarray(weights, dtype=np.float64)
        if w_in.shape != (len(pts_elev),):
            raise ValueError(f"weights must have length {len(pts_elev)}, got {w_in.shape}.")
        unique_weights = w_in[u_to_orig]

    # 2. Condition coordinates: subtract centroid and divide by sigma
    centroid = unique_pts.mean(axis=0)
    data_scaled = (unique_pts - centroid) / sig
    seed_scaled = (seed_elev - centroid) / sig

    if cfg.jitter > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        data_scaled = data_scaled + gen.normal(0.0, cfg.jitter / np.mean(sig), size=data_scaled.shape)

    # 3. Soft point classification (data points only, scaled space)
    soft_weights = np.ones(n_data, dtype=np.float64)
    is_soft = np.zeros(n_data, dtype=bool)
    if cfg.soft.mode != "off":
        soft_weights = _compute_support_weights(
            data_scaled,
            cfg.soft,
            catalog_weights=unique_weights,
            alpha_for_absolute=alpha_max_cap,
        )
        is_soft = soft_weights < cfg.soft.w_soft

    if cfg.soft.mode == "exclude":
        hard_local = np.flatnonzero(~is_soft)
        soft_local = np.flatnonzero(is_soft)
        if len(hard_local) < 4:
            raise ValueError(
                f"Only {len(hard_local)} hard points remain after soft exclusion (need >= 4)."
            )
    else:
        hard_local = np.arange(n_data, dtype=int)
        soft_local = np.flatnonzero(is_soft)

    tri_data_scaled = data_scaled[hard_local]
    tri_data_weights = soft_weights[hard_local]
    tri_data_orig = u_to_orig[hard_local]

    # 4. Open-direction planar cap lattice (hard points only determine w_top & footprint)
    open_dir_world: Optional[np.ndarray] = None
    w_top_world: Optional[float] = None
    open_basis: Optional[np.ndarray] = None
    if cfg.open.open_dir is not None:
        cap_pts_scaled, w_top_world, open_dir_world, open_basis = _build_cap_lattice(
            hard_pts_scaled=tri_data_scaled,
            open_cfg=cfg.open,
            sigma=cfg.sigma,
            centroid=centroid,
            alpha_max_scaled=alpha_max_cap,
        )
        points_scaled = np.vstack([tri_data_scaled, cap_pts_scaled])
        is_cap_vertex = np.zeros(len(points_scaled), dtype=bool)
        is_cap_vertex[len(tri_data_scaled):] = True
        orig_index_map = np.concatenate([
            tri_data_orig,
            np.full(len(cap_pts_scaled), -1, dtype=int),
        ])
        pt_weights_used = np.concatenate([
            tri_data_weights,
            np.ones(len(cap_pts_scaled), dtype=np.float64),
        ])
    else:
        points_scaled = tri_data_scaled
        is_cap_vertex = np.zeros(len(points_scaled), dtype=bool)
        orig_index_map = tri_data_orig
        pt_weights_used = tri_data_weights

    # 5. Delaunay triangulation
    tri = Delaunay(points_scaled, qhull_options="Qbb Qc Qz Q12")
    simplices = tri.simplices.astype(np.int64)
    neighbors = tri.neighbors.astype(np.int64)

    # 6. Vectorized tetrahedron scores & sliver filtering
    scores, vol_scaled, _cc, n_degenerate, n_slivers = _compute_tet_scores(
        points_scaled=points_scaled,
        simplices=simplices,
        is_cap_vertex=is_cap_vertex,
        data_pts_scaled=tri_data_scaled,
        score_cfg=cfg.score,
        soft_cfg=cfg.soft,
        point_weights_used=pt_weights_used,
    )
    tet_volumes_world = vol_scaled * float(sig[0] * sig[1] * sig[2])

    # 7. Exit tagging & cap eligibility assertion
    cap_tet_mask, exit_open, exit_closed = _compute_exit_masks(simplices, neighbors, is_cap_vertex)
    if cfg.open.open_dir is not None:
        if not np.any(cap_tet_mask) or not np.any(scores[cap_tet_mask] > alpha_max_cap):
            raise CapNotEligible(
                "Synthetic cap tetrahedra do not satisfy score > alpha_max (check q_min or cap_z)."
            )
        # Clamp cap-tet scores by local real-data clearance to prevent horizontal mushrooming across dense rock
        assert open_basis is not None
        cap_idx = np.flatnonzero(cap_tet_mask & (scores > -np.inf))
        if len(cap_idx) > 0:
            pts_uvw = points_scaled @ open_basis.T
            simp_c = simplices[cap_idx]
            verts_uvw = pts_uvw[simp_c]
            is_d = ~is_cap_vertex[simp_c]
            cnt_d = is_d.sum(axis=1)
            ok = cnt_d > 0
            w_loc = np.zeros(len(cap_idx), dtype=np.float64)
            w_loc[ok] = (verts_uvw[ok, :, 2] * is_d[ok]).sum(axis=1) / cnt_d[ok]
            uv_c = verts_uvw[:, :, :2].mean(axis=1)
            p_loc_scaled = np.column_stack([uv_c, w_loc]) @ open_basis
            tree_data = cKDTree(tri_data_scaled)
            k_q = min(cfg.score.k_dtm, len(tri_data_scaled)) if cfg.score.score == "dtm" else 1
            d_raw, _ = tree_data.query(p_loc_scaled, k=k_q)
            d_real = (
                np.asarray(d_raw, dtype=np.float64)
                if k_q == 1
                else np.sqrt(np.mean(np.square(d_raw), axis=1))
            )
            scores[cap_idx] = np.where(ok, np.minimum(scores[cap_idx], d_real), -np.inf)

    # 8. Seed lookup & maximin widest-path flood
    t0, snap_dist = _locate_seed_tet(tri, seed_scaled, scores, points_scaled, cfg)
    c_level = maximin_levels(
        neighbors,
        scores,
        t0,
        cap_tet_mask=cap_tet_mask if cfg.open.open_dir is not None else None,
    )

    alpha_seed_max = float(c_level[t0])
    alpha_leak = float(np.max(c_level[exit_closed])) if np.any(exit_closed) else -np.inf

    if alpha >= alpha_seed_max:
        raise SeedNotInVoid(
            f"alpha={alpha} >= alpha_seed_max={alpha_seed_max:.6g}; seed is not in void."
        )
    if alpha_leak >= alpha_seed_max and on_leak == "raise":
        raise NoClosedVoidRange(
            f"No closed void range: alpha_leak={alpha_leak:.6g} >= alpha_seed_max={alpha_seed_max:.6g}."
        )

    void_mask = c_level > alpha
    leak = bool(np.any(exit_closed & void_mask))
    reached_open = bool(np.any(cap_tet_mask & void_mask))
    if leak and on_leak == "raise":
        raise VoidLeakError(
            f"Void leaks to closed domain boundary at alpha={alpha} "
            f"(alpha_leak={alpha_leak:.6g})."
        )

    # 9. Restore world coordinates (and restore z sign for depth convention)
    points_world = points_scaled * sig + centroid
    if z_convention == "depth":
        points_world = points_world.copy()
        points_world[:, 2] = -points_world[:, 2]

    # Resolve z_ref in elevation-up frame
    z_ref_world: Optional[float] = None
    if cfg.open.open_dir is not None:
        if cfg.open.z_ref is not None:
            z_ref_world = -float(cfg.open.z_ref) if z_convention == "depth" else float(cfg.open.z_ref)
        else:
            z_ref_world = w_top_world

    volume = float(np.sum(tet_volumes_world[void_mask]))
    (
        mesh_verts,
        mesh_faces,
        face_kind,
        used_vert_idx,
        area,
        area_data,
        area_cap,
        watertight,
        v_below_ref,
    ) = _extract_boundary_and_metrics(
        points_world=points_world,
        simplices=simplices,
        neighbors=neighbors,
        is_cap_vertex=is_cap_vertex,
        void_mask=void_mask,
        volume=volume,
        tet_volumes_world=tet_volumes_world,
        open_dir_world=open_dir_world,
        z_ref_world=z_ref_world,
        z_convention=z_convention,
        repair=cfg.repair,
    )

    # 10. Intruder report (for soft points)
    soft_report: Optional[pd.DataFrame] = None
    if compute_soft_report and cfg.soft.mode != "off" and len(soft_local) > 0:
        s_pts_scaled = data_scaled[soft_local]
        s_orig_idx = u_to_orig[soft_local]
        s_w = soft_weights[soft_local]

        s_tets = tri.find_simplex(s_pts_scaled)
        s_c_local = np.where(s_tets >= 0, c_level[np.maximum(s_tets, 0)], -np.inf)
        s_inside = s_c_local > alpha

        hard_tree = cKDTree(tri_data_scaled)
        d_nn_scaled, _ = hard_tree.query(s_pts_scaled, k=1)
        # Convert scaled distance to approximate world distance using mean sigma when isotropic
        if np.allclose(sig, sig[0]):
            d_nn_world = d_nn_scaled * sig[0]
        else:
            d_nn_world = d_nn_scaled

        dv_loo = np.full(len(soft_local), np.nan, dtype=np.float64)
        if cfg.soft.max_loo > 0 and cfg.soft.mode in ("exclude", "attenuate", "mc"):
            inside_order = np.flatnonzero(s_inside)
            if len(inside_order) > 0:
                order = inside_order[np.argsort(-d_nn_world[inside_order])]
                order = order[: cfg.soft.max_loo]
                cfg_loo = VoidConfig(
                    score=cfg.score,
                    soft=SoftCfg(mode="off"),
                    open=cfg.open,
                    uq=cfg.uq,
                    sigma=cfg.sigma,
                    dedupe_tol=0.0,
                    jitter=0.0,
                    on_leak="flag",
                    seed_policy=cfg.seed_policy,
                    snap_max=cfg.snap_max,
                    repair=False,
                )
                base_hard_elev = unique_pts[hard_local]
                for row_i in order:
                    cand_pt = unique_pts[soft_local[row_i]][None, :]
                    pts_with = np.vstack([base_hard_elev, cand_pt])
                    try:
                        res_loo = _run_single_pass(
                            pts_with,
                            seed_elev,
                            alpha,
                            alpha_max_cap,
                            z_convention=z_convention,
                            cfg=cfg_loo,
                            weights=None,
                            rng=None,
                            on_leak_override="flag",
                            compute_soft_report=False,
                        )
                        dv_loo[row_i] = res_loo.volume - volume
                    except VoidHullError:
                        dv_loo[row_i] = np.nan

        soft_report = pd.DataFrame({
            "idx": s_orig_idx.astype(int),
            "w": s_w.astype(float),
            "inside_void": s_inside.astype(bool),
            "c_local": s_c_local.astype(float),
            "d_nn_hard": d_nn_world.astype(float),
            "dV_loo": dv_loo.astype(float),
        })

    elapsed = time.perf_counter() - t_start
    diagnostics: Dict[str, Any] = {
        "n_input": int(len(pts_elev)),
        "n_deduped": int(n_deduped),
        "n_data_used": int(len(tri_data_scaled)),
        "n_cap_vertices": int(np.sum(is_cap_vertex)),
        "n_tet": int(len(simplices)),
        "n_void_tets": int(np.sum(void_mask)),
        "n_degenerate": int(n_degenerate),
        "n_slivers_rejected": int(n_slivers),
        "n_soft": int(len(soft_local)),
        "n_intruders": int(soft_report["inside_void"].sum()) if soft_report is not None else 0,
        "seed_tet": int(t0),
        "snap_dist": snap_dist,
        "elapsed_s": float(elapsed),
        "backend": "numba" if (HAS_NUMBA and len(scores) >= 200) else "python",
    }

    return VoidResult(
        alpha=float(alpha),
        config=cfg.to_dict(),
        tri_simplices=simplices,
        points_used=points_world,
        is_cap_vertex=is_cap_vertex,
        c_level=c_level,
        void_mask=void_mask,
        volume=volume,
        mesh_vertices=mesh_verts,
        mesh_faces=mesh_faces,
        face_kind=face_kind,
        area=area,
        area_data=area_data,
        area_cap=area_cap,
        V_below_ref=v_below_ref,
        reached_open=reached_open,
        leak=leak,
        alpha_seed_max=alpha_seed_max,
        alpha_leak=alpha_leak,
        soft_report=soft_report,
        watertight=watertight,
        diagnostics=diagnostics,
        _neighbors=neighbors,
        _tet_volumes_world=tet_volumes_world,
        _exit_closed=exit_closed,
        _exit_open=exit_open,
        _cap_tet_mask=cap_tet_mask,
        _orig_index_map=orig_index_map,
        _mesh_used_vertex_indices=used_vert_idx,
        _open_dir_world=open_dir_world,
        _z_ref_world=z_ref_world,
        _z_convention=z_convention,
        _repair=cfg.repair,
        _sigma=cfg.sigma,
    )


def build_void(
    points: np.ndarray,
    seed: Sequence[float],
    alpha: float,
    *,
    z_convention: Literal["elevation", "depth"],
    cfg: Optional[VoidConfig] = None,
    weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> VoidResult:
    """Extract the connected alpha-complement void containing ``seed`` at threshold ``alpha``."""
    _validate_z_convention(z_convention)
    pts, sd = _validate_points_and_seed(points, seed)
    alpha_f = float(alpha)
    if not np.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(f"alpha must be a finite non-negative number, got {alpha!r}.")
    config = cfg if cfg is not None else VoidConfig()

    if z_convention == "depth":
        pts_elev = pts.copy()
        pts_elev[:, 2] = -pts_elev[:, 2]
        seed_elev = sd.copy()
        seed_elev[2] = -seed_elev[2]
    else:
        pts_elev = pts
        seed_elev = sd

    return _run_single_pass(
        pts_elev,
        seed_elev,
        alpha_f,
        alpha_max_cap=alpha_f,
        z_convention=z_convention,
        cfg=config,
        weights=weights,
        rng=rng,
    )


def sweep_alpha(
    points: np.ndarray,
    seed: Sequence[float],
    alphas: Sequence[float],
    *,
    z_convention: Literal["elevation", "depth"],
    cfg: Optional[VoidConfig] = None,
    weights: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> AlphaSweepResult:
    """Compute exact V(alpha), A(alpha), and leak flags across ``alphas`` in a single maximin pass."""
    _validate_z_convention(z_convention)
    pts, sd = _validate_points_and_seed(points, seed)
    alpha_arr = np.sort(np.asarray(alphas, dtype=np.float64))
    if alpha_arr.ndim != 1 or len(alpha_arr) == 0:
        raise ValueError("alphas must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(alpha_arr)) or np.any(alpha_arr < 0.0):
        raise ValueError("alphas must contain finite non-negative values.")

    config = cfg if cfg is not None else VoidConfig()
    if z_convention == "depth":
        pts_elev = pts.copy()
        pts_elev[:, 2] = -pts_elev[:, 2]
        seed_elev = sd.copy()
        seed_elev[2] = -seed_elev[2]
    else:
        pts_elev = pts
        seed_elev = sd

    alpha_min = float(alpha_arr[0])
    alpha_max = float(alpha_arr[-1])

    base_res = _run_single_pass(
        pts_elev,
        seed_elev,
        alpha_min,
        alpha_max_cap=alpha_max,
        z_convention=z_convention,
        cfg=config,
        weights=weights,
        rng=rng,
        on_leak_override="flag",
        compute_soft_report=False,
    )

    # Exact piecewise-constant V(alpha) curve from sorting connection levels
    reached = np.isfinite(base_res.c_level) & (base_res.c_level > -np.inf)
    r_levels = base_res.c_level[reached]
    r_vols = base_res._tet_volumes_world[reached]
    order = np.argsort(r_levels)[::-1]
    exact_alphas = r_levels[order]
    exact_volumes = np.cumsum(r_vols[order])

    volumes = np.zeros(len(alpha_arr), dtype=np.float64)
    areas = np.zeros(len(alpha_arr), dtype=np.float64)
    leaks = np.zeros(len(alpha_arr), dtype=bool)
    reached_open = np.zeros(len(alpha_arr), dtype=bool)

    for i, a in enumerate(alpha_arr):
        af = float(a)
        if af >= base_res.alpha_seed_max:
            volumes[i] = 0.0
            areas[i] = 0.0
            leaks[i] = False
            reached_open[i] = False
            continue
        sub = base_res.rethreshold(af, on_leak="flag")
        volumes[i] = sub.volume
        areas[i] = sub.area
        leaks[i] = sub.leak
        reached_open[i] = sub.reached_open

    return AlphaSweepResult(
        alphas=alpha_arr,
        volumes=volumes,
        areas=areas,
        leaks=leaks,
        reached_open=reached_open,
        alpha_leak=base_res.alpha_leak,
        alpha_seed_max=base_res.alpha_seed_max,
        exact_alphas=exact_alphas,
        exact_volumes=exact_volumes,
        config=base_res.config,
        base_result=base_res,
    )


def monte_carlo(
    points: np.ndarray,
    seed: Sequence[float],
    alphas: Sequence[float],
    *,
    z_convention: Literal["elevation", "depth"],
    cfg: Optional[VoidConfig] = None,
    n: Optional[int] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    grid_dx: Optional[float] = None,
    weights: Optional[np.ndarray] = None,
    point_sigma: Optional[np.ndarray] = None,
) -> MonteCarloResult:
    """Run Monte Carlo uncertainty quantification for a seeded 3D void.

    Performs Bernoulli thinning (if ``soft.mode == "mc"``) and Gaussian
    position perturbations (from ``point_sigma`` or ``cfg.sigma``/``cfg.jitter``),
    returning volume quantiles ``p10/p50/p90``, seed-hit/leak rates, optional
    3D ``P(void | seed)`` voxel grid, and marching-cubes iso-surface meshes.
    """
    _validate_z_convention(z_convention)
    pts, sd = _validate_points_and_seed(points, seed)
    alpha_arr = np.sort(np.asarray(alphas, dtype=np.float64))
    if alpha_arr.ndim != 1 or len(alpha_arr) == 0:
        raise ValueError("alphas must be a non-empty 1D sequence.")

    config = cfg if cfg is not None else VoidConfig()
    n_runs = int(n) if n is not None else config.uq.n
    if n_runs < 1:
        raise ValueError(f"n must be >= 1, got {n_runs!r}.")
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    if z_convention == "depth":
        pts_elev = pts.copy()
        pts_elev[:, 2] = -pts_elev[:, 2]
        seed_elev = sd.copy()
        seed_elev[2] = -seed_elev[2]
    else:
        pts_elev = pts
        seed_elev = sd

    # Support probabilities for MC thinning
    n_pts = len(pts_elev)
    thin_probs: Optional[np.ndarray] = None
    if config.soft.mode == "mc":
        sig = np.asarray(config.sigma, dtype=np.float64)
        scaled_for_sup = (pts_elev - pts_elev.mean(axis=0)) / sig
        w_sup = _compute_support_weights(
            scaled_for_sup,
            config.soft,
            catalog_weights=weights,
            alpha_for_absolute=float(alpha_arr[-1]),
        )
        thin_probs = np.maximum(w_sup, config.soft.pi_min)

    # Validate point_sigma if supplied
    psig: Optional[np.ndarray] = None
    if point_sigma is not None:
        psig = np.asarray(point_sigma, dtype=np.float64)
        if psig.shape not in ((n_pts, 3), (n_pts, 3, 3)):
            raise ValueError(
                f"point_sigma must have shape ({n_pts}, 3) or ({n_pts}, 3, 3), got {psig.shape}."
            )

    # Optional 3D raster grid for P(void | seed)
    dx = grid_dx if grid_dx is not None else config.uq.grid_dx
    p_void_grid: Optional[np.ndarray] = None
    grid_origin: Optional[np.ndarray] = None
    grid_pts: Optional[np.ndarray] = None
    grid_shape: Optional[Tuple[int, int, int]] = None
    if dx is not None:
        mins = pts_elev.min(axis=0)
        maxs = pts_elev.max(axis=0)
        axes = [np.arange(mins[k], maxs[k] + dx, dx) for k in range(3)]
        gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        grid_shape = gx.shape
        grid_origin = np.array([axes[0][0], axes[1][0], axes[2][0]], dtype=np.float64)
        grid_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        p_void_grid = np.zeros(grid_shape, dtype=np.float64)

    # For MC realizations, run with soft.mode="off" (thinning already applied externally)
    run_cfg = VoidConfig(
        score=config.score,
        soft=SoftCfg(mode="off"),
        open=config.open,
        uq=config.uq,
        sigma=config.sigma,
        dedupe_tol=config.dedupe_tol,
        jitter=0.0,
        on_leak="flag",
        seed_policy=config.seed_policy,
        snap_max=config.snap_max,
        repair=False,
    )

    volumes_all = np.zeros((n_runs, len(alpha_arr)), dtype=np.float64)
    leaks_all = np.zeros((n_runs, len(alpha_arr)), dtype=bool)
    open_all = np.zeros((n_runs, len(alpha_arr)), dtype=bool)
    seed_hits = 0

    sig_vec = np.asarray(config.sigma, dtype=np.float64)
    apply_global_jitter = (psig is None) and (config.jitter > 0.0)
    alpha_ref_grid = float(alpha_arr[len(alpha_arr) // 2])
    alpha_max = float(alpha_arr[-1])

    for r in range(n_runs):
        cur_pts = pts_elev.copy()
        if psig is not None:
            if psig.ndim == 2:
                cur_pts += gen.normal(0.0, 1.0, size=cur_pts.shape) * psig
            else:
                # Per-event covariance matrices (n, 3, 3)
                noise = np.empty_like(cur_pts)
                for i in range(n_pts):
                    noise[i] = gen.multivariate_normal(np.zeros(3), psig[i])
                cur_pts += noise
        elif apply_global_jitter:
            cur_pts += gen.normal(0.0, config.jitter, size=cur_pts.shape)

        if thin_probs is not None:
            keep = gen.random(n_pts) < thin_probs
            if int(np.sum(keep)) < 4:
                continue
            cur_pts = cur_pts[keep]

        try:
            res = _run_single_pass(
                cur_pts,
                seed_elev,
                float(alpha_arr[0]),
                alpha_max_cap=alpha_max,
                z_convention="elevation",
                cfg=run_cfg,
                weights=None,
                rng=gen,
                on_leak_override="flag",
                compute_soft_report=False,
            )
            seed_hits += 1
            for j, a in enumerate(alpha_arr):
                af = float(a)
                if af >= res.alpha_seed_max:
                    continue
                mask_j = res.c_level > af
                volumes_all[r, j] = float(np.sum(res._tet_volumes_world[mask_j]))
                leaks_all[r, j] = bool(np.any(res._exit_closed & mask_j))
                open_all[r, j] = bool(np.any(res._cap_tet_mask & mask_j))

            if p_void_grid is not None and grid_pts is not None and grid_shape is not None:
                if alpha_ref_grid < res.alpha_seed_max:
                    tri_r = Delaunay(res.points_used, qhull_options="Qbb Qc Qz Q12")
                    simp_ids = tri_r.find_simplex(grid_pts)
                    inside = np.zeros(len(grid_pts), dtype=bool)
                    valid = simp_ids >= 0
                    if np.any(valid):
                        # Map via tet centroid lookup into res.c_level (Delaunay order may differ)
                        # Build centroid tree or use exact simplex match
                        res_tree = cKDTree(res.points_used[res.tri_simplices].mean(axis=1))
                        void_mask_ref = res.c_level > alpha_ref_grid
                        # Faster & exact: query our own tri_r from res.points_used directly via simplex
                        if len(tri_r.simplices) == len(res.tri_simplices):
                            res_cent = res.points_used[res.tri_simplices].mean(axis=1)
                            tri_cent = res.points_used[tri_r.simplices].mean(axis=1)
                            _, map_idx = cKDTree(res_cent).query(tri_cent, k=1)
                            inside[valid] = void_mask_ref[map_idx[simp_ids[valid]]]
                        else:
                            q_cent = res.points_used[tri_r.simplices[simp_ids[valid]]].mean(axis=1)
                            _, map_idx = res_tree.query(q_cent, k=1)
                            inside[valid] = void_mask_ref[map_idx]
                    p_void_grid += inside.reshape(grid_shape)
        except VoidHullError:
            # Seed not in void for this realization => V_r = 0, seed_hit_r = False
            continue

    if p_void_grid is not None:
        p_void_grid /= float(n_runs)

    v_p10 = np.percentile(volumes_all, 10, axis=0)
    v_p50 = np.percentile(volumes_all, 50, axis=0)
    v_p90 = np.percentile(volumes_all, 90, axis=0)

    # Extract marching-cubes iso-surfaces
    iso_meshes: Dict[float, Any] = {}
    if (
        p_void_grid is not None
        and grid_origin is not None
        and dx is not None
        and HAS_SKIMAGE
        and marching_cubes is not None
    ):
        from .geometry3d import Trimesh3d

        for lv in config.uq.iso_levels:
            if float(p_void_grid.min()) < lv < float(p_void_grid.max()):
                verts, faces, _norms, _vals = marching_cubes(
                    p_void_grid,
                    level=lv,
                    spacing=(dx, dx, dx),
                )
                verts = verts + grid_origin
                if z_convention == "depth":
                    verts[:, 2] = -verts[:, 2]
                    faces = faces[:, [0, 2, 1]]
                iso_meshes[float(lv)] = Trimesh3d(
                    vertices=verts.astype(np.float64),
                    faces=faces.astype(int),
                    metadata={"geom_type": "void_mc_iso", "iso_level": float(lv)},
                )

    out_origin = grid_origin.copy() if grid_origin is not None else None
    if out_origin is not None and z_convention == "depth":
        out_origin[2] = -out_origin[2]

    return MonteCarloResult(
        alphas=alpha_arr,
        volumes_all=volumes_all,
        v_p10=v_p10,
        v_p50=v_p50,
        v_p90=v_p90,
        seed_hit_rate=float(seed_hits / n_runs),
        leak_rate=np.mean(leaks_all, axis=0),
        reached_open_rate=np.mean(open_all, axis=0),
        grid_origin=out_origin,
        grid_dx=float(dx) if dx is not None else None,
        p_void_grid=p_void_grid,
        iso_meshes=iso_meshes,
        config=config.to_dict(),
        diagnostics={
            "n_runs": n_runs,
            "seed_hits": seed_hits,
            "z_convention": z_convention,
            "alpha_grid_ref": alpha_ref_grid,
        },
    )
