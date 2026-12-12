import itertools
import re
import threading
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self, cast

import cachetools
import cf_xarray  # noqa: F401
import numbagg
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj
import rasterix
import triangular
from affine import Affine
from numba_celltree import CellTree2d
from pyproj import CRS
from pyproj.aoi import BBox
from scipy.spatial import KDTree

import xarray as xr
from xarray.core.indexing import IndexSelResult
from xpublish_tiles.config import config
from xpublish_tiles.healpix import (
    HealpixGridInfo,
    antimeridian_cells,
    bbox_cell_ids,
    coarse_level,
    nested_to_fyx,
)
from xpublish_tiles.lib import (
    Fill,
    InvalidCoordinateValues,
    PointQueryNotSupportedError,
    UnsupportedGridError,
    VariableNotFoundError,
    _coarsen_indices_impl,
    _prevent_slice_overlap,
    anynotfinite,
    cf_get,
    coarsen_mean_pad,
    crs_repr,
    fill_rings_from_corners,
    max_polygon_cells,
    max_render_shape,
    round_bbox,
    suppress_cf_dangling_ref_warnings,
    sync_load_async,
    unwrap,
)
from xpublish_tiles.locate import locate_in_quads
from xpublish_tiles.logger import get_context_logger, log_duration, logger
from xpublish_tiles.projections import (
    aeqd_to_4326,
    is_degree_geographic,
    transformer_from_crs,
)
from xpublish_tiles.ugrid import MeshTopology, detect_mesh, load_connectivity
from xpublish_tiles.utils import (
    NUMBA_THREADING_LOCK,
    cf_ref_attr,
    normalize_longitude_deg,
    time_debug,
    xarray_object_key,
)

if TYPE_CHECKING:
    import shapely

GRID_DETECTION_LOCK = threading.Lock()

DEFAULT_CRS = CRS.from_epsg(4326)
MAX_COORD_VAR_NBYTES = 1 * 1024 * 1024 * 1024


@dataclass
class UgridIndexer:
    """Dataclass for UGRID indexing results from CellTreeIndex.sel."""

    vertices: np.ndarray | pd.Index
    connectivity: np.ndarray
    # face indices that intersect the anti-meridian
    antimeridian_vertices: dict[str, np.ndarray]
    face_indices: np.ndarray | None = None

    @property
    def size(self) -> int:
        return self.vertices.size


@dataclass
class HealpixIndexer:
    """Dataclass for Healpix indexing results from Healpix.sel."""

    indices: np.ndarray | slice
    # boolean mask aligned with `indices`, marking cells that touch the anti-meridian
    antimeridian_mask: np.ndarray

    @property
    def is_empty(self) -> bool:
        idx = self.indices
        if isinstance(idx, slice):
            return idx == slice(0, 0)
        return len(idx) == 0

    def size(self, dim_size: int | None = None) -> int:
        idx = self.indices
        if isinstance(idx, np.ndarray):
            return idx.size
        start = idx.start if idx.start is not None else 0
        if idx.stop is not None:
            stop = idx.stop
        elif dim_size is not None:
            stop = dim_size
        else:
            raise ValueError("dim_size is required for open-ended slices")
        return stop - start


@dataclass
class GeometryIndexer:
    """Positions on the feature dim selected by Features.sel."""

    indices: np.ndarray

    @property
    def is_empty(self) -> bool:
        return self.indices.size == 0


@dataclass
class HealpixCubeIndexer(HealpixIndexer):
    """One face rectangle of a (face, y, x) HEALPix cube; ``indices`` are positions in the gathered cell dim."""

    cell_ids: np.ndarray  # sorted uint64 nested ids at ``level``
    level: int
    face: int
    y: slice  # fine rows read
    x: slice  # fine cols read
    factor: int  # 2**k block size
    ys: np.ndarray  # coarse row of each cell inside the rectangle
    xs: np.ndarray  # coarse col of each cell inside the rectangle


@dataclass
class FacetedIndexer:
    """Wraps per-face bbox selections for FacetedGridSystem.sel().

    Each entry in ``selections`` is a per-face ``Slicers`` dict carrying the
    face's X/Y slicers plus a ``face_dim → [slice(i, i+1)]`` entry that
    encodes which face it is.``.
    """

    selections: "list[Slicers]"


# Union type for a single slicer entry returned by GridSystem.sel().
# Each dim maps to a list of these (see DimSlicers / Slicers below).
Slicer = slice | Fill | UgridIndexer | HealpixIndexer | FacetedIndexer | GeometryIndexer
DimSlicers = list[Slicer]
Slicers = dict[str, DimSlicers]
PointIndexers = dict[str, npt.NDArray[np.int64]]


def _sync_load_coords(ds: xr.Dataset, *names: Hashable) -> None:
    """Load only ``names`` in place. ``ds[[X, Y]]`` also keeps other coordinates on
    those dims (e.g. ``ancillary_variables`` flags), and loading it reads them in full."""
    subset = ds[list(names)]
    sync_load_async(subset.drop_vars([c for c in subset.coords if c not in names]))


def _face_slicers_are_empty(slicers: dict[str, list]) -> bool:
    """Return True if any dim in the slicers resolves to zero-size."""
    for slicer_list in slicers.values():
        if not slicer_list:
            return True
        total = 0
        for s in slicer_list:
            if isinstance(s, slice):
                start = s.start or 0
                stop = s.stop if s.stop is not None else 0
                total += max(0, stop - start)
            else:
                total += 1
        if total == 0:
            return True
    return False


@dataclass
class GridMetadata:
    """Grid metadata with coordinate names, CRS, and grid class.

    ``face_dim`` is set only for faceted grids (currently ``CubedSphere``),
    where it identifies the dimension that enumerates faces (size 6 for GFDL
    / GMAO mosaic gridspec).
    """

    X: str
    Y: str
    crs: CRS
    grid_cls: type["GridSystem"]
    face_dim: str | None = None
    mesh: MeshTopology | None = None

    def __repr__(self) -> str:
        face = f", face_dim={self.face_dim!r}" if self.face_dim is not None else ""
        mesh = f", mesh={self.mesh.name!r}" if self.mesh is not None else ""
        return (
            f"GridMetadata(X={self.X!r}, Y={self.Y!r}, "
            f"crs={crs_repr(self.crs)}, grid_cls={self.grid_cls.__name__}{face}{mesh})"
        )


@dataclass
class GridMappingInfo:
    """Information about a grid mapping and its coordinates.

    The grid_mapping dict contains attrs from either:
    - CF convention: grid_mapping_var.attrs (e.g., spatial_ref.attrs)
    - GeoZarr convention: spatial: and proj: attributes
    """

    grid_mapping: dict[str, Any]
    crs: CRS | None
    coordinates: tuple[str, ...] | None
    # Variable name (e.g., "spatial_ref"), not the CF attr grid_mapping_name (e.g., "healpix")
    grid_mapping_var_name: str | None = None

    def __repr__(self) -> str:
        gm_repr = (
            f"<attrs from {self.grid_mapping_var_name!r}>"
            if self.grid_mapping_var_name is not None
            else f"<{len(self.grid_mapping)} attrs>"
        )
        return (
            f"GridMappingInfo(grid_mapping={gm_repr}, "
            f"crs={crs_repr(self.crs)}, coordinates={self.coordinates!r})"
        )


# Regex patterns for coordinate detection
X_COORD_PATTERN = re.compile(
    r"^(x|i|xi|nlon|rlon|ni)[a-z0-9_]*$|^x?(nav_lon|lon|glam)[a-z0-9_]*$",
    re.IGNORECASE,
)
Y_COORD_PATTERN = re.compile(
    r"^(y|j|eta|nlat|rlat|nj)[a-z0-9_]*$|^y?(nav_lat|lat|gphi)[a-z0-9_]*$",
    re.IGNORECASE,
)
# Time-like names must never be taken as spatial dims: ``year`` matches
# Y_COORD_PATTERN (``y`` plus suffix), ``interval`` matches X_COORD_PATTERN.
TIME_COORD_PATTERN = re.compile(
    r"^(t|time|min|minute|hour|day|week|month|year|season|step|"
    r"valid_time|forecast_reference_time|forecast_period)[a-z0-9_]*$",
    re.IGNORECASE,
)
# Base tokens that name an axis exactly, rather than by prefix.
_EXACT_COORD_TOKENS = frozenset(
    {"x", "i", "xi", "nlon", "rlon", "ni", "y", "j", "eta", "nlat", "rlat", "nj"}
)


def match_coord_dim(pattern: re.Pattern, dims: Iterable[Hashable]) -> str | None:
    """Pick the dim best matching an axis pattern, vetoing time-like names.

    Prefers an exact token (``y``) over a prefix match (``yc``) so that dim
    ordering does not decide the axis.
    """
    candidates = [
        d
        for dim in dims
        if pattern.match(d := str(dim)) and not TIME_COORD_PATTERN.match(d)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda d: (d.lower() not in _EXACT_COORD_TOKENS, len(d)))


_GRID_CACHE = cachetools.LRUCache(maxsize=config["grid_cache_max_size"])


# Sentinel cached when detection fails, so a repeat lookup for the same
# (xpublish_id, dim-signature) fails immediately.
@dataclass(frozen=True)
class _DetectionFailure:
    reason: str


def _cell_min_max(
    corners: np.ndarray, *, xaxis: int, yaxis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell element-wise (min, max) over the 4 corners of each cell.

    ``corners`` has shape ``(ny+1, nx+1)`` in ``(yaxis, xaxis)`` order. Returns
    arrays shaped ``(ny, nx)`` in the same axis order, direction-agnostic.
    """
    assert corners.ndim == 2

    def pick(y: slice, x: slice) -> tuple[slice, slice]:
        return (y, x) if yaxis == 0 else (x, y)

    sl0, sl1 = slice(None, -1), slice(1, None)
    c00 = corners[pick(sl0, sl0)]
    c01 = corners[pick(sl0, sl1)]
    c10 = corners[pick(sl1, sl0)]
    c11 = corners[pick(sl1, sl1)]
    mn = np.minimum(c00, c01)
    np.minimum(mn, c10, out=mn)
    np.minimum(mn, c11, out=mn)
    mx = np.maximum(c00, c01)
    np.maximum(mx, c10, out=mx)
    np.maximum(mx, c11, out=mx)
    return mn, mx


def _bounds_from_mask(mask: np.ndarray, *, axis: int, size: int) -> tuple[int, int]:
    """Bounding (start, stop) indices along the axis *perpendicular* to ``axis``
    of the True region in ``mask``, clamped to ``[0, size]``.

    ``axis`` is the axis to reduce over (collapse via ``.any``). Returns
    ``(0, 0)`` if no cell is True.
    """
    idx = np.flatnonzero(mask.any(axis=axis))
    if idx.size == 0:
        return 0, 0
    return int(idx[0]), min(int(idx[-1]) + 1, size)


def _bounds_from_combined(
    *,
    lat_mask: np.ndarray,
    x_min: np.ndarray,
    x_max: np.ndarray,
    lon_slices: tuple[slice, ...],
    xaxis: int,
    yaxis: int,
    Ylen: int,
    Xlen: int,
    combine: np.ufunc = np.logical_and,
    seam_mask: np.ndarray | None = None,
) -> tuple[list[int], list[int], list[slice]]:
    """Per-slice combine of ``lat_mask`` with the slice's lon_mask, reduced to
    a per-slice bounding box. Returns ``(y_starts, y_stops, x_indexers)``;
    callers union the y-range and apply any outer offset.

    Set ``combine`` to ``np.logical_and`` for the normal AABB selection,
    or ``np.logical_or`` for the polar-cap cube-edge-seam fallback
    where the intersection is empty but a union AABB over both candidate sets is desired.

    ``seam_mask`` (polar-cap only) flags cells whose naive lon AABB is
    meaningless because they straddle the 0/360 seam; such cells are OR'd into
    the per-slice lon_mask so they always pass the longitude test.
    """
    y_starts: list[int] = []
    y_stops: list[int] = []
    x_indexers: list[slice] = []
    mask = np.full(x_min.shape, False, dtype=np.bool_)
    for sl in lon_slices:
        mask |= x_min <= sl.stop
        mask &= x_max >= sl.start
        if seam_mask is not None:
            mask |= seam_mask
        combine(mask, lat_mask, out=mask)
        if mask.any():
            y_s, y_e = _bounds_from_mask(mask, axis=xaxis, size=Ylen)
            x_s, x_e = _bounds_from_mask(mask, axis=yaxis, size=Xlen)
            y_starts.append(y_s)
            y_stops.append(y_e)
            x_indexers.append(slice(x_s, x_e))
        mask[:] = False
    return y_starts, y_stops, x_indexers


def _get_xy_pad(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x_pad = numbagg.nanmax(np.abs(np.diff(x)))
    y_pad = numbagg.nanmax(np.abs(np.diff(y)))
    return x_pad, y_pad


def _convert_longitude_slice(
    lon_slice: slice, *, left_break: float, right_break: float
) -> tuple[slice, ...]:
    """
    Convert longitude slice to match the coordinate system of the dataset.

    Handles conversion between arbitrary longitude coordinate systems with different
    offsets (e.g., -180→180, 0→360, or rolled systems like 90→450).
    May return multiple slices when selection crosses dataset boundaries
    defined by `left_break` and `right_break`.

    Parameters
    ----------
    lon_slice : slice
        Input longitude slice (potentially in different coordinate system)
    left_break : float
        Left boundary of the coordinate system (e.g., -180, 0)
    right_break : float
        Right boundary of the coordinate system (e.g., 180, 360)

    Returns
    -------
    tuple[slice, ...]
        Converted slice(s) that match dataset's coordinate system.
        Returns tuple of slices when selection crosses boundaries or spans multiple periods.
    """
    if lon_slice.start is None or lon_slice.stop is None:
        raise ValueError("start and stop should not be None")

    assert lon_slice.step is None, lon_slice.step

    # https://github.com/developmentseed/morecantile/issues/175
    # the precision in morecantile tile bounds isn't perfect,
    # a good way to test is `tms.bounds(Tile(0,0,0))` which should
    # match the spec exactly: https://docs.ogc.org/is/17-083r4/17-083r4.html#toc48
    # Example: tests/test_pipeline.py::test_pipeline_tiles[-90->90,0->360-wgs84_prime_meridian(2/2/1)]

    # Keep original values to preserve floating point precision when computing
    # wrapped bounds. Doing start + 360 - 360 can lose precision (e.g.,
    # 179.99999999999997 + 360 = 540.0, then 540.0 - 360 = 180.0, not 179.999...)
    original_start, original_stop = lon_slice.start, lon_slice.stop
    assert original_start <= original_stop, lon_slice

    # Normalize start and stop to be within or near the grid's coordinate range
    # by shifting them by multiples of 360
    # This is required to deal with cases where unwrapping changed
    # the longitude coordinates to be continuous
    coord_center = (left_break + right_break) / 2
    query_center = (original_start + original_stop) / 2

    # Calculate shift to align query center with coordinate center
    shift = round((coord_center - query_center) / 360) * 360
    start = original_start + shift
    stop = original_stop + shift

    # Now handle boundary crossing cases
    # Grid: [L=======R] where L=left_break, R=right_break
    if stop <= left_break:
        # Both below left boundary, shift up
        # [start,stop]  [L=======R]  →  [L===[start,stop]===R]
        net_shift = shift + 360
        return (slice(original_start + net_shift, original_stop + net_shift),)

    elif start >= right_break:
        # Both above right boundary, shift down
        # [L=======R]  [start,stop]  →  [L===[start,stop]===R]
        net_shift = shift - 360
        return (slice(original_start + net_shift, original_stop + net_shift),)

    elif start < left_break and stop <= right_break:
        # Crosses left boundary, split into two slices
        # [start,L=====stop,R]  →  [L,stop] + [start+360,R]
        slices = []
        # Use original + net_shift to preserve precision
        wrapped_start = original_start + (shift + 360)
        if wrapped_start <= right_break:
            slices.append(slice(wrapped_start, right_break))
        if left_break <= stop:
            slices.append(slice(left_break, stop))
        return tuple(slices) if slices else (slice(left_break, right_break),)

    elif start >= left_break and stop > right_break:
        # Crosses right boundary, split into two slices
        # [L,start=====R,stop]  →  [start,R] + [L,stop-360]
        slices = []
        if start <= right_break:
            slices.append(slice(start, right_break))
        # Use original + net_shift to preserve precision (compute shift-360 first!)
        wrapped_stop = original_stop + (shift - 360)
        if left_break <= wrapped_stop:
            slices.append(slice(left_break, wrapped_stop))
        return tuple(slices) if slices else (slice(left_break, right_break),)

    else:
        # Both within valid range
        # [L===[start,stop]===R]
        return (slice(start, stop),)


def _longitude_sel(
    xrindex: xr.indexes.PandasIndex | rasterix.RasterIndex,
    key: Hashable,
    lon_slice: slice,
    *,
    size: int,
    left_break: float,
    right_break: float,
    cell_left: Callable[[int], float],
    method=None,
    tolerance=None,
) -> list[slice]:
    """Split ``lon_slice`` at the breaks and ``sel`` each part on the non-periodic ``xrindex``.

    ``cell_left(i)`` is the left edge of cell ``i``.
    """
    all_indexers: list[slice] = []
    for slice_part in _convert_longitude_slice(
        lon_slice, left_break=left_break, right_break=right_break
    ):
        result = xrindex.sel({key: slice_part}, method=method, tolerance=tolerance)
        indexer = next(iter(result.dim_indexers.values()))
        start, stop, _ = indexer.indices(size)
        # Treat the stop endpoint as exclusive at exact cell boundaries:
        # if the last selected cell's left edge equals the query stop, its
        # center lies entirely past bbox.east and it should be excluded.
        # Otherwise two grids representing the same physical data but with
        # different longitude offsets (e.g. rolled) can select different
        # numbers of cells when the query lands on a cell edge.
        if stop > start and slice_part.stop is not None:
            if cell_left(stop - 1) == slice_part.stop:
                stop -= 1
        all_indexers.append(slice(start, stop))

    # Prevent overlap between adjacent slices
    return _prevent_slice_overlap(all_indexers)


def _sgrid_topology_var(ds: xr.Dataset) -> str | None:
    """Return the name of the SGRID grid topology variable in ``ds``, or
    ``None`` if there isn't one. Asserts there is at most one — multiple
    topologies in a single dataset would need explicit per-variable resolution
    via the data variable's ``grid`` attribute, which we don't support here.
    """
    topology_vars = ds.cf.cf_roles.get("grid_topology", [])
    if not topology_vars:
        return None
    assert len(topology_vars) == 1, (
        f"expected at most one cf_role=grid_topology variable, found {topology_vars}"
    )
    return str(topology_vars[0])


def _sgrid_node_for_face(ds: xr.Dataset, face_coord_name: str) -> str | None:
    """Resolve a face-located coord name to its node-located counterpart via
    SGRID metadata. Returns the parallel entry from ``node_coordinates`` by
    position in ``face_coordinates``. SGRID's spec example pairs them
    positionally (lon-lon, lat-lat); we add a length precondition to fail
    closed.
    """
    topology_name = _sgrid_topology_var(ds)
    if topology_name is None:
        return None
    var = ds[topology_name]
    face_coords = str(var.attrs.get("face_coordinates", "")).split()
    node_coords = str(cf_ref_attr(var, "node_coordinates") or "").split()
    if face_coord_name not in face_coords:
        return None
    if len(face_coords) != len(node_coords):
        return None
    return node_coords[face_coords.index(face_coord_name)]


def _resolve_corner_name(ds: xr.Dataset, name: str) -> str | None:
    """Return the corner/vertex variable name paired with ``name`` if present.

    Prefers SGRID ``node_coordinates`` (paired with ``face_coordinates`` on a
    ``cf_role: grid_topology`` variable); falls back to the GMAO
    ``corner_<name>`` naming convention.
    """
    sgrid_name = _sgrid_node_for_face(ds, name)
    if sgrid_name is not None and sgrid_name in ds.variables:
        return sgrid_name
    fallback = f"corner_{name}"
    if fallback in ds.variables:
        return fallback
    return None


def _corner_mesh(ds: xr.Dataset, name: str) -> np.ndarray | None:
    """Return a ``(ny+1, nx+1)`` vertex-mesh corner array for ``ds[name]``
    if the dataset provides one via either SGRID ``node_coordinates`` or the
    GMAO ``corner_*`` naming convention. Returns ``None`` otherwise.
    """
    corner_name = _resolve_corner_name(ds, name)
    if corner_name is None:
        return None
    return ds[corner_name].astype(np.float64).data


def _adjacent_pair(arr: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(arr[:-1], arr[1:])`` sliced along the given axis."""
    lo = [slice(None)] * arr.ndim
    hi = [slice(None)] * arr.ndim
    lo[axis] = slice(None, -1)
    hi[axis] = slice(1, None)
    return arr[tuple(lo)], arr[tuple(hi)]


def _min_nonzero_diff(hi: np.ndarray, lo: np.ndarray) -> float:
    """Minimum of ``|hi - lo|``, treating zeros as missing (0.0 if all zero)."""
    d = hi - lo
    np.abs(d, out=d)
    d[d == 0] = np.inf
    result = numbagg.nanmin(d)
    return 0.0 if np.isinf(result) else float(result)


def _has_longitude_seam(data: np.ndarray, *, width: float) -> bool:
    """True if adjacent longitudes jump by more than half a period along any
    axis — the signature of a ±``width`` discontinuity that ``unwrap`` fixes.

    Regional grids confined to a single longitude branch (e.g. [-98°, -36°])
    have no such jump, so unwrapping them is a costly no-op.
    """
    threshold = width / 2
    for axis in range(data.ndim):
        if data.shape[axis] < 2:
            continue
        # numbagg compiles on its first call, which costs about 1 s. A NaN compares False here too.
        if np.any(np.abs(np.diff(data, axis=axis)) > threshold):
            return True
    return False


def _compute_interval_bounds(centers: np.ndarray) -> np.ndarray:
    """
    Compute interval bounds from cell centers, handling non-uniform spacing.
    Handles both increasing and decreasing coordinate arrays.

    Parameters
    ----------
    centers : np.ndarray
        Array of cell center coordinates

    Returns
    -------
    np.ndarray
        Array of bounds with length len(centers) + 1
    """
    size = centers.size
    if size < 2:
        raise ValueError("lat/lon vector with size < 2!")

    # Compute bounds as midpoints between centers
    bounds = np.empty(len(centers) + 1)

    # Interior bounds: midpoints between adjacent centers
    bounds[1:-1] = (centers[:-1] + centers[1:]) / 2

    # First and last bounds: extrapolate using the spacing
    bounds[0] = centers[0] - (centers[1] - centers[0]) / 2
    bounds[-1] = centers[-1] + (centers[-1] - centers[-2]) / 2

    # Round to eliminate floating point cancellation errors
    # e.g., (-1.65 + 1.65)/2 produces 1.4e-14 instead of 0.0
    # 12 decimal places preserves sub-millimeter precision for geographic coords
    bounds = np.round(bounds, decimals=12)

    return bounds


class CellTreeIndex(xr.Index):
    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        fill_value: Any,
        X: str,
        Y: str,
        lon_spans_globe: bool,
        geographic: bool,
    ):
        self.X = X
        self.Y = Y
        self.geographic = geographic
        if lon_spans_globe:
            # We want to reflect the vertices across the anti-meridian, and then run the triangulation.
            # For simplicity, we just append two copies of the convex hull the longitudes modified differently.
            # This could be wasteful when re-triangulating for large grids but for now, this is easy and works.
            # If we don't do pad before triangulating, we run in to the issue where the right edge vertices
            # are not connected to the left edge vertices, and the padding doesn't affect the rendering.
            # An alternative approach would be to construct the CellTreeIndex here, then figure out the faces that intersect
            # the line at 180, -180; calculate the neighbours of those faces; extract those vertices and pad those.
            # However this does not work if the boundary faces without padding don't intersect those bounding longitudes
            # e.g. consider if vertices are between -178.4 and +178.4, how do we connect the boundary without the convex hull approach?
            boundary = pd.unique(triangular.convex_hull(vertices).ravel())
            nverts = vertices.shape[0]
            pos_verts = vertices[boundary, ...]
            neg_verts = pos_verts.copy()

            pos_verts[:, 0] += 360
            neg_verts[:, 0] -= 360

            vertices = np.concatenate([vertices, pos_verts, neg_verts], axis=0)
            with log_duration("re-triangulating"):
                faces = triangular.delaunay(vertices)
            # need to reindex the data to match the padding
            self.reindexer = np.concatenate([np.arange(nverts), boundary, boundary])

        else:
            self.reindexer = None

        with log_duration("Creating CellTree"):
            self.tree = CellTree2d(vertices, faces, fill_value=fill_value)

        if lon_spans_globe:
            with log_duration("Handling periodic boundaries"):
                # lets find the vertices closest to the -180 & 180 boundaries and cache them.
                # At indexing time, we'll return the indexes for vertices at the boundary
                # so we can fix the coordinate discontinuity later in `pipeline`
                idx, face_indices, _ = self.tree.intersect_edges(
                    np.array([[[180, -90], [180, 90]], [[-180, -90], [-180, 90]]])
                )
                (breakpt,) = np.nonzero(np.diff(idx))
                assert breakpt.size == 1
                breakpt = breakpt[0] + 1
                verts = faces[face_indices, ...]
                self.antimeridian_vertices = {
                    "pos": pd.unique(verts[:breakpt].ravel()),
                    "neg": pd.unique(verts[breakpt:].ravel()),
                }
        else:
            self.antimeridian_vertices = {"pos": np.array([]), "neg": np.array([])}

    @staticmethod
    def _search_coords(xy: np.ndarray, geographic: bool) -> np.ndarray:
        if not geographic:
            return xy
        lon, lat = np.deg2rad(xy[:, 0]), np.deg2rad(xy[:, 1])
        return np.column_stack(
            [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        )

    @cached_property
    def node_kdtree(self) -> KDTree:
        # Original nodes only: drop the padding added for global triangulations.
        n_nodes = (
            len(self.tree.vertices)
            if self.reindexer is None
            else int(self.reindexer.max()) + 1
        )
        return KDTree(self._search_coords(self.tree.vertices[:n_nodes], self.geographic))

    def locate(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Containing face and nearest node per point; -1 where no face contains it."""
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        face = np.full(x.shape, -1, dtype=np.int64)
        node = np.full(x.shape, -1, dtype=np.int64)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.any():
            if self.geographic:
                x = np.where(finite, normalize_longitude_deg(np.where(finite, x, 0.0)), x)
            points = np.column_stack([x[finite], y[finite]])
            with NUMBA_THREADING_LOCK:
                face[finite] = self.tree.locate_points(points)
        hit = face >= 0
        if hit.any():
            xy = np.column_stack([x[hit], y[hit]])
            _, node[hit] = self.node_kdtree.query(
                self._search_coords(xy, self.geographic)
            )
        return face, node

    def sel(self, labels, method=None, tolerance=None) -> IndexSelResult:
        xidxr = labels.get(self.X)
        yidxr = labels.get(self.Y)

        assert isinstance(xidxr, slice)
        assert isinstance(yidxr, slice)

        with NUMBA_THREADING_LOCK:
            _, face_indices = self.tree.locate_boxes(
                np.array([[xidxr.start, xidxr.stop, yidxr.start, yidxr.stop]])
            )
        face_indices = np.sort(pd.unique(face_indices))

        inverse, vertex_indices = pd.factorize(
            self.tree.faces[face_indices].ravel(), sort=True
        )
        inverse = inverse.reshape(face_indices.size, self.tree.faces.shape[-1])

        # Check if selected faces intersect the anti-meridian
        # Figure out which of the anti-meridian faces we've ended up selecting, and save those
        antimeridian_vertices = {}
        for key, anti_verts in self.antimeridian_vertices.items():
            present = np.intersect1d(vertex_indices, anti_verts, assume_unique=True)
            # indices are indexes in to `vertex_indices` i.e. the subset
            # note that vertex_indices are sorted
            antimeridian_vertices[key] = np.searchsorted(vertex_indices, present)

        # account for any padding needed for triangulations we are executing
        if self.reindexer is not None:
            vertex_indices = self.reindexer[vertex_indices]

        # Debugging plot to check indexing if needed
        # import matplotlib.pyplot as plt
        # from matplotlib.tri import Triangulation
        # tri = Triangulation(
        #     x=self.tree.vertices[vertex_indices, 0],
        #     y=self.tree.vertices[vertex_indices, 1],
        #     triangles=inverse,
        # )
        # plt.triplot(tri)
        # plt.plot(
        #     [xidxr.start, xidxr.stop, xidxr.stop, xidxr.start, xidxr.start],
        #     [yidxr.start, yidxr.start, yidxr.stop, yidxr.stop, yidxr.start],
        #     color='k',
        # )
        # plt.show()

        return IndexSelResult(
            dim_indexers={
                "ugrid": UgridIndexer(
                    vertices=vertex_indices,
                    connectivity=inverse,
                    antimeridian_vertices=antimeridian_vertices,
                    face_indices=face_indices,
                )
            }
        )


class PolarIndex(xr.Index):
    """Index for polar radar grids that converts geographic bboxes to azimuth/range slices."""

    def __init__(
        self,
        *,
        azimuth: np.ndarray,
        range_m: np.ndarray,
        center_lat: float,
        center_lon: float,
        Xdim: str,
        Ydim: str,
    ):
        self.azimuth = np.asarray(azimuth, dtype=np.float64)
        self.range_m = np.asarray(range_m, dtype=np.float64)
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.Xdim = Xdim
        self.Ydim = Ydim

        # Transformers for geographic ↔ azimuthal equidistant (meters from radar)
        aeqd_proj = f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +datum=WGS84"
        self._to_aeqd = pyproj.Transformer.from_crs(
            "EPSG:4326", aeqd_proj, always_xy=True
        )
        self._to_4326 = pyproj.Transformer.from_crs(
            aeqd_proj, "EPSG:4326", always_xy=True
        )

        az_diff = np.abs(np.diff(self.azimuth))
        az_diff[az_diff == 0] = np.inf
        self._dXmin = float(np.min(az_diff))

        rng_diff = np.abs(np.diff(self.range_m))
        rng_diff[rng_diff == 0] = np.inf
        self._dYmin = float(np.min(rng_diff))

    def get_min_spacing(self) -> tuple[float, float]:
        return self._dXmin, self._dYmin

    def sel(self, labels, method=None, tolerance=None) -> IndexSelResult:
        assert len(labels) == 1
        bbox = next(iter(labels.values()))
        assert isinstance(bbox, BBox)
        az_slices, rng_slice = self._bbox_to_polar_slices(bbox)
        return IndexSelResult({self.Xdim: az_slices, self.Ydim: rng_slice})

    def _bbox_to_polar_slices(self, bbox: BBox) -> tuple[list[slice], slice]:
        corners = [
            (bbox.south, bbox.west),
            (bbox.south, bbox.east),
            (bbox.north, bbox.west),
            (bbox.north, bbox.east),
        ]
        # Also compute distances to edge midpoints for accurate range bounds
        edge_midpoints = [
            (bbox.south, self.center_lon),
            (bbox.north, self.center_lon),
            (self.center_lat, bbox.west),
            (self.center_lat, bbox.east),
        ]

        all_dists = []
        all_bearings = []
        for lat, lon in corners:
            d, b = self._distance_and_bearing(lat, lon)
            all_dists.append(d)
            all_bearings.append(b)
        for lat, lon in edge_midpoints:
            d, _ = self._distance_and_bearing(lat, lon)
            all_dists.append(d)

        # Check if radar is inside the bbox
        radar_inside = (
            bbox.south <= self.center_lat <= bbox.north
            and bbox.west <= self.center_lon <= bbox.east
        )

        # Range: from 0 (if radar inside) or min distance to bbox
        if radar_inside:
            r_min = 0.0
        else:
            r_min = min(all_dists)
        r_max = max(all_dists)

        # Clamp to actual range values, ensure minimum 4 cells
        rng_start = max(0, int(np.searchsorted(self.range_m, r_min)) - 2)
        rng_stop = min(len(self.range_m), int(np.searchsorted(self.range_m, r_max)) + 2)
        if rng_stop - rng_start < 4:
            mid = (rng_start + rng_stop) // 2
            rng_start = max(0, mid - 2)
            rng_stop = min(len(self.range_m), mid + 2)
        rng_slice = slice(rng_start, rng_stop)

        # Azimuth: if radar inside bbox, need all azimuths
        if radar_inside:
            az_slices = [slice(0, len(self.azimuth))]
            return az_slices, rng_slice

        # Use only corner bearings for azimuth arc (edges can give
        # misleading cardinal bearings when radar is outside bbox)
        bearings = list(all_bearings)

        # Find the smallest angular arc that contains all bearings.
        # Sort bearings and find the largest gap — the arc is on the other side.
        sorted_b = np.sort(bearings)
        gaps = np.diff(sorted_b)
        gaps = np.append(gaps, 360.0 - sorted_b[-1] + sorted_b[0])
        largest_gap_idx = int(np.argmax(gaps))

        if largest_gap_idx == len(sorted_b) - 1:
            # Largest gap is between last and first bearing (common: no wrap)
            az_min = float(sorted_b[0])
            az_max = float(sorted_b[-1])
        else:
            # Largest gap is in the middle — the arc wraps around 0°
            az_min = float(sorted_b[largest_gap_idx + 1])
            az_max = float(sorted_b[largest_gap_idx]) + 360.0

        az_start = max(0, int(np.searchsorted(self.azimuth, az_min % 360)) - 2)
        az_stop = min(
            len(self.azimuth), int(np.searchsorted(self.azimuth, az_max % 360)) + 2
        )

        # Handle wrap around 0/360
        if az_max > 360.0:
            # Wraps: need two slices
            az_slices = [
                slice(az_start, len(self.azimuth)),
                slice(0, az_stop),
            ]
        else:
            az_slices = [slice(az_start, az_stop)]

        return az_slices, rng_slice

    def _distance_and_bearing(self, lat: float, lon: float) -> tuple[float, float]:
        """Compute distance (meters) and bearing (degrees) from radar to point."""
        x, y = self._to_aeqd.transform(lon, lat)
        distance = np.sqrt(x**2 + y**2)
        bearing = np.degrees(np.arctan2(x, y)) % 360
        return float(distance), float(bearing)

    @cached_property
    def _range_edges(self) -> np.ndarray:
        """Gate edges: midpoints, extended by half a gate at each end."""
        r = self.range_m
        if r.size == 1:
            return np.array([r[0] - 0.5, r[0] + 0.5])
        mid = 0.5 * (r[:-1] + r[1:])
        return np.concatenate(
            [[r[0] - 0.5 * (r[1] - r[0])], mid, [r[-1] + 0.5 * (r[-1] - r[-2])]]
        )

    @cached_property
    def _azimuth_lookup(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """(order, midpoint edges relative to the first sorted ray, origin, wrap edge).

        Bins are circular: the last cell wraps across 0 deg to the first ray.
        """
        order = np.argsort(self.azimuth)
        s = self.azimuth[order]
        rel = s - s[0]
        return order, 0.5 * (rel[:-1] + rel[1:]), float(s[0]), 0.5 * (rel[-1] + 360.0)

    def get_indexer(
        self, lon: np.ndarray, lat: np.ndarray
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Inverse of the flat-earth forward in ``aeqd_to_4326``; -1 on a miss."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        finite = np.isfinite(lon) & np.isfinite(lat)
        with np.errstate(invalid="ignore"):
            x = (
                normalize_longitude_deg(lon - self.center_lon)
                * 111320.0
                * np.cos(np.radians(self.center_lat))
            )
            y = (lat - self.center_lat) * 111320.0
            r = np.hypot(x, y)
            az = np.degrees(np.arctan2(x, y)) % 360.0

        edges = self._range_edges
        rng = np.searchsorted(edges, r, side="right") - 1
        rng_ok = finite & (r >= edges[0]) & (r < edges[-1])

        order, mids, origin, wrap_edge = self._azimuth_lookup
        u = (az - origin) % 360.0
        pos = np.where(u >= wrap_edge, 0, np.searchsorted(mids, u, side="right"))

        az_idx = np.where(rng_ok, order[pos], -1)
        rng_idx = np.where(rng_ok, rng, -1)
        return az_idx.astype(np.int64), rng_idx.astype(np.int64)

    def equals(self, other: xr.Index, **kwargs: Any) -> bool:
        if not isinstance(other, PolarIndex):
            return False
        return (
            np.allclose(self.azimuth, other.azimuth)
            and np.allclose(self.range_m, other.range_m)
            and self.center_lat == other.center_lat
            and self.center_lon == other.center_lon
        )


def _detect_tripolar_fold_row(X: np.ndarray, *, yaxis: int) -> int | None:
    """Detect tripolar grid fold row.

    Two patterns are handled, both signatures of the topmost row being a
    pole-collapsed seam:

    1. NEMO ORCA-style (e.g. ORCA12, eORCA12): the last row collapses to
       exactly two unique lon values 180° apart — the two bipolar poles
       (ORCA12: 73°E and -107°W). Antipodality is the definitional
       signature, so the check is unconditional.
    2. HYCOM-style: the last row is a flipped copy of the second-to-last
       — the fold seam itself.

    Must be called BEFORE ``unwrap`` is run on ``X``: the ORCA branch
    relies on the row having only its two raw pole lons (after
    ``unwrap_phase`` they fan into 2–3 continuous values), and the HYCOM
    flip-equality only holds pre-unwrap.
    """
    n_rows = X.shape[yaxis]
    if n_rows < 2:
        return None

    last_row = np.take(X, -1, axis=yaxis)
    finite = last_row[~np.isnan(last_row)] if last_row.dtype.kind == "f" else last_row
    # ORCA bipolar halo: 2 unique pole lons, antipodal (180° apart mod 360°).
    # Round to absorb float32 jitter (real eORCA12 has -107.000015 etc.).
    uniq = np.unique(np.round(finite, 1))
    if uniq.size == 2 and abs(((uniq[1] - uniq[0]) % 360.0) - 180.0) < 1.0:
        return n_rows - 1

    # HYCOM-style seam: last row equals flipped second-to-last.
    # 0.001 tolerance ≈ 1 km at the equator, comfortably above float32 noise.
    second_last_flipped = np.flip(np.take(X, -2, axis=yaxis))
    if np.allclose(last_row, second_last_flipped, atol=0.001, rtol=0):
        return n_rows - 1

    return None


class CurvilinearCellIndex(xr.Index):
    left_break: float
    right_break: float
    Xdim: str
    Ydim: str
    xaxis: int
    yaxis: int
    y_is_increasing: bool
    # Corner mesh (ny+1, nx+1): the only full-grid arrays kept on the index.
    corner_x: np.ndarray
    corner_y: np.ndarray
    # 1D per-cell-row lat bounds, used by `sel` to find the row band.
    row_y_min: np.ndarray
    row_y_max: np.ndarray
    _dXmin: float
    _dYmin: float
    tripolar_fold_row: int | None
    is_polar_cap: bool

    def __init__(
        self,
        *,
        X: xr.DataArray,
        Y: xr.DataArray,
        Xdim: str,
        Ydim: str,
        tripolar_fold_row: int | None = None,
        corner_x: np.ndarray | None = None,
        corner_y: np.ndarray | None = None,
        is_polar_cap: bool = False,
    ):
        if Y.nbytes > MAX_COORD_VAR_NBYTES or X.nbytes > MAX_COORD_VAR_NBYTES:
            raise ValueError(
                f"Coordinate variables {X.name!r} and {Y.name!r} are too big to load in to memory!"
            )
        self.Xdim, self.Ydim = Xdim, Ydim
        self.tripolar_fold_row = tripolar_fold_row

        # Cell centers are only needed to build the corner mesh; the index
        # does not keep them. Callers read centers from the dataset.
        xaxis = X.get_axis_num(Xdim)
        yaxis = Y.get_axis_num(Ydim)
        X, Y = X.data, Y.data

        # Polar-cap faces wind around the pole; `_convert_longitude_slice`'s
        # 1D-monotonic window-shift logic does not apply. Callers that know
        # the face geometry (e.g. `CubedSphere.from_dataset`) should pass
        # `is_polar_cap` explicitly.
        self.is_polar_cap = is_polar_cap

        # Corner mesh (ny+1, nx+1): the single source of truth for cell
        # geometry. Fall back to `infer_interval_breaks` on cell centers if
        # not provided. Per-cell overlap masks are derived on demand in
        # `sel` from diagonally opposite corners.
        if corner_x is not None and corner_y is not None:
            self.corner_x = np.asarray(corner_x)
            self.corner_y = np.asarray(corner_y)
        else:
            # reusing datashader's code ensure we are consistent throughout the pipeline.
            from datashader.resampling import infer_interval_breaks

            X_breaks = infer_interval_breaks(X, axis=xaxis)
            Y_breaks = infer_interval_breaks(Y, axis=yaxis)
            self.corner_x = infer_interval_breaks(X_breaks, axis=yaxis)
            self.corner_y = infer_interval_breaks(Y_breaks, axis=xaxis)

        self.xaxis, self.yaxis = xaxis, yaxis

        # Store coordinate bounds for longitude slice conversion.
        # For geographic CRS, X coordinates are already unwrapped by Curvilinear.from_dataset,
        # so left_break/right_break represent the continuous range (e.g., 74° to 434°).
        # _convert_longitude_slice uses these to map tile requests to grid indices.
        # Use first/last columns along x-axis for the breaks.
        first_col = np.take(self.corner_x, 0, axis=xaxis)
        last_col = np.take(self.corner_x, -1, axis=xaxis)
        # fixing discontuities when the tripolar fold row is included is extremely hard.
        # So we just skip it instead; these rows are either redundant or north of the 85°N cutoff for WebMercator
        # TODO: see how well this works for Polar Stereographic projections.
        if tripolar_fold_row is not None:
            first_col = first_col[:tripolar_fold_row]
            last_col = last_col[:tripolar_fold_row]
        self.left_break = float(numbagg.nanmin(first_col))
        self.right_break = float(numbagg.nanmax(last_col))

        # Determine if Y is increasing along the Y axis by checking the first
        # row. Don't use .all() because tripolar grids have dY=0 in the fold
        # region which would cause the swap to trigger incorrectly.
        row0 = np.take(self.corner_y, 0, axis=yaxis)
        row1 = np.take(self.corner_y, 1, axis=yaxis)
        self.y_is_increasing = (row0 < row1).all()

        # Minimum cell width/height approximated from adjacent corner diffs.
        # Exact for rectilinear cells; looser on rotated cells (cubed-sphere,
        # tripolar fold) — good enough for coarsening decisions.
        xlo, xhi = _adjacent_pair(self.corner_x, xaxis)
        ylo, yhi = _adjacent_pair(self.corner_y, yaxis)
        self._dXmin = _min_nonzero_diff(xhi, xlo)
        self._dYmin = _min_nonzero_diff(yhi, ylo)

        # 1D per-cell-row lat bounds, used by `.sel` to find the row band of a
        # query without touching the full 2D grid. A cell row spans two corner
        # rows, so combine adjacent corner-row reductions. This avoids holding
        # full-grid per-cell (min, max) arrays: on a 3298x4500 grid those cost
        # ~0.7 GB and are only ever read for a narrow row band.
        corner_row_min = self.corner_y.min(axis=xaxis)
        corner_row_max = self.corner_y.max(axis=xaxis)
        self.row_y_min = np.minimum(corner_row_min[:-1], corner_row_min[1:])
        self.row_y_max = np.maximum(corner_row_max[:-1], corner_row_max[1:])

    def get_min_spacing(self) -> tuple[float, float]:
        """Get minimum spacing in X and Y directions."""
        return self._dXmin, self._dYmin

    @cached_property
    def locate_arrays(self) -> tuple[np.ndarray, ...]:
        """``(corner_x, corner_y, cell_x_min, cell_x_max, cell_y_min, cell_y_max)`` as
        their own dtype in ``(y, x)`` order, without the tripolar fold rows; built on first ``locate``."""
        corners = (self.corner_x, self.corner_y)
        cells = (self.cell_x_min, self.cell_x_max, self.cell_y_min, self.cell_y_max)
        if self.yaxis == 1:
            corners = tuple(a.T for a in corners)
            cells = tuple(a.T for a in cells)
        if self.tripolar_fold_row is not None:
            corners = tuple(a[: self.tripolar_fold_row + 1] for a in corners)
            cells = tuple(a[: self.tripolar_fold_row] for a in cells)
        return tuple(np.ascontiguousarray(a) for a in (*corners, *cells))

    def sel(self, labels, method=None, tolerance=None) -> IndexSelResult:
        xaxis, yaxis = self.xaxis, self.yaxis
        # The corner mesh has one more row and column than the cell grid.
        Xlen = self.corner_x.shape[xaxis] - 1
        # For tripolar grids, exclude the fold row from consideration
        Ylen = self.tripolar_fold_row or self.corner_y.shape[yaxis] - 1

        assert len(labels) == 1
        bbox = next(iter(labels.values()))
        assert isinstance(bbox, BBox)

        # Find the row-bbox of matching lats via 1D per-row aggregates — a
        # ~Ylen-element scan rather than a (Ylen × Xlen) ``y_min <= N & y_max
        # >= S``. The 2D ``lat_mask`` below is built only over those narrow
        # rows. Tripolar fold rows are excluded by capping at Ylen.
        row_nonzero = np.flatnonzero(
            (self.row_y_min[:Ylen] <= bbox.north) & (self.row_y_max[:Ylen] >= bbox.south)
        )
        if row_nonzero.size == 0:
            # No rows overlap the query lat range; nothing to combine. The
            # polar-cap fallback below handles the cube-edge-seam case where
            # the intersection is empty but a union AABB is still desired.
            lat_row_start = lat_row_stop = 0
        else:
            lat_row_start = int(row_nonzero[0])
            lat_row_stop = int(row_nonzero[-1]) + 1
        lat_mask, x_min, x_max, seam_mask = self._lat_mask_for_rows(
            slice(lat_row_start, lat_row_stop), bbox=bbox
        )

        query = slice(bbox.west, bbox.east)
        if self.is_polar_cap:
            # Polar-cap faces wind around the pole; per-cell lon bounds can land on
            # either the [-180, 180] or the [0, 360] branch, so try both conventions
            # and union the matches. Non-polar-cap grids use the index's own range.
            #
            # TODO: A more principled polar-cap approach is to inverse-project the
            # query bbox into each face's local gnomonic (x, y). A cubed-sphere face
            # is rectilinear in its native coords, so selection becomes exact AABB
            # on a regular grid. We would instead introduce a new CubedSphereFace
            # GridSystem instead of piggybacking on Curvilinear.
            lon_slices = tuple(
                sl
                for lb, rb in ((-180.0, 180.0), (0.0, 360.0))
                for sl in _convert_longitude_slice(query, left_break=lb, right_break=rb)
            )
        else:
            lon_slices = _convert_longitude_slice(
                query, left_break=self.left_break, right_break=self.right_break
            )
        y_starts, y_stops, x_indexers = _bounds_from_combined(
            lat_mask=lat_mask,
            x_min=x_min,
            x_max=x_max,
            lon_slices=lon_slices,
            xaxis=xaxis,
            yaxis=yaxis,
            Ylen=lat_row_stop - lat_row_start,
            Xlen=Xlen,
            seam_mask=seam_mask if self.is_polar_cap else None,
        )
        if x_indexers:
            y_start = min(y_starts) + lat_row_start
            y_stop = max(y_stops) + lat_row_start
        else:
            y_start = y_stop = 0

        if self.is_polar_cap:
            if not x_indexers:
                # Disjoint lat & lon: bbox sits on a cube-edge seam where
                # per-cell bboxes abut the seam but don't span it. Fall back to
                # the union of any-lat-or-lon-matching cells over the full
                # arrays so we cover both candidate sets.
                # This is a rare case caught by property testing. There is a unit test now for
                # Tile(x=30948, y=0, z=16). Again a more principled solution would be to transform
                # to the face-local coordinate system
                full_lat_mask, full_x_min, full_x_max, full_seam_mask = (
                    self._lat_mask_for_rows(slice(0, Ylen), bbox=bbox)
                )
                y_starts, y_stops, x_indexers = _bounds_from_combined(
                    lat_mask=full_lat_mask,
                    x_min=full_x_min,
                    x_max=full_x_max,
                    lon_slices=lon_slices,
                    xaxis=xaxis,
                    yaxis=yaxis,
                    Ylen=Ylen,
                    Xlen=Xlen,
                    combine=np.logical_or,
                    seam_mask=full_seam_mask,
                )
                if x_indexers:
                    y_start = min(y_starts)
                    y_stop = max(y_stops)
                    x_indexers = [
                        slice(
                            min(s.start for s in x_indexers),
                            max(s.stop for s in x_indexers),
                        )
                    ]
                else:
                    x_indexers = [slice(0, 0)]
            else:
                # Polar-cap returns a single bbox regardless of how many lon
                # conventions/slices matched.
                x_indexers = [
                    slice(
                        min(s.start for s in x_indexers),
                        max(s.stop for s in x_indexers),
                    )
                ]
        elif not x_indexers:
            x_indexers = [slice(0, 0)]

        x_indexers = _prevent_slice_overlap(x_indexers)
        return IndexSelResult({self.Xdim: x_indexers, self.Ydim: slice(y_start, y_stop)})

    def _lat_mask_for_rows(
        self, y_slice: slice, *, bbox: BBox
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build per-cell bounds for the ``y_slice`` rows and the lat-overlap
        mask for ``bbox``. Returns ``(lat_mask, x_min, x_max, seam_mask)`` over
        those rows for downstream lon-mask combines.

        Per-cell bounds are derived here from the corner mesh, not cached on the
        index: a tile touches a narrow row band, so this is cheap, and it keeps
        the index footprint to the corner mesh alone.
        """
        xaxis, yaxis = self.xaxis, self.yaxis
        # ``y_slice`` addresses cell rows; the corner band needs one extra row.
        sl: list[slice] = [slice(None), slice(None)]
        sl[yaxis] = slice(y_slice.start, y_slice.stop + 1)
        idx = tuple(sl)
        y_min, y_max = _cell_min_max(self.corner_y[idx], xaxis=xaxis, yaxis=yaxis)
        x_min, x_max = _cell_min_max(self.corner_x[idx], xaxis=xaxis, yaxis=yaxis)
        lat_mask = y_min <= bbox.north
        lat_mask &= y_max >= bbox.south
        # Cells whose 4 corners straddle the 0/360 (or ±180) longitude seam have
        # a naive (min, max) AABB spanning the *complementary* arc, so the
        # standard interval-overlap test wrongly excludes them. Flag them so
        # polar-cap `.sel` can treat them as matching any longitude: they wind
        # around the pole and genuinely span a wide lon range, and the
        # over-selection is clipped to the canvas at render time. Non-polar-cap
        # grids have unwrapped, monotonic lons (see `Curvilinear.from_dataset`),
        # so the span never exceeds 180° and this mask is all-False there.
        seam_mask = (x_max - x_min) > 180.0
        return lat_mask, x_min, x_max, seam_mask

    def equals(self, other: xr.Index, **kwargs: Any) -> bool:
        if not isinstance(other, CurvilinearCellIndex):
            return False
        return (
            self.corner_x.shape == other.corner_x.shape
            and np.allclose(self.corner_x, other.corner_x, equal_nan=True)
            and np.allclose(self.corner_y, other.corner_y, equal_nan=True)
            and self.Xdim == other.Xdim
            and self.Ydim == other.Ydim
        )


class LongitudeCellIndex(xr.indexes.PandasIndex):
    _dXmin: float
    # PandasIndex.index is typed as pd.Index; keep a typed reference for .left/.right/.mid
    _interval_index: pd.IntervalIndex

    def __init__(self, interval_index: pd.IntervalIndex, dim: str):
        """
        Initialize LongitudeCellIndex with an IntervalIndex.

        Parameters
        ----------
        interval_index : pd.IntervalIndex
            The IntervalIndex representing cell bounds
        dim : str
            The dimension name
        """
        assert interval_index.closed == "left"
        super().__init__(interval_index, dim)
        self._interval_index = interval_index
        self._xrindex = xr.indexes.PandasIndex(interval_index, dim)
        self._is_global = self._determine_global_coverage()

        # Store the actual coordinate bounds (left_break, right_break)
        left_bounds = interval_index.left
        right_bounds = interval_index.right
        self.left_break = float(left_bounds[0])
        self.right_break = float(right_bounds[-1])

        # Calculate and store minimum cell width
        widths = right_bounds - left_bounds
        self._dXmin = float(np.min(widths)) if len(widths) > 0 else 0.0

    @property
    def cell_centers(self) -> pd.Index:
        """Get the cell centers."""
        return self._interval_index.mid

    @property
    def is_global(self) -> bool:
        """Check if this longitude index covers the full globe."""
        return self._is_global

    def get_min_spacing(self) -> float:
        """Get minimum cell width (right - left)."""
        return self._dXmin

    def _determine_global_coverage(self) -> bool:
        """
        Determine if the longitude coverage is global.

        Returns True if the longitude spans nearly 360 degrees, indicating
        global coverage.
        """
        left_bounds = self._interval_index.left
        right_bounds = self._interval_index.right

        # Get the full span from leftmost left bound to rightmost right bound
        min_lon = left_bounds.min()
        max_lon = right_bounds.max()
        lon_span = max_lon - min_lon

        # Consider global if span is at least 359 degrees (allowing small tolerance)
        return lon_span >= 359.0

    def get_indexer(self, x: np.ndarray) -> npt.NDArray[np.int64]:
        """Positions of the cells containing ``x``, wrapped into this index's period; -1 if none."""
        wrapped = normalize_longitude_deg(x, self.left_break)
        return self._interval_index.get_indexer(wrapped).astype(np.int64, copy=False)

    def sel(self, labels, method=None, tolerance=None) -> IndexSelResult:
        """
        Select values from the longitude index with coordinate system conversion.

        Handles selection for both -180→180 and 0→360 longitude coordinate systems.
        Automatically converts coordinates when needed to match the dataset's convention.

        Parameters
        ----------
        labels : scalar or array-like
            Labels to select (can be scalar, slice, or array-like)
        method : str, optional
            Selection method (e.g., 'nearest', 'ffill', 'bfill')
        tolerance : optional
            Tolerance for inexact matches

        Returns
        -------
        Selection result with potentially multiple indexers for boundary crossing
        """
        # Handle slice objects specially for longitude coordinate conversion
        _, value = next(iter(labels.items()))
        if not isinstance(value, slice):
            raise NotImplementedError

        all_indexers = _longitude_sel(
            self._xrindex,
            self.dim,
            value,
            size=len(self),
            left_break=self.left_break,
            right_break=self.right_break,
            cell_left=lambda i: self._interval_index[i].left,
            method=method,
            tolerance=tolerance,
        )
        return IndexSelResult({self.dim: all_indexers})

    def __len__(self) -> int:
        """Return the length of the longitude index."""
        return len(self.index)


def is_rotated_pole(crs: CRS) -> bool:
    return crs.to_cf().get("grid_mapping_name") == "rotated_latitude_longitude"


class _LongitudePeriod(NamedTuple):
    index: rasterix.RasterIndex
    # the last x column repeats the first
    drop_seam: bool


def _with_longitude_period(index: rasterix.RasterIndex) -> _LongitudePeriod:
    """Rebuild ``index`` with ``x_period=360`` and ``dx = 360 / ncells`` if its x axis is global.

    rasterix re-checks ``period_atol`` on every periodic ``isel``. Snapping once here lets
    later ``isel`` pass its default tolerance. A non-global ``index`` is returned unchanged.
    """
    unchanged = _LongitudePeriod(index, drop_seam=False)
    affine = index.transform()
    if affine.b != 0 or affine.d != 0:
        return unchanged
    nx, ny = index.xy_shape
    if affine.a == 0:
        return unchanged
    ncells_float = 360.0 / abs(affine.a)
    ncells = round(ncells_float)
    if ncells < 1 or nx not in (ncells, ncells + 1):
        return unchanged
    # GeoTransforms carry truncated or float32 dx; tolerance is the seam drift in cells
    if abs(ncells_float - ncells) > config.get("rasterix_period_atol"):
        return unchanged
    if affine.a < 0:
        # RasterAffine._x_sel passes ascending lon slices; decreasing periodic x is not planned
        raise NotImplementedError(
            "Global RasterAffine grids with decreasing longitude are not supported."
        )
    snapped = Affine(360.0 / ncells, 0.0, affine.c, 0.0, affine.e, affine.f)
    x_dim, y_dim = index.xy_dims
    periodic = rasterix.RasterIndex.from_transform(
        snapped,
        width=ncells,
        height=ny,
        x_dim=x_dim,
        y_dim=y_dim,
        crs=index.crs,
        x_period=360.0,
    )
    return _LongitudePeriod(periodic, drop_seam=nx == ncells + 1)


def _indexes_equal(a: xr.Index, b: xr.Index) -> bool:
    """Compare two xarray indexes for approximate equality.

    For PandasIndex with IntervalIndex, uses np.allclose for floating point comparison.
    For other index types, falls back to the index's equals() method.
    """
    if type(a) is not type(b):
        return False

    if isinstance(a, xr.indexes.PandasIndex) and isinstance(b, xr.indexes.PandasIndex):
        if a.dim != b.dim:
            return False
        if len(a.index) != len(b.index):
            return False
        if isinstance(a.index, pd.IntervalIndex) and isinstance(
            b.index, pd.IntervalIndex
        ):
            if a.index.closed != b.index.closed:
                return False
            return bool(
                np.allclose(a.index.left.values, b.index.left.values)  # ty: ignore[invalid-argument-type]
                and np.allclose(a.index.right.values, b.index.right.values)  # ty: ignore[invalid-argument-type]
            )

    return a.equals(b)


def _bboxes_close(a: BBox, b: BBox) -> bool:
    return bool(
        np.allclose(
            (a.west, a.south, a.east, a.north),
            (b.west, b.south, b.east, b.north),
        )
    )


@dataclass(eq=False)
class GridSystem(ABC):
    """
    Marker class for Grid Systems.

    Subclasses contain all information necessary to define the horizontal mesh,
    bounds, and reference frame for that specific grid system.
    """

    # Note: The following attributes are expected to be provided by subclasses
    # as dataclass fields or properties. They are typed here for type checking purposes.
    crs: CRS
    bbox: BBox
    X: str
    Y: str
    Xdim: str
    Ydim: str
    npoints_per_geometry: int
    # Set True only where ``locate`` is implemented and correct for this grid.
    supports_locate: ClassVar[bool] = False

    # FIXME: do we really need these Index objects on the class?
    #   - reconsider when we do curvilinear and triangular grids
    #   - The ugliness is that booth would have to set the right indexes on the dataset.
    #   - So this is do-able, but there's some strong coupling between the
    #     plugin and the "orchestrator"
    indexes: tuple[xr.Index, ...]
    Z: str | None = None
    alternates: tuple[GridMetadata, ...] = field(default_factory=tuple)

    dXmin: float = 0
    dYmin: float = 0

    _bbox_xform_cache: dict[str, tuple[float, float, float, float]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @classmethod
    @abstractmethod
    def from_dataset(cls, ds: xr.Dataset, crs: CRS, Xname: str, Yname: str) -> Self:
        pass

    def is_structural_variable(self, var: xr.DataArray) -> bool:
        """True for variables that are not renderable data layers: this grid's
        own coordinate variables (X/Y/Z), and UGRID structural variables — the
        mesh-topology dummy and connectivity arrays like ``nv``. These carry a
        spatial dim, so they'd otherwise be advertised as layers.
        """
        name = str(var.name)
        if name in {self.X, self.Y} or (self.Z is not None and name == self.Z):
            return True
        cf_role = var.attrs.get("cf_role", "")
        return cf_role == "mesh_topology" or cf_role.endswith("_connectivity")

    @property
    @abstractmethod
    def dims(self) -> set[str]:
        """Return the set of dimension names for this grid system."""
        pass

    def dims_for(self, var: xr.DataArray) -> set[str]:
        """Return the spatial dims that ``var`` carries on this grid.

        Default: intersect ``self.dims`` with the variable's dims. Grid systems
        that expose multiple alternative spatial dims (e.g. UGRID faces vs nodes)
        override this.
        """
        return self.dims & set(map(str, var.dims))

    def transform_bbox(self, target_crs: str) -> tuple[float, float, float, float]:
        """Return ``self.bbox`` transformed into ``target_crs``.

        Many variables share a grid, so the result is cached per ``target_crs``
        on the instance to collapse ``transform_bounds`` calls.
        """
        cached = self._bbox_xform_cache.get(target_crs)
        if cached is not None:
            return cached
        transformer = transformer_from_crs(crs_from=self.crs, crs_to=target_crs)
        bounds = transformer.transform_bounds(
            self.bbox.west, self.bbox.south, self.bbox.east, self.bbox.north
        )
        self._bbox_xform_cache[target_crs] = bounds
        return bounds

    def assign_index(self, da: xr.DataArray) -> xr.DataArray:
        return da

    def cell_corners(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        """Return a synthetic DataArray whose X/Y coords are the cell corner grid.

        For 2D grids, the corner grid has shape ``(ny_c+1, nx_c+1)``
        (after coarsening). ``transform_coordinates`` can operate on it directly.
        """
        raise NotImplementedError

    def corners_to_rings(
        self,
        corner_x: np.ndarray,
        corner_y: np.ndarray,
        *,
        ugrid_indexer: "UgridIndexer | None" = None,
    ) -> np.ndarray:
        """Assemble a ``(n_cells, 5, 2)`` ring buffer from a transformed corner grid.

        For 1D inputs, meshgrid is applied (assumes Y-first data layout).
        For 2D inputs, the caller must ensure the axis order matches
        ``da.values.ravel()``.  Triangular grids override this to use
        ``ugrid_indexer.connectivity`` for triangle assembly.
        """
        if corner_x.ndim == 1:
            corner_x, corner_y = np.meshgrid(corner_x, corner_y)
        n0, n1 = corner_x.shape[0] - 1, corner_x.shape[1] - 1
        rings = np.empty((n0, n1, 5, 2), dtype=np.float64)
        fill_rings_from_corners(rings, corner_x, corner_y)
        return rings.reshape(-1, 5, 2)

    def coarsen_indices(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return ``{dim: (starts, ends)}`` indices into the original edge arrays.

        ``starts[k]`` and ``ends[k]`` are the original-grid indices for the
        left/bottom and right/top edges of the k-th coarsened cell along ``dim``.
        When ``dim`` has factor 1 (or is absent from ``coarsen_factors``), this
        returns the identity mapping (same index used for both edges per cell).

        For global grids padded via wraparound, ``slicers[dim]`` can contain
        multiple slice objects; this method flattens them into a single logical
        range before applying the stride, so the edge count always matches the
        coarsened data's cell count.
        """
        # TODO: the implementation in `_coarsen_indices_impl` is grid-agnostic;
        # consider promoting it to a concrete method here so all grids share it.
        raise NotImplementedError

    def equals(self, other: object) -> bool:
        if not isinstance(other, GridSystem):
            return False
        if type(self) is not type(other):
            return False
        if len(self.indexes) != len(other.indexes):
            return False
        if self.Z != other.Z:
            return False
        if len(self.alternates) != len(other.alternates):
            return False
        if any(
            not _indexes_equal(a, b)
            for a, b in zip(self.indexes, other.indexes, strict=False)
        ):
            return False
        if any(a != b for a, b in zip(self.alternates, other.alternates, strict=False)):
            return False
        if not np.isclose(self.dXmin, other.dXmin):
            return False
        if not np.isclose(self.dYmin, other.dYmin):
            return False
        return True

    def __eq__(self, other) -> bool:
        """Override dataclass __eq__ to use our custom equals() method."""
        if not isinstance(other, GridSystem):
            return False
        return self.equals(other)

    @abstractmethod
    def sel(self, *, bbox: BBox) -> Slicers:
        """Select a subset of the data array using a bounding box."""
        raise NotImplementedError("Subclasses must implement sel method")

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        """Positions of the cells containing the points ``(x, y)``, in the grid CRS.

        Returns one integer array per horizontal grid dim (for a UGRID mesh, both the
        node and the face dim), aligned with ``x`` and ``y``, for pointwise ``isel``.
        Index a variable with the dims in ``dims_for(da)`` only. A point outside the
        grid, or a non-finite point, is ``-1`` along at least one of those dims.
        Some grids raise ``PointQueryNotSupportedError`` for points they cannot query
        (for example CubedSphere polar-cap faces).
        """
        raise PointQueryNotSupportedError(
            f"Point queries are not supported on {type(self).__name__} grids."
        )

    def pick_alternate_grid(self, crs: CRS, *, coarsen_factors) -> GridMetadata:
        """Pick an alternate grid system based on the target CRS.

        Parameters
        ----------
        crs : CRS
            Target CRS to match against alternates

        Returns
        -------
        GridMetadata
            Matching alternate grid metadata, or this grid's metadata if no suitable alternate found
        """
        # For large coarsening, it is just faster to
        # transform the coarsened native coordinates
        if crs == self.crs or not self.alternates:
            return self.to_metadata()

        logger = get_context_logger()
        if all(factor > 2 for factor in coarsen_factors.values()):
            logger.debug("large coarsening, skipping alternate coordinates")
            return self.to_metadata()

        # Check if any alternate grid has a matching CRS
        for alt in self.alternates:
            if alt.crs == crs:
                logger.debug(f"picking alternate grid system: {alt!r}")
                return alt

        # Check if any alternate grid is 4326-like
        for alt in self.alternates:
            if is_degree_geographic(alt.crs):
                logger.debug(f"picking alternate grid system: {alt!r}")
                return alt

        return self.to_metadata()

    def to_metadata(self) -> GridMetadata:
        """Convert this GridSystem to GridMetadata.

        Returns
        -------
        GridMetadata
            Metadata representation of this grid system
        """
        return GridMetadata(X=self.X, Y=self.Y, crs=self.crs, grid_cls=type(self))


class RectilinearMixin:
    """Mixin for rectilinear grid operations (.sel and .corners_to_rings)."""

    indexes: tuple[xr.Index, ...]
    X: str
    Y: str
    Xdim: str
    Ydim: str
    npoints_per_geometry: int = field(init=False, default=5)

    def coarsen_indices(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return _coarsen_indices_impl(slicers, [self.Xdim, self.Ydim], coarsen_factors)

    def _corners_from_edges(
        self,
        x_edges: np.ndarray,
        y_edges: np.ndarray,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        """Build a synthetic DataArray with 1D X/Y corner coords from full edge arrays."""
        cell_idx = self.coarsen_indices(slicers=slicers, coarsen_factors=coarsen_factors)
        x_starts, x_ends = cell_idx[self.Xdim]
        y_starts, y_ends = cell_idx[self.Ydim]

        xc = np.asarray(x_edges)[np.append(x_starts, x_ends[-1] + 1)]
        yc = np.asarray(y_edges)[np.append(y_starts, y_ends[-1] + 1)]

        return xr.DataArray(
            np.empty((len(yc), len(xc))),
            dims=(self.Ydim, self.Xdim),
            coords={self.X: (self.Xdim, xc), self.Y: (self.Ydim, yc)},
        )

    def _rectilinear_sel(
        self, *, bbox: BBox, y_is_increasing: bool, x_size: int, y_size: int
    ) -> Slicers:
        """
        This method handles coordinate selection for rectilinear grids, automatically
        converting between different longitude conventions (0→360 vs -180→180).

        Parameters
        ----------
        bbox : BBox
            Bounding box for selection
        y_is_increasing : bool
            Whether Y coordinates are increasing
        x_size : int
            Size of X dimension
        y_size : int
            Size of Y dimension
        x_handle_wraparound : bool
            Whether to handle wraparound for X dimension
        """
        assert len(self.indexes) >= 1
        yindex = self.indexes[-1]

        # Handle Y dimension selection
        if y_is_increasing:
            yslice = yindex.sel({self.Y: slice(bbox.south, bbox.north)}).dim_indexers[
                self.Y
            ]
        else:
            yslice = yindex.sel({self.Y: slice(bbox.north, bbox.south)}).dim_indexers[
                self.Y
            ]

        # Y dimension: always a single slice from PandasIndex
        slicers: Slicers = {self.X: [*self._x_sel(bbox)], self.Y: [yslice]}

        return slicers

    def _x_sel(self, bbox: BBox) -> list[slice]:
        xsel_result = self.indexes[0].sel({self.X: slice(bbox.west, bbox.east)})
        # X dimension: LongitudeCellIndex can return multiple slices for antimeridian crossing
        x_raw = xsel_result.dim_indexers[self.X]
        # Handle single slice from PandasIndex
        return x_raw if isinstance(x_raw, list) else [x_raw]


@dataclass(kw_only=True, eq=False)
class RasterAffine(RectilinearMixin, GridSystem):
    """2D horizontal grid defined by an affine transform."""

    crs: CRS
    bbox: BBox
    X: str
    Y: str
    Xdim: str = field(init=False)
    Ydim: str = field(init=False)
    indexes: tuple[rasterix.RasterIndex]
    Z: str | None = None
    drop_seam: bool = False
    supports_locate: ClassVar[bool] = True
    lon_spans_globe: bool = field(init=False)
    npoints_per_geometry: int = field(init=False, default=5)
    dXmin: float = field(init=False)
    dYmin: float = field(init=False)
    # non-periodic copy of the periodic index; _x_sel splits at the seam and sels on it
    _xrindex: rasterix.RasterIndex | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self.Xdim = self.X
        self.Ydim = self.Y
        (index,) = self.indexes
        # periodic iff rasterix has the period (set in from_dataset)
        self.lon_spans_globe = self.crs.is_geographic and index.x_period is not None
        # Calculate minimum grid spacing from affine transform
        affine = index.transform()
        if self.lon_spans_globe:
            nx, ny = index.xy_shape
            x_dim, y_dim = index.xy_dims
            self._xrindex = rasterix.RasterIndex.from_transform(
                affine, width=nx, height=ny, x_dim=x_dim, y_dim=y_dim, crs=index.crs
            )
        self.dXmin = abs(affine.a)  # X pixel size
        self.dYmin = abs(affine.e)  # Y pixel size

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
    ) -> "RasterAffine":
        """Create a RasterAffine grid from a dataset using rasterix.

        Uses rasterix auto-detection to create the affine transform from:
        - GeoZarr spatial:transform (requires zarr_conventions with spatial:)
        - CF/GDAL GeoTransform attribute
        - Explicit coordinate variables
        """
        ds = rasterix.assign_index(ds, x_dim=Xname, y_dim=Yname)
        raster_index = cast(rasterix.RasterIndex, ds.xindexes[Xname])
        drop_seam = False
        if crs.is_geographic:
            raster_index, drop_seam = _with_longitude_period(raster_index)

        return cls(
            crs=crs,
            X=Xname,
            Y=Yname,
            bbox=BBox(
                west=raster_index.bbox.left,
                east=raster_index.bbox.right,
                south=raster_index.bbox.bottom,
                north=raster_index.bbox.top,
            ),
            indexes=(raster_index,),
            drop_seam=drop_seam,
        )

    @property
    def dims(self) -> set[str]:
        """Return the set of dimension names for this grid system."""
        return {self.Xdim, self.Ydim}

    def drop_seam_column(self, da: xr.DataArray) -> xr.DataArray:
        """Lazily drop the last x column if it repeats the first (``drop_seam``)."""
        if self.drop_seam:
            da = da.isel({self.Xdim: slice(0, -1)})
        return da

    def assign_index(self, da: xr.DataArray) -> xr.DataArray:
        da = self.drop_seam_column(da)
        (index,) = self.indexes
        return da.assign_coords(xr.Coordinates.from_xindex(index))

    def _x_sel(self, bbox: BBox) -> list[slice]:
        if self._xrindex is None:
            return super()._x_sel(bbox)
        index = self._xrindex
        affine = index.transform()
        nx = index.xy_shape[0]
        return _longitude_sel(
            index,
            self.X,
            slice(bbox.west, bbox.east),
            size=nx,
            left_break=affine.c,
            right_break=affine.c + nx * affine.a,
            cell_left=lambda i: affine.c + i * affine.a,
        )

    def sel(self, *, bbox: BBox) -> Slicers:
        (index,) = self.indexes
        affine = index.transform()

        return self._rectilinear_sel(
            bbox=bbox,
            y_is_increasing=affine.e > 0,
            x_size=index.xy_shape[0],
            y_size=index.xy_shape[1],
        )

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        (index,) = self.indexes
        if self.crs.is_geographic:
            # same left break as _x_sel; regional grids have no x_period
            x = normalize_longitude_deg(x, index.transform().c)
        x_name, y_name = index.xy_coord_names
        return index.get_indexer({x_name: x, y_name: y})

    def _get_edge_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return full 1D edge arrays (x_edges size nx+1, y_edges size ny+1)."""
        (index,) = self.indexes
        affine = index.transform()
        nx, ny = index.xy_shape
        x_edges = affine.c + np.arange(nx + 1) * affine.a
        y_edges = affine.f + np.arange(ny + 1) * affine.e
        return x_edges, y_edges

    def cell_corners(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        x_edges, y_edges = self._get_edge_arrays()
        return self._corners_from_edges(
            x_edges, y_edges, slicers=slicers, coarsen_factors=coarsen_factors
        )

    def equals(self, other: object) -> bool:
        if not isinstance(other, RasterAffine):
            return False
        if (self.crs == other.crs and self.bbox == other.bbox) or (
            self.X == other.X and self.Y == other.Y
        ):
            return super().equals(other)
        else:
            return False


@dataclass(kw_only=True, eq=False)
class Rectilinear(RectilinearMixin, GridSystem):
    """
    2D horizontal grid defined by two explicit 1D basis vectors.
    Assumes coordinates are cell centers.
    """

    crs: CRS
    bbox: BBox
    X: str
    Y: str
    Xdim: str = field(init=False)
    Ydim: str = field(init=False)
    indexes: tuple[xr.indexes.PandasIndex | LongitudeCellIndex, xr.indexes.PandasIndex]
    Z: str | None = None
    supports_locate: ClassVar[bool] = True
    npoints_per_geometry: int = field(init=False, default=5)
    lon_spans_globe: bool = field(init=False)
    dXmin: float = field(init=False)
    dYmin: float = field(init=False)
    left_break: float = field(init=False)
    right_break: float = field(init=False)
    y_is_increasing: bool = field(init=False)

    def __post_init__(self) -> None:
        self.Xdim = self.X
        self.Ydim = self.Y
        # Determine if this grid spans the globe in longitude
        if (
            self.indexes
            and self.crs.is_geographic
            and isinstance(self.indexes[0], LongitudeCellIndex)
        ):
            self.lon_spans_globe = self.indexes[0].is_global
        else:
            self.lon_spans_globe = False

        # Calculate minimum grid spacing and coordinate bounds from indexes
        if self.indexes:
            x_index = self.indexes[0]
            if isinstance(x_index, LongitudeCellIndex):
                self.dXmin = x_index.get_min_spacing()
                self.left_break = x_index.left_break
                self.right_break = x_index.right_break
            else:
                assert isinstance(x_index, xr.indexes.PandasIndex)
                x_ii = cast(pd.IntervalIndex, x_index.index)
                left_bounds = x_ii.left
                right_bounds = x_ii.right
                widths = right_bounds - left_bounds
                self.dXmin = float(np.min(widths)) if len(widths) > 0 else 0.0
                self.left_break = float(left_bounds[0])
                self.right_break = float(right_bounds[-1])

        if len(self.indexes) > 1:
            y_index = self.indexes[1]
            assert isinstance(y_index, xr.indexes.PandasIndex)
            y_ii = cast(pd.IntervalIndex, y_index.index)
            y_right = y_ii.right
            y_left = y_ii.left
            widths = y_right - y_left
            self.dYmin = float(np.min(widths)) if len(widths) > 0 else 0.0
            self.y_is_increasing = bool(y_left.is_monotonic_increasing)

    @property
    def dims(self) -> set[str]:
        """Return the set of dimension names for this grid system."""
        return {self.Xdim, self.Ydim}

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
    ) -> "Rectilinear":
        """Create a Rectilinear grid from a dataset with cell-center adjusted bbox."""
        _sync_load_coords(ds, Xname, Yname)
        X = ds[Xname]
        Y = ds[Yname]

        x_data = X.data
        if crs.is_geographic and _has_longitude_seam(x_data, width=360):
            # Fix longitude discontinuities without centering
            # This ensures datasets with the meridian discontinuitiy in the "middle"
            # of the dataset maintain a continuous coordinate system
            x_data = unwrap(x_data, width=360, axis=-1)

        x_bounds = _compute_interval_bounds(x_data)
        x_intervals = pd.IntervalIndex.from_breaks(x_bounds, closed="left")
        if crs.is_geographic:
            x_index = LongitudeCellIndex(x_intervals, Xname)
        else:
            x_index = xr.indexes.PandasIndex(x_intervals, Xname)

        y_bounds = _compute_interval_bounds(Y.data)
        if Y.data[-1] > Y.data[0]:
            y_intervals = pd.IntervalIndex.from_breaks(y_bounds, closed="left")
        else:
            y_intervals = pd.IntervalIndex.from_breaks(y_bounds[::-1], closed="right")[
                ::-1
            ]
        y_index = xr.indexes.PandasIndex(y_intervals, Yname)

        west = np.round(float(x_bounds[0]), 3)
        east = np.round(float(x_bounds[-1]), 3)
        south = np.round(float(y_bounds[0]), 3)
        north = np.round(float(y_bounds[-1]), 3)
        south, north = min(south, north), max(south, north)

        if crs.is_geographic:
            # Handle global datasets - always normalize to -180, 180 for consistency
            x_span = east - west
            if x_span >= 359.0:  # Nearly global in longitude
                west, east = -180, 180
            south = max(-90, south)
            north = min(90, north)

        bbox = BBox(west=west, east=east, south=south, north=north)
        return cls(
            crs=crs,
            X=Xname,
            Y=Yname,
            bbox=bbox,
            indexes=(x_index, y_index),
        )

    def sel(self, *, bbox: BBox) -> Slicers:
        """
        Select a subset of the data array using a bounding box.
        """
        x_index, y_index = self.indexes[0], self.indexes[-1]

        # For Rectilinear grids, X index is always LongitudeCellIndex (geographic)
        # or PandasIndex (non-geographic)
        if self.crs.is_geographic:
            # Geographic CRS should always have LongitudeCellIndex
            assert isinstance(x_index, LongitudeCellIndex), (
                f"Expected LongitudeCellIndex for geographic CRS, got {type(x_index)}"
            )
        else:
            # Non-geographic CRS should have regular PandasIndex
            assert isinstance(x_index, xr.indexes.PandasIndex), (
                f"Expected PandasIndex for non-geographic CRS, got {type(x_index)}"
            )

        # Both index types have len() method
        x_size = len(x_index.index)
        y_size = len(y_index.index)

        return self._rectilinear_sel(
            bbox=bbox,
            y_is_increasing=self.y_is_increasing,
            x_size=x_size,
            y_size=y_size,
        )

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        x_index, y_index = self.indexes[0], self.indexes[-1]
        if isinstance(x_index, LongitudeCellIndex):
            xpos = x_index.get_indexer(x)
        else:
            xpos = x_index.index.get_indexer(x).astype(np.int64, copy=False)
        return {
            self.Xdim: xpos,
            self.Ydim: y_index.index.get_indexer(y).astype(np.int64, copy=False),
        }

    def _get_edge_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return full 1D edge arrays (x_edges size nx+1, y_edges size ny+1)."""
        x_index, y_index = self.indexes[0], self.indexes[-1]
        x_ii = cast(pd.IntervalIndex, x_index.index)
        y_ii = cast(pd.IntervalIndex, y_index.index)
        x_edges = _compute_interval_bounds(np.asarray(x_ii.mid))
        y_edges = _compute_interval_bounds(np.asarray(y_ii.mid))
        return x_edges, y_edges

    def cell_corners(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        x_edges, y_edges = self._get_edge_arrays()
        return self._corners_from_edges(
            x_edges, y_edges, slicers=slicers, coarsen_factors=coarsen_factors
        )

    def equals(self, other: object) -> bool:
        if not isinstance(other, Rectilinear):
            return False
        if (self.crs == other.crs and self.bbox == other.bbox) or (
            self.X == other.X and self.Y == other.Y
        ):
            return super().equals(other)
        else:
            return False


RADIAN_UNITS = {"rad", "radian", "radians"}


@dataclass(kw_only=True, eq=False)
class Geostationary(Rectilinear):
    """Geostationary fixed-grid; 1D X/Y are scan angles in radians or projection metres.

    The geostationary CRS works in metres; ``scale`` converts the stored coordinates.
    """

    scale: float
    height: float
    semi_major: float
    semi_minor: float
    lon0: float

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
    ) -> "Geostationary":
        # Grid-mapping attrs win; the CRS ("Satellite Height" in WKT) is the fallback.
        gm_attrs = crs.to_cf()
        for name in ds.cf.grid_mapping_names.get("geostationary", []):
            gm_attrs.update(ds[name].attrs)
        if "perspective_point_height" not in gm_attrs:
            raise UnsupportedGridError(
                "Geostationary grid mapping and CRS have no satellite height "
                "('perspective_point_height'); cannot find the visible disk."
            )
        h = float(gm_attrs["perspective_point_height"])
        lon0 = float(gm_attrs.get("longitude_of_projection_origin", 0.0))
        scale = h if ds[Xname].attrs.get("units") in RADIAN_UNITS else 1.0
        scaled = ds.assign_coords({Xname: ds[Xname] * scale, Yname: ds[Yname] * scale})
        base = Rectilinear.from_dataset(scaled, crs, Xname, Yname)
        ellipsoid = base.crs.ellipsoid
        if ellipsoid is None:
            raise UnsupportedGridError(
                "Geostationary CRS has no ellipsoid; cannot determine the visible-disk extent."
            )
        return cls(
            crs=base.crs,
            X=base.X,
            Y=base.Y,
            bbox=base.bbox,
            indexes=base.indexes,
            Z=base.Z,
            scale=scale,
            height=h,
            semi_major=float(ellipsoid.semi_major_metre),
            semi_minor=float(ellipsoid.semi_minor_metre),
            lon0=lon0,
        )

    def assign_index(self, da: xr.DataArray) -> xr.DataArray:
        return da.assign_coords(
            {self.X: da[self.X] * self.scale, self.Y: da[self.Y] * self.scale}
        )

    def transform_bbox(self, target_crs: str) -> tuple[float, float, float, float]:
        """Return the visible-disk bounds in ``target_crs``.

        The projection-plane bbox is a rectangle whose off-disk parts transform
        to ``inf``. Remember the disk is inscribed in a rectangle; the corners are off-disk.
        The cardinal points give the *exact* full-disk extremes.
        """
        cached = self._bbox_xform_cache.get(target_crs)
        if cached is not None:
            return cached
        w, e = self.bbox.west, self.bbox.east
        s, n = self.bbox.south, self.bbox.north

        # Analytic disk-limb cardinal points give the exact full-disk extremes.
        # projection coords are used only to keep the ones within the bbox.
        lons, lats, cpx, cpy = self._limb_cardinals()
        inside = (w <= cpx) & (cpx <= e) & (s <= cpy) & (cpy <= n)
        if not inside.any():
            # No limb in view — an on-disk subset whose corners transform cleanly.
            return super().transform_bbox(target_crs)

        # handle case with limbs where a transform would blow up
        geo = transformer_from_crs(crs_from="EPSG:4326", crs_to=target_crs)
        ctx, cty = geo.transform(lons[inside], lats[inside])
        cfin = np.isfinite(ctx) & np.isfinite(cty)
        cx = np.atleast_1d(ctx)[cfin]
        cy = np.atleast_1d(cty)[cfin]
        bounds = (float(cx.min()), float(cy.min()), float(cx.max()), float(cy.max()))
        self._bbox_xform_cache[target_crs] = bounds
        return bounds

    def _limb_cardinals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Geographic and projection coords of the visible disk's N/S/E/W limb.

        Returns ``(lons, lats, px, py)`` — the geographic extremes and their
        projection-plane coords. The geographic values are exact; the projection
        coords (used only to test whether a cardinal lies within the data
        rectangle) are the limb scan-angle radii ``h·arcsin(R_e/d)`` (E/W) and
        ``h·arctan(R_p/√(h(2R_e+h)))`` (N/S). We compute them directly rather
        than forward-transforming the geographic points, since those sit exactly
        on the limb where the geos forward transform returns ``inf``.
        """
        h = self.height
        re = self.semi_major
        rp = self.semi_minor
        d = re + h
        lon_off = np.degrees(np.arccos(re / d))
        x = re**2 / d
        z = rp * np.sqrt(1.0 - (re / d) ** 2)
        phi = np.degrees(np.arctan((re**2 / rp**2) * (z / x)))
        lons = np.array([self.lon0 + lon_off, self.lon0 - lon_off, self.lon0, self.lon0])
        lats = np.array([0.0, 0.0, phi, -phi])
        rx = h * np.arcsin(re / d)
        ry = h * np.arctan(rp / np.sqrt(h * (2 * re + h)))
        px = np.array([rx, -rx, 0.0, 0.0])
        py = np.array([0.0, 0.0, ry, -ry])
        return lons, lats, px, py

    def equals(self, other: object) -> bool:
        if not isinstance(other, Geostationary):
            return False
        return super().equals(other)


_CURVILINEAR_BBOX_SENTINEL = BBox(west=0, east=0, south=0, north=0)


@dataclass(kw_only=True, eq=False)
class Curvilinear(GridSystem):
    """2D horizontal grid defined by two 2D arrays."""

    crs: CRS
    # This sentinel is purely so that I don't use BBox | None on the type
    # and so we can provide "expected" values in tests
    bbox: BBox = field(default_factory=lambda: _CURVILINEAR_BBOX_SENTINEL)
    X: str
    Y: str
    Xdim: str
    Ydim: str
    indexes: tuple[xr.Index, ...]
    Z: str | None = None
    supports_locate: ClassVar[bool] = True
    lon_spans_globe: bool = field(init=False)
    dXmin: float = field(init=False)
    dYmin: float = field(init=False)
    npoints_per_geometry: int = field(init=False, default=5)

    def __post_init__(self) -> None:
        index = next(iter(self.indexes))
        assert isinstance(index, CurvilinearCellIndex)

        # Compute bbox from index if not provided (sentinel)
        if self.bbox is _CURVILINEAR_BBOX_SENTINEL:
            cx, cy = index.corner_x, index.corner_y
            west = numbagg.nanmin(cx)
            east = numbagg.nanmax(cx)
            south = numbagg.nanmin(cy)
            north = numbagg.nanmax(cy)

            if self.crs.is_geographic:
                # Detect whether any cell-row spans the globe (≥350°). Reduce
                # cx along xaxis first for per corner-row min/max, then combine
                # adjacent corner rows — each cell spans 2 corner rows. Catches
                # anti-meridian discontinuities that only appear in some
                # cell-rows (tripolar subsets).
                row_max = cx.max(axis=index.xaxis)
                row_min = cx.min(axis=index.xaxis)
                cell_span = np.maximum(row_max[:-1], row_max[1:]) - np.minimum(
                    row_min[:-1], row_min[1:]
                )
                self.lon_spans_globe = bool((cell_span >= 350).any())
                # Normalize bbox to -180->180 for global grids
                if self.lon_spans_globe:
                    west, east = -180, 180
            else:
                self.lon_spans_globe = False

            self.bbox = BBox(west=west, east=east, south=south, north=north)
        else:
            self.lon_spans_globe = (
                self.crs.is_geographic and (self.bbox.west - self.bbox.east) >= 350
            )

        # Calculate minimum grid spacing using index method
        self.dXmin, self.dYmin = index.get_min_spacing()

    @property
    def is_tripolar(self) -> bool:
        index = next(iter(self.indexes))
        return getattr(index, "tripolar_fold_row", None) is not None

    @property
    def is_polar_cap(self) -> bool:
        index = next(iter(self.indexes))
        return bool(getattr(index, "is_polar_cap", False))

    def _guess_dims(
        ds: xr.Dataset, *, X: xr.DataArray, Y: xr.DataArray
    ) -> tuple[str, str]:
        # Get the dimension names using cf.axes
        # For curvilinear grids, we need to find the dimensions that map to X and Y axes
        axes = ds.cf.axes

        # Find X and Y dimensions - these are the dimensions of the 2D coordinate arrays
        # that correspond to the logical X and Y axes
        Xdim_candidates = axes.get("X", [])
        Ydim_candidates = axes.get("Y", [])

        # Filter to only dimensions that are in the 2D coordinate arrays
        valid_dims = set(X.dims)
        Xdim = next((str(d) for d in Xdim_candidates if d in valid_dims), None)
        Ydim = next((str(d) for d in Ydim_candidates if d in valid_dims), None)

        # If we couldn't identify from cf.axes, try guess_coord_axis
        if not Xdim or not Ydim:
            # Try to guess coordinate axes
            ds = ds.cf.guess_coord_axis()
            axes = ds.cf.axes
            Xdim_candidates = axes.get("X", [])
            Ydim_candidates = axes.get("Y", [])

            # Filter to only dimensions that are in X.dims
            Xdim = next((str(d) for d in Xdim_candidates if d in valid_dims), None)
            Ydim = next((str(d) for d in Ydim_candidates if d in valid_dims), None)

            # Final fallback: try pattern matching on dimension names
            if not Xdim or not Ydim:
                Xdim = Xdim or match_coord_dim(X_COORD_PATTERN, X.dims)
                Ydim = Ydim or match_coord_dim(
                    Y_COORD_PATTERN, [d for d in X.dims if str(d) != Xdim]
                )

            # If we still can't identify, raise an error
            if not Xdim or not Ydim:
                raise UnsupportedGridError(
                    f"Could not identify X and Y dimensions for curvilinear grid. "
                    f"Coordinate dimensions are {list(X.dims)}, but could not determine "
                    f"which corresponds to X and which to Y axes. "
                    f"Please ensure your dataset has proper CF axis attributes or add SGRID metadata."
                )
        return Xdim, Ydim

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
        *,
        is_polar_cap: bool = False,
    ) -> Self:
        # Cast coordinates to float64 to avoid repeated conversions during transforms
        # Note that pyproj requires float64 C-contiguous arrays for in-place transforms.
        # Since Curvilinear grid transforms are quite expensive; we trade the memory cost
        # here to avoid repeated allocations when transforming.
        # Materialize X and Y concurrently.
        # Write the float64 cast back so subsequent lookups skip the conversion.
        _sync_load_coords(ds, Xname, Yname)
        ds[Xname] = ds[Xname].astype(np.float64, copy=False)
        ds[Yname] = ds[Yname].astype(np.float64, copy=False)
        X = ds[Xname]
        Y = ds[Yname]
        Xdim, Ydim = Curvilinear._guess_dims(ds, X=X, Y=Y)
        # Normalize Y (and corner-Y) to X's dim order so a single (xaxis, yaxis)
        # pair is valid for both.
        if Y.dims != X.dims:
            Y = Y.transpose(*X.dims)
        yaxis = X.get_axis_num(Ydim)

        # Detect tripolar grid BEFORE unwrapping (the fold row detection relies on
        # the last row being a flipped version of the second-to-last, which only
        # holds true before unwrap modifies the coordinates)
        tripolar_fold_row = _detect_tripolar_fold_row(X.data, yaxis=yaxis)

        # Vertex-mesh corners (GMAO `corner_{name}` convention), if provided —
        # true vertex coordinates that share exact values across adjacent
        # faces in faceted grids.
        corner_x = _corner_mesh(ds, Xname)
        corner_y = _corner_mesh(ds, Yname)

        if (
            crs.is_geographic
            and not is_polar_cap
            and _has_longitude_seam(X.data, width=360)
        ):
            # Fix longitude discontinuities without centering. Ensures datasets
            # with the meridian discontinuity in the "middle" of the dataset
            # maintain a continuous coordinate system. Skip for polar-cap faces:
            # lon is not monotonic along either axis near the pole, so unwrap
            # can stretch values into spurious ranges. The polar-cap path in
            # `CurvilinearCellIndex.sel` handles wrap with a 2-convention test.
            # Also skipped for regional grids with no seam — see
            # `_has_longitude_seam`.
            if anynotfinite(X.data):
                # The 2D `unwrap_phase` path never terminates on NaN or inf: they
                # poison its per-pixel reliability ordering. Masking does not help.
                raise InvalidCoordinateValues(
                    "Cannot unwrap longitudes for a curvilinear grid that crosses "
                    "the ±180°/360° seam and contains NaN/inf (e.g. a masked grid)."
                )
            X = X.copy(data=unwrap(X.data, width=360))
            if corner_x is not None:
                corner_x = unwrap(corner_x, width=360)

        index = CurvilinearCellIndex(
            X=X,
            Y=Y,
            Xdim=Xdim,
            Ydim=Ydim,
            tripolar_fold_row=tripolar_fold_row,
            corner_x=corner_x,
            corner_y=corner_y,
            is_polar_cap=is_polar_cap,
        )
        return cls(
            crs=crs,
            X=Xname,
            Y=Yname,
            Xdim=Xdim,
            Ydim=Ydim,
            indexes=(index,),
        )

    @property
    def dims(self) -> set[str]:
        """Return the set of dimension names for this grid system."""
        return {self.Xdim, self.Ydim}

    def equals(self, other: object) -> bool:
        if not isinstance(other, Curvilinear):
            return False
        if (
            (self.crs == other.crs and _bboxes_close(self.bbox, other.bbox))
            and (self.X == other.X and self.Y == other.Y)
            and self.indexes[0].equals(other.indexes[0])
        ):
            return super().equals(other)
        else:
            return False

    def sel(self, *, bbox: BBox) -> Slicers:
        """
        Select a subset of the data array using a bounding box.
        """
        # Uses masking to select out the bbox, following the discussion in
        # https://github.com/pydata/xarray/issues/10572
        index = next(iter(self.indexes))
        assert isinstance(index, CurvilinearCellIndex), (
            f"Expected CurvilinearCellIndex, got {type(index)}"
        )

        sel_result = index.sel({self.Xdim: bbox})

        # Get slicers for both dimensions (ensure they are lists of slices)
        # X dimension: CurvilinearCellIndex returns list[slice] for antimeridian crossing
        x_raw = sel_result.dim_indexers[self.Xdim]
        xslicers = x_raw if isinstance(x_raw, list) else list(x_raw)

        # Y dimension: CurvilinearCellIndex always returns a single slice
        y_raw = sel_result.dim_indexers[self.Ydim]
        yslicers = [y_raw]  # Always a single slice

        return {self.Xdim: xslicers, self.Ydim: yslicers}

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        index = next(iter(self.indexes))
        assert isinstance(index, CurvilinearCellIndex)
        if index.is_polar_cap:
            # TODO: test cap cells in the face's gnomonic tangent plane
            raise PointQueryNotSupportedError(
                "Point queries on polar-cap faces are not supported yet."
            )
        x = np.asarray(x, dtype=np.float64)
        geographic = self.crs.is_geographic
        if geographic:
            x = normalize_longitude_deg(x, index.left_break)
        corner_x, corner_y, cell_x_min, cell_x_max, cell_y_min, cell_y_max = (
            index.locate_arrays
        )
        flat = locate_in_quads(
            x,
            y,
            corner_x,
            corner_y,
            cell_x_min,
            cell_x_max,
            cell_y_min,
            cell_y_max,
            360.0 if geographic else 0.0,
        )
        hit = flat >= 0
        j = np.full(flat.shape, -1, dtype=np.int64)
        i = np.full(flat.shape, -1, dtype=np.int64)
        j[hit], i[hit] = np.unravel_index(flat[hit], cell_x_min.shape)
        return {self.Xdim: i, self.Ydim: j}

    def coarsen_indices(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return _coarsen_indices_impl(slicers, [self.Xdim, self.Ydim], coarsen_factors)

    def cell_corners(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        """Return a synthetic DataArray with 2D X/Y corner coords."""
        index = next(iter(self.indexes))
        assert isinstance(index, CurvilinearCellIndex)
        xaxis, yaxis = index.xaxis, index.yaxis

        cell_idx = self.coarsen_indices(slicers=slicers, coarsen_factors=coarsen_factors)
        x_starts, x_ends = cell_idx[self.Xdim]
        y_starts, y_ends = cell_idx[self.Ydim]

        # Corner indices: starts plus the final end+1
        x_ci = np.append(x_starts, x_ends[-1] + 1)
        y_ci = np.append(y_starts, y_ends[-1] + 1)

        # np.take preserves the original axis order, so if xaxis=0 the result
        # is (nx_c+1, ny_c+1). Use the data's dim names so
        # xr.transpose(*data.dims) aligns them in the caller.
        corner_x = np.take(np.take(index.corner_x, y_ci, axis=yaxis), x_ci, axis=xaxis)
        corner_y = np.take(np.take(index.corner_y, y_ci, axis=yaxis), x_ci, axis=xaxis)

        dim0 = self.Xdim if xaxis == 0 else self.Ydim
        dim1 = self.Ydim if xaxis == 0 else self.Xdim
        return xr.DataArray(
            np.empty(corner_x.shape),
            dims=(dim0, dim1),
            coords={self.X: ((dim0, dim1), corner_x), self.Y: ((dim0, dim1), corner_y)},
        )


@dataclass(kw_only=True, eq=False)
class Polar(GridSystem):
    """Grid system for polar radar data (azimuth × range).

    CRS is set to EPSG:4326 because assign_index() computes lon/lat directly
    from azimuth/range using a flat-earth approximation, bypassing the need for
    an aeqd projection definition on the dataset. This avoids pyproj coordinate
    transform overhead in the rendering hot path (~200x faster than pyproj for
    large arrays). The pipeline's transform_coordinates() then handles
    4326 → output CRS as usual.
    """

    crs: CRS
    bbox: BBox
    X: str  # "lon" — computed coordinate name for rendering
    Y: str  # "lat" — computed coordinate name for rendering
    Xdim: str  # "azimuth"
    Ydim: str  # "range"
    indexes: tuple[PolarIndex, ...]
    center_lat: float
    center_lon: float
    lon_spans_globe: bool = False
    supports_locate: ClassVar[bool] = True
    npoints_per_geometry: int = field(init=False, default=5)
    dXmin: float = field(init=False)
    dYmin: float = field(init=False)

    def __post_init__(self):
        index = self.indexes[0]
        self.dXmin, self.dYmin = index.get_min_spacing()

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        az, rng = self.indexes[0].get_indexer(x, y)
        return {self.Xdim: az, self.Ydim: rng}

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, crs: CRS, Xname: str, Yname: str) -> Self:
        # Determine which is azimuth and which is range by standard_name
        x_sn = ds[Xname].attrs.get("standard_name", "")
        if x_sn == "ray_azimuth_angle":
            az_name, rng_name = Xname, Yname
        else:
            az_name, rng_name = Yname, Xname

        azimuth = np.asarray(ds[az_name].values, dtype=np.float64)
        range_m = np.asarray(ds[rng_name].values, dtype=np.float64)

        # Get center location (radar site). Per WMO FM-301, radar datasets
        # have scalar latitude/longitude coordinates for the site location.
        # See https://github.com/openradar/xradar/issues/340
        center_lat = _find_scalar_coord(ds, "latitude")
        center_lon = _find_scalar_coord(ds, "longitude")
        if center_lat is None or center_lon is None:
            raise UnsupportedGridError(
                "Center location not found. Expected scalar 'latitude'/'longitude' "
                "coordinates (WMO FM-301) or dataset attributes."
            )

        index = PolarIndex(
            azimuth=azimuth,
            range_m=range_m,
            center_lat=center_lat,
            center_lon=center_lon,
            Xdim=az_name,
            Ydim=rng_name,
        )

        # Compute bbox using pyproj: transform max range at cardinal directions
        max_range_m = float(range_m.max())
        cardinal_x = [0, max_range_m, 0, -max_range_m]
        cardinal_y = [max_range_m, 0, -max_range_m, 0]
        lons, lats = index._to_4326.transform(cardinal_x, cardinal_y)
        bbox = BBox(west=min(lons), south=min(lats), east=max(lons), north=max(lats))

        return cls(
            crs=CRS.from_epsg(4326),
            bbox=bbox,
            X="lon",
            Y="lat",
            Xdim=az_name,
            Ydim=rng_name,
            indexes=(index,),
            center_lat=center_lat,
            center_lon=center_lon,
        )

    @property
    def dims(self) -> set[str]:
        return {self.Xdim, self.Ydim}

    def sel(self, *, bbox: BBox) -> Slicers:
        index = self.indexes[0]
        sel_result = index.sel({self.Xdim: bbox})
        az_slices = sel_result.dim_indexers[self.Xdim]
        rng_slice = sel_result.dim_indexers[self.Ydim]
        if not isinstance(az_slices, list):
            az_slices = [az_slices]
        return {self.Xdim: az_slices, self.Ydim: [rng_slice]}

    def assign_index(self, da: xr.DataArray) -> xr.DataArray:
        """Compute 2D lon/lat from azimuth/range on the subset.

        Called after apply_slicers() — data is already loaded in memory.
        Appends a wrap-around row so datashader's quadmesh closes the
        gap between the last and first azimuth.
        """
        # Spatial dims trail so an RGB band dim (if any) rides along untouched.
        da = da.transpose(..., self.Xdim, self.Ydim)
        az_vals = da[self.Xdim].values
        rng_vals = da[self.Ydim].values
        data = da.values

        # Check if azimuth covers the full 360° sweep.
        # This includes both the full array case AND the wrapped case
        # where sel() returned two slices concatenated (e.g., [340..359, 0..90]).
        total_az = len(self.indexes[0].azimuth)
        covers_full_sweep = len(az_vals) >= total_az

        if covers_full_sweep:
            # Append wrap-around: first azimuth + 360° and first data row
            az_extended = np.append(az_vals, az_vals[0] + 360.0)
            # TODO: This hasn't been validated. The slicers were edited for RGBData.
            data_extended = np.concatenate([data, data[..., 0:1, :]], axis=-2)
        else:
            az_extended = az_vals
            data_extended = data

        # Convert azimuth/range to x/y in aeqd meters, then to lon/lat.
        # Arrays are post-subsetting/coarsening. Range is subsetted per tile;
        # azimuth is often the full sweep for tiles containing the radar.
        az_rad = np.radians(az_extended)
        az_2d, rng_2d = np.meshgrid(az_rad, rng_vals, indexing="ij")
        x_m = rng_2d * np.sin(az_2d)
        y_m = rng_2d * np.cos(az_2d)
        lon_2d, lat_2d = aeqd_to_4326(x_m, y_m, self.center_lat, self.center_lon)

        # Build coords dict, preserving scalar coords from original DataArray
        coords = {
            self.Xdim: az_extended,
            self.Ydim: rng_vals,
            "lon": ((self.Xdim, self.Ydim), lon_2d),
            "lat": ((self.Xdim, self.Ydim), lat_2d),
        }
        for name, coord in da.coords.items():
            if name not in coords and coord.ndim == 0:
                coords[str(name)] = coord

        return xr.DataArray(
            data_extended,
            dims=da.dims,
            coords=coords,
            name=da.name,
            attrs=da.attrs,
        )

    def equals(self, other: object) -> bool:
        if not isinstance(other, Polar):
            return False
        return (
            self.crs == other.crs
            and self.center_lat == other.center_lat
            and self.center_lon == other.center_lon
            and self.indexes[0].equals(other.indexes[0])
        )


class GridSystem1D(GridSystem, ABC):
    """A grid whose horizontal cells lie along one dimension."""

    dim: str

    @property
    def Xdim(self) -> str:
        return self.dim

    @property
    def Ydim(self) -> str:
        return self.dim

    @property
    def dims(self) -> set[str]:
        return {self.dim}


@dataclass(init=False, kw_only=True, eq=False)
class Triangular(GridSystem1D):
    crs: CRS
    bbox: BBox

    X: str
    Y: str
    Z: str | None = None
    dim: str
    mesh: MeshTopology | None
    lon_spans_globe: bool
    supports_locate: ClassVar[bool] = True
    indexes: tuple[xr.Index]
    npoints_per_geometry: int = field(init=False, default=4)

    # these make no sense
    dXmin: float = 0
    dYmin: float = 0

    def __init__(
        self,
        *,
        vertices: np.ndarray,
        faces: np.ndarray,
        crs: CRS,
        dim: str,
        Xname: str,
        Yname: str,
        fill_value: Any,
        mesh: MeshTopology | None = None,
    ):
        self.crs = crs
        self.X, self.Y = Xname, Yname
        self.dim = dim
        self.mesh = mesh
        xmin, xmax = vertices[:, 0].min(), vertices[:, 0].max()
        ymin, ymax = vertices[:, 1].min(), vertices[:, 1].max()
        # This "350" business is nonsense; we need a way to figure out if a grid has global coverage
        # but that's basically impossible if all you have are vertices.
        self.lon_spans_globe = crs.is_geographic and ((xmax - xmin) > 350)
        if self.lon_spans_globe and mesh is not None:
            raise UnsupportedGridError(
                "Global UGRID meshes with explicit connectivity are not yet "
                "supported (would discard provided face_node_connectivity)."
            )
        if self.lon_spans_globe:
            self.bbox = BBox(west=-180, east=180, south=ymin, north=ymax)
        else:
            self.bbox = BBox(west=xmin, east=xmax, south=ymin, north=ymax)
        self.indexes = (
            CellTreeIndex(
                vertices,
                faces,
                fill_value=fill_value,
                X=Xname,
                Y=Yname,
                lon_spans_globe=self.lon_spans_globe,
                geographic=crs.is_geographic,
            ),
        )
        self.alternates = ()
        self.Z = None
        self._bbox_xform_cache = {}

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        (index,) = self.indexes
        face, node = cast(CellTreeIndex, index).locate(x, y)
        if self.mesh is None:
            return {self.dim: node}
        return {self.mesh.node_dim: node, self.mesh.face_dim: face}

    @property
    def face_dim(self) -> str | None:
        return self.mesh.face_dim if self.mesh is not None else None

    def dims_for(self, var: xr.DataArray) -> set[str]:
        """For UGRID, dispatch on ``var.attrs['location']`` if present,
        otherwise fall back to which mesh dim the variable carries.
        Non-mesh (Delaunay) Triangulars only ever live on ``self.dim``.
        """
        if self.mesh is None:
            return super().dims_for(var)
        location = var.attrs.get("location")
        if location == "node":
            return {self.mesh.node_dim}
        if location == "face":
            return {self.mesh.face_dim}
        var_dims = set(map(str, var.dims))
        return {self.mesh.node_dim, self.mesh.face_dim} & var_dims

    def build_subset_dataset(self, da: xr.DataArray) -> xr.Dataset:
        """Build a Dataset carrying ``da`` plus node-located X/Y coordinates.

        For face-located variables the DataArray lacks node X/Y coords (they
        are on a different dim). Synthesize them from the stored CellTreeIndex
        so downstream coord-transform and rendering steps have lon/lat per node.
        """
        if self.mesh is not None and self.X not in da.coords:
            index = self.indexes[0]
            assert isinstance(index, CellTreeIndex)
            verts = index.tree.vertices
            return xr.Dataset(
                {
                    da.name: da,
                    self.X: ((self.dim,), verts[:, 0]),
                    self.Y: ((self.dim,), verts[:, 1]),
                }
            )
        return cast(xr.Dataset, da.to_dataset().reset_coords()[[da.name, self.X, self.Y]])

    def cell_corners(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        """Triangle corners are the mesh nodes; ``corners_to_rings`` groups them by connectivity."""
        indexer = slicers[self.dim][0]
        assert isinstance(indexer, UgridIndexer)
        return self.node_coords(indexer, self.X, self.Y)

    def node_coords(
        self, indexer: "UgridIndexer", Xname: str, Yname: str
    ) -> xr.DataArray:
        """Source-CRS X/Y of the selected nodes, read from the CellTree vertices.

        Face-located variables carry no node coords, so ``subset[X]`` is unavailable.
        """
        cell_index = self.indexes[0]
        assert isinstance(cell_index, CellTreeIndex)
        verts = cell_index.tree.vertices[indexer.vertices]
        return xr.DataArray(
            np.empty(verts.shape[0]),
            dims=(self.dim,),
            coords={
                Xname: ((self.dim,), verts[:, 0]),
                Yname: ((self.dim,), verts[:, 1]),
            },
        )

    def average_faces_to_nodes(
        self,
        subset: xr.DataArray,
        indexer: "UgridIndexer",
        Xname: str,
        Yname: str,
    ) -> xr.DataArray:
        """Convert a face-located DataArray to node-located by averaging adjacent faces.

        Returns a node DataArray with source-CRS X/Y coords taken from the
        stored CellTreeIndex vertices, ready for coordinate transformation.
        """
        coords = self.node_coords(indexer, Xname, Yname)
        conn = indexer.connectivity
        face_vals = np.asarray(subset.values, dtype=np.float64)
        with NUMBA_THREADING_LOCK:
            node_vals = numbagg.group_nanmean(
                np.repeat(face_vals, 3),
                conn.ravel(),
                num_labels=indexer.vertices.size,
            )
        return xr.DataArray(
            node_vals,
            dims=[self.dim],
            coords=coords.coords,
            name=subset.name,
            attrs=subset.attrs,
        )

    def nodes_to_faces(self, values: np.ndarray, indexer: "UgridIndexer") -> np.ndarray:
        """Mean of the three corner nodes per face; nodes are the last axis."""
        with NUMBA_THREADING_LOCK:
            return numbagg.nanmean(values[..., indexer.connectivity], axis=-1)

    def isel_indexer(self, ds: xr.Dataset, indexer: "UgridIndexer") -> xr.Dataset:
        """Apply a UgridIndexer to ``ds``.

        Face-located datasets are sliced by face_indices only; node-located
        datasets are sliced by vertices.
        """
        if (
            self.face_dim is not None
            and self.face_dim in ds.dims
            and indexer.face_indices is not None
        ):
            return ds.isel({self.face_dim: indexer.face_indices})
        else:
            return ds.isel({self.dim: indexer.vertices})

    def renderable_cell_count(
        self, da: xr.DataArray, indexer: UgridIndexer, *, style: str
    ) -> int:
        """Number of cells rendered for ``da`` under ``indexer``, for the
        renderable-size budget.

        Polygons draw one triangle per face, so are sized by face count
        regardless of variable location. Raster loads the variable's own
        values: one per face for face-located variables (mirroring
        ``isel_indexer``), else one per node.
        """
        n_faces = indexer.connectivity.shape[0]
        if style == "polygons" or (
            self.face_dim is not None and self.face_dim in da.dims
        ):
            return n_faces
        return indexer.vertices.size

    def sel(self, *, bbox: BBox) -> Slicers:
        index = next(iter(self.indexes))
        result = index.sel(
            {self.X: slice(bbox.west, bbox.east), self.Y: slice(bbox.south, bbox.north)}
        )
        # Extract the UgridIndexer from the IndexSelResult
        ugrid_indexer = result.dim_indexers["ugrid"]
        assert isinstance(ugrid_indexer, UgridIndexer)
        return {self.dim: [ugrid_indexer]}

    def corners_to_rings(
        self,
        corner_x: np.ndarray,
        corner_y: np.ndarray,
        *,
        ugrid_indexer: "UgridIndexer | None" = None,
    ) -> np.ndarray:
        """Build a ``(n_faces, 4, 2)`` triangle ring buffer from vertex coords + connectivity."""
        assert ugrid_indexer is not None
        verts = np.column_stack([corner_x, corner_y])
        tri_corners = verts[ugrid_indexer.connectivity]  # (n_faces, 3, 2)
        n = tri_corners.shape[0]
        rings = np.empty((n, 4, 2), dtype=np.float64)
        rings[:, :3, :] = tri_corners
        rings[:, 3, :] = tri_corners[:, 0, :]
        return rings

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
        mesh: MeshTopology | None = None,
    ) -> Self:
        vertices = (
            ds.reset_coords()[[Xname, Yname]]
            .to_dataarray("variable")
            .transpose(..., "variable")
            .data
        )
        assert vertices.shape[-1] == 2, (
            f"Attempting to triangulate vertices with shape={vertices.shape}. Expected (n_points, 2)"
        )
        if crs.is_geographic:
            vertices[:, 0] = normalize_longitude_deg(vertices[:, 0])

        (dim_,) = ds[Xname].dims
        dim = str(dim_)

        if mesh is not None:
            faces = load_connectivity(ds, mesh)
            return cls(
                vertices=vertices,
                faces=faces,
                crs=crs,
                Xname=Xname,
                Yname=Yname,
                dim=dim,
                mesh=mesh,
                fill_value=-1,
            )

        with log_duration("Triangulating"):
            if numbagg.anynan(vertices):
                raise ValueError(
                    f"Triangulation failed. Variables {Xname!r} or {Yname!r} contain NaNs."
                )
            try:
                faces = triangular.delaunay(vertices)
            except Exception as e:
                raise ValueError(
                    f"Triangulation failed. This may indicate bad data in variables {Xname!r}, {Yname!r}."
                    f"Please check whether all values are the same. "
                    f"Original exception: {e!r}"
                ) from None

        return cls(
            vertices=vertices,
            faces=faces,
            crs=crs,
            Xname=Xname,
            Yname=Yname,
            dim=dim,
            fill_value=-1,
        )


# CF geometry container attrs that name other variables.
CF_GEOMETRY_REF_ATTRS = (
    "node_count",
    "part_node_count",
    "interior_ring",
    "node_coordinates",
    "coordinates",
)


@dataclass(init=False, kw_only=True, eq=False)
class Features(GridSystem1D):
    """Vector data cube: features of one geometry type along one dimension.

    Geographic longitudes are wrapped to [-180, 180]. Base of ``PolygonFeatures``
    and ``PointFeatures``; check for those where the geometry type matters.
    """

    crs: CRS
    bbox: BBox
    X: str
    Y: str
    dim: str
    geometries: np.ndarray
    counts: np.ndarray
    lon_spans_globe: bool
    indexes: tuple[xr.Index, ...] = ()
    alternates: tuple[GridMetadata, ...] = ()
    npoints_per_geometry: int = 1
    structural_names: frozenset[str]
    # geographic geometries lie in [lon_west, lon_west + 360], see __init__
    lon_west: ClassVar[float] = -180.0
    dXmin: float = 0
    dYmin: float = 0
    _strtree: "shapely.STRtree" = field(repr=False)

    def __init__(
        self,
        *,
        crs: CRS,
        X: str,
        Y: str,
        dim: str,
        geometries: np.ndarray,
        structural_names: frozenset[str] = frozenset(),
    ):
        import shapely

        self.crs = crs
        self.X, self.Y = X, Y
        self.dim = dim
        self.structural_names = structural_names
        self.indexes = ()
        self.alternates = ()
        self.Z = None
        self._bbox_xform_cache = {}

        geometries = np.array(geometries, dtype=object, copy=True)
        if crs.is_geographic:
            from xpublish_tiles.features import wrap_longitude

            geometries = shapely.transform(geometries, wrap_longitude)
        geometries = self._prepare_geometries(geometries)
        xmin, ymin, xmax, ymax = shapely.total_bounds(geometries)
        self.lon_spans_globe = bool(crs.is_geographic and (xmax - xmin) > 350)
        self.bbox = BBox(west=xmin, east=xmax, south=ymin, north=ymax)
        self.geometries = geometries
        self.counts = shapely.get_num_coordinates(geometries)
        self._strtree = shapely.STRtree(self.geometries)

    @abstractmethod
    def _prepare_geometries(self, geometries: np.ndarray) -> np.ndarray:
        """Normalize the longitude-wrapped geometries for rendering."""

    def vertex_count(self, indices: np.ndarray) -> int:
        return int(self.counts[indices].sum())

    @property
    def strtree(self) -> "shapely.STRtree":
        return self._strtree

    @staticmethod
    def dim_of(ds: xr.Dataset, name: str) -> str:
        """Geometry dim of an xvec coordinate or a CF geometry container."""
        var = ds[name]
        if "geometry_type" in var.attrs:
            # CF point containers may omit node_count: one node per feature. The
            # representative `coordinates` lie on the feature dim even when the
            # node coordinates got a dim of their own (as cf_xarray writes them).
            ref = (
                cf_ref_attr(var, "node_count")
                or cf_ref_attr(var, "coordinates")
                or cf_ref_attr(var, "node_coordinates")
            )
            if ref is None:
                raise ValueError(
                    f"CF geometry container {name!r} has neither node_count nor node_coordinates."
                )
            return str(ds[ref.split()[0]].dims[0])
        (dim,) = var.dims
        return str(dim)

    @staticmethod
    def structural_names_of(ds: xr.Dataset, name: str) -> frozenset[str]:
        """The CF container and every variable it names; empty for xvec."""
        var = ds[name]
        if "geometry_type" not in var.attrs:
            return frozenset()
        names = {name}
        for attr in CF_GEOMETRY_REF_ATTRS:
            names.update(str(cf_ref_attr(var, attr) or "").split())
        return frozenset(names)

    def is_structural_variable(self, var: xr.DataArray) -> bool:
        return super().is_structural_variable(var) or str(var.name) in (
            self.structural_names
        )

    def sel(self, *, bbox: BBox) -> Slicers:
        import shapely

        boxes = [bbox]
        if self.crs.is_geographic:
            # the query box may extend past ±180; features lie in [-180, 180]
            if bbox.east > self.lon_west + 360:
                boxes.append(
                    BBox(bbox.west - 360, bbox.south, bbox.east - 360, bbox.north)
                )
            if bbox.west < self.lon_west:
                boxes.append(
                    BBox(bbox.west + 360, bbox.south, bbox.east + 360, bbox.north)
                )
        query = np.array([shapely.box(b.west, b.south, b.east, b.north) for b in boxes])
        hits = self.strtree.query(query, predicate="intersects")
        indices = np.unique(hits[1]).astype(np.intp)
        return {self.dim: [GeometryIndexer(indices)]}

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, crs: CRS, Xname: str, Yname: str) -> Self:
        container = ds[Xname]
        if "geometry_type" in container.attrs:
            from xpublish_tiles.features import geometries_from_cf

            geometries = geometries_from_cf(ds, Xname)
        else:
            geometries = container.values
        return cls(
            crs=crs,
            X=Xname,
            Y=Yname,
            dim=cls.dim_of(ds, Xname),
            geometries=geometries,
            structural_names=cls.structural_names_of(ds, Xname),
        )


@dataclass(init=False, kw_only=True, eq=False)
class PolygonFeatures(Features):
    """Vector data cube: polygon (or multipolygon) features along one dimension.

    Geographic longitudes are wrapped to [-180, 180], and a feature that crosses
    the antimeridian is split at 180° into parts on both sides.

    A ring edge longer than 180° in longitude counts as an antimeridian crossing,
    so densify a sparse polygon wider than 180° (e.g. a 4-vertex box from -100° to +100°).
    """

    supports_locate: ClassVar[bool] = True

    def _prepare_geometries(self, geometries: np.ndarray) -> np.ndarray:
        import shapely

        if self.crs.is_geographic:
            from xpublish_tiles.features import split_at_antimeridian

            geometries = split_at_antimeridian(geometries)
        # datashader fills by nonzero winding: holes must turn against the shell.
        return shapely.orient_polygons(geometries)

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        """For each point, the position along ``dim`` of a feature that contains it or
        has it on its boundary. Where features overlap, the lowest position wins."""
        import shapely

        if self.crs.is_geographic:
            x = normalize_longitude_deg(x, self.lon_west)
        points, features = self.strtree.query(
            shapely.points(x, y), predicate="intersects"
        )
        order = np.lexsort((features, points))
        hit_points, first = np.unique(points[order], return_index=True)
        positions = np.full(np.shape(x), -1, dtype=np.int64)
        positions[hit_points] = features[order][first]
        return {self.dim: positions}


@dataclass(init=False, kw_only=True, eq=False)
class PointFeatures(Features):
    """Vector data cube: point (or multipoint) features along one dimension.

    Geographic longitudes are wrapped to [-180, 180].
    """

    def _prepare_geometries(self, geometries: np.ndarray) -> np.ndarray:
        return geometries

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        raise PointQueryNotSupportedError(
            "Point queries on point features need a search radius; not supported yet."
        )


@dataclass(init=False, kw_only=True, eq=False)
class HealpixBase(GridSystem):
    """Shared base of the HEALPix layouts; isinstance means "any HEALPix"."""

    crs: CRS
    bbox: BBox
    X: str
    Y: str
    dim: str  # 1-D cell dim; for the cube, the gathered "_healpix_cell"
    grid_info: HealpixGridInfo
    indexes: tuple[xr.Index, ...]

    npoints_per_geometry: int = field(init=False, default=5)
    dXmin: float = 0
    dYmin: float = 0

    def _corner_array(
        self, cell_ids: np.ndarray, depth: int, ellipsoid: Any
    ) -> xr.DataArray:
        import healpix_geo

        lon, lat = healpix_geo.nested.vertices(cell_ids, depth=depth, ellipsoid=ellipsoid)
        lon = np.asarray(lon).ravel()
        lat = np.asarray(lat).ravel()
        corner_dim = "_corner"
        return xr.DataArray(
            np.empty(lon.shape),
            dims=(corner_dim,),
            coords={self.X: ((corner_dim,), lon), self.Y: ((corner_dim,), lat)},
        )

    def corners_to_rings(
        self,
        corner_x: np.ndarray,
        corner_y: np.ndarray,
        *,
        ugrid_indexer: "UgridIndexer | None" = None,
    ) -> np.ndarray:
        """Assemble a ``(n_cells, 5, 2)`` ring buffer from flattened 4-corner arrays."""
        assert corner_x.ndim == 1 and corner_x.size % 4 == 0
        n = corner_x.size // 4
        cx = corner_x.reshape(n, 4)
        cy = corner_y.reshape(n, 4)
        rings = np.empty((n, 5, 2), dtype=np.float64)
        rings[:, :4, 0] = cx
        rings[:, :4, 1] = cy
        rings[:, 4, :] = rings[:, 0, :]
        return rings


@dataclass(init=False, kw_only=True, eq=False)
class Healpix(HealpixBase):
    """Grid system for HealPix discrete global grid."""

    cell_ids_name: str
    cell_ids: np.ndarray
    supports_locate: ClassVar[bool] = True

    def __init__(
        self,
        *,
        crs: CRS,
        dim: str,
        Xname: str,
        Yname: str,
        grid_info: HealpixGridInfo,
        cell_ids_name: str,
        cell_ids: np.ndarray,
        bbox: BBox,
    ):
        self.crs = crs
        self.X, self.Y = Xname, Yname
        self.dim = dim
        self.cell_ids_name = cell_ids_name
        self.grid_info = grid_info
        self.indexes = ()
        self.bbox = bbox
        self.alternates = ()
        self.cell_ids = cell_ids
        self._bbox_xform_cache = {}

        self.antimeridian_cells = np.intersect1d(
            antimeridian_cells(grid_info.level), cell_ids
        )

    @property
    def Xdim(self) -> str:
        return self.dim

    @property
    def Ydim(self) -> str:
        return self.dim

    @property
    def dims(self) -> set[str]:
        return {self.dim}

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        ids = self.grid_info.geographic2cell_ids(x, y)
        if self._ids_are_positions:
            return {self.dim: ids}
        sorter = self._id_sorter
        valid = ids >= 0
        query = ids[valid].astype(self.cell_ids.dtype)
        found = np.minimum(
            np.searchsorted(self.cell_ids, query, sorter=sorter), self.cell_ids.size - 1
        )
        pos = sorter[found]
        out = np.full(ids.shape, -1, dtype=np.int64)
        out[valid] = np.where(self.cell_ids[pos] == query, pos, -1)
        return {self.dim: out}

    @cached_property
    def _ids_are_positions(self) -> bool:
        """Full sphere in id order: the position is the id."""
        return self.cell_ids.size == self.grid_info.ncells and bool(
            np.all(np.diff(self.cell_ids.astype(np.int64)) > 0)
        )

    @cached_property
    def _id_sorter(self) -> np.ndarray:
        return np.argsort(self.cell_ids)

    def sel(self, *, bbox: BBox) -> Slicers:
        """Select cells within the bounding box.

        Uses healpix_geo to find HEALPix cells that intersect the bbox,
        then returns the indices of those cells in our dataset.
        """
        if self.grid_info.indexing_scheme != "nested":
            raise NotImplementedError(
                f"Healpix sel() only supports nested indexing, got {self.grid_info.indexing_scheme!r}"
            )

        # For very large bboxes covering most of the globe, return all cells
        width_lon = bbox.east - bbox.west
        width_lat = bbox.north - bbox.south
        if width_lon >= 360 or width_lat >= 180:
            am_mask = np.isin(self.cell_ids, self.antimeridian_cells, assume_unique=True)
            return {
                self.dim: [HealpixIndexer(indices=slice(None), antimeridian_mask=am_mask)]
            }

        selected = bbox_cell_ids(bbox, self.grid_info.level)

        _, _, indices = np.intersect1d(
            selected, self.cell_ids, assume_unique=True, return_indices=True
        )

        if len(indices) == 0:
            return {
                self.dim: [
                    HealpixIndexer(
                        indices=slice(0, 0),
                        antimeridian_mask=np.array([], dtype=bool),
                    )
                ]
            }

        am_mask = np.isin(
            self.cell_ids[indices], self.antimeridian_cells, assume_unique=True
        )
        return {self.dim: [HealpixIndexer(indices=indices, antimeridian_mask=am_mask)]}

    def cell_corners(
        self,
        *,
        slicers: dict[str, list],
        coarsen_factors: dict[str, int],
    ) -> xr.DataArray:
        """Return a 1D DataArray with flattened (n_cells * 4,) corner lon/lat coords."""
        parts = [np.asarray(self.cell_ids[sl.indices]) for sl in slicers[self.dim]]
        subset_cell_ids = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return self._corner_array(
            subset_cell_ids, self.grid_info.level, self.grid_info.ellipsoid
        )

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
    ) -> Self:
        import healpix_geo  # noqa: F401  # fail at detection, not at render, without the extra

        cell_ids_name = ds.cf.standard_names["healpix_index"][0]
        (mapping,) = (
            v
            for v in ds.variables.values()
            if v.attrs.get("grid_mapping_name") == "healpix"
        )
        info = HealpixGridInfo(
            level=mapping.attrs["refinement_level"],
            indexing_scheme=mapping.attrs["indexing_scheme"],
        )
        (cell_dim,) = ds[cell_ids_name].dims
        # TODO: O(ncells) memory, and sel() does an O(N log N) intersect1d per tile.
        # Full coverage: skip storing ids (position == id). Sorted regional: searchsorted.
        cell_ids = ds[cell_ids_name].load().to_numpy()
        if cell_ids.size == info.ncells:
            bbox = BBox(west=-180, south=-90, east=180, north=90)
        else:
            lon, lat = info.cell_ids2geographic(cell_ids)
            lon = normalize_longitude_deg(lon)
            bbox = BBox(
                west=float(lon.min()),
                south=float(lat.min()),
                east=float(lon.max()),
                north=float(lat.max()),
            )

        return cls(
            crs=crs,
            Xname=Xname,
            Yname=Yname,
            dim=str(cell_dim),
            grid_info=info,
            cell_ids_name=str(cell_ids_name),
            cell_ids=cell_ids,
            bbox=bbox,
        )


@dataclass(kw_only=True, eq=False)
class FacetedGridSystem(GridSystem, ABC):
    """Grid composed of multiple logically faces.

    Each face is an independent `GridSystem` in its own right.
    patch. Currently only the ``polygons`` style renderer is supported;
    raster styles will raise ``ValueError``.

    With polygons, all we need to do is convert the selection to a vector of geometries.
    Note that in many cases, there is no way to create a rectangular 2d mesh that will
    render correctly with quadmesh.
    """

    crs: CRS
    bbox: BBox
    X: str
    Y: str
    Xdim: str
    Ydim: str
    face_dim: str
    faces: tuple[Curvilinear, ...]
    indexes: tuple[xr.Index, ...] = field(default_factory=tuple)
    Z: str | None = None
    dXmin: float = field(init=False)
    dYmin: float = field(init=False)
    npoints_per_geometry: int = field(init=False, default=5)

    def __post_init__(self) -> None:
        self.dXmin = min(f.dXmin for f in self.faces)
        self.dYmin = min(f.dYmin for f in self.faces)

    @property
    def dims(self) -> set[str]:
        return {self.face_dim, self.Xdim, self.Ydim}

    def _face_overlaps(self, input_bbox: BBox, face_bbox: BBox) -> bool:
        """Lat + (lon-wrap-aware for geographic CRS) overlap test for a face.

        ``Curvilinear.sel`` edge-clamps for non-overlapping bboxes (load-bearing
        for its normal caller, which pre-filters via ``bbox_overlap``), so we
        must filter faces ourselves. Face bboxes may be in 0–360 or -180–180
        convention; mod-360 collapses both onto the same circle.
        """
        face_bbox = round_bbox(face_bbox)
        input_bbox = round_bbox(input_bbox)
        if input_bbox.south >= face_bbox.north or input_bbox.north <= face_bbox.south:
            return False
        if not self.crs.is_geographic:
            return input_bbox.west < face_bbox.east and input_bbox.east > face_bbox.west

        def intervals(west: float, east: float) -> list[tuple[float, float]]:
            if east - west >= 360:
                return [(0.0, 360.0)]
            w, e = normalize_longitude_deg(west, 0), normalize_longitude_deg(east, 0)
            if w == e:
                return [(0.0, 360.0)] if east > west else []
            if w < e:
                return [(w, e)]
            return [(w, 360.0), (0.0, e)]

        for iw, ie in intervals(input_bbox.west, input_bbox.east):
            for fw, fe in intervals(face_bbox.west, face_bbox.east):
                if iw < fe and ie > fw:
                    return True
        return False

    def sel(self, *, bbox: BBox) -> Slicers:
        """Return per-face selections wrapped in a ``FacetedIndexer``.

        Follows the ``UgridIndexer`` pattern: a single slicer entry on the
        grid's own special dim (``face_dim``), inside the standard
        ``dict[dim, list[...]]`` return shape. The pipeline pulls the indexer
        out via ``isinstance`` dispatch on ``FacetedGridSystem``.

        Each per-face Slicers dict carries the face's X/Y slicers plus a
        ``face_dim`` entry holding ``slice(i, i+1)``; consumers parse the
        face index from that slice.
        """
        selections: list[Slicers] = []
        for i, face in enumerate(self.faces):
            if not self._face_overlaps(bbox, face.bbox):
                continue
            face_slicers = face.sel(bbox=bbox)
            if _face_slicers_are_empty(face_slicers):
                continue
            face_slicers[self.face_dim] = [slice(i, i + 1)]
            selections.append(face_slicers)
        return {self.face_dim: [FacetedIndexer(selections=selections)]}


@dataclass(init=False, kw_only=True, eq=False)
class HealpixCube(HealpixBase):
    """HEALPix stored as (face=12, y=nside, x=nside); xyf layout, nested ordering.

    Never builds an index: ids come from ``bbox_cell_ids`` and Morton bit arithmetic.
    """

    face_dim: str
    supports_locate: ClassVar[bool] = True

    def __init__(self, *, face_dim: str, Ydim: str, Xdim: str, level: int):
        self.crs = DEFAULT_CRS
        self.X, self.Y = "longitude", "latitude"
        self.dim = "_healpix_cell"
        self.face_dim, self._Ydim, self._Xdim = face_dim, Ydim, Xdim
        self.grid_info = HealpixGridInfo(level=level)
        self.indexes = ()
        self.alternates = ()
        self.bbox = BBox(west=-180, south=-90, east=180, north=90)
        self._bbox_xform_cache = {}

    @property
    def level(self) -> int:
        return self.grid_info.level

    @property
    def Xdim(self) -> str:
        return self._Xdim

    @property
    def Ydim(self) -> str:
        return self._Ydim

    @property
    def dims(self) -> set[str]:
        return {self.face_dim, self._Ydim, self._Xdim}

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
        *,
        face_dim: str = "face",
    ) -> Self:
        import healpix_geo  # noqa: F401  # fail at detection, not at render, without the extra

        return cls(
            face_dim=face_dim, Ydim="y", Xdim="x", level=ds.sizes["x"].bit_length() - 1
        )

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        ids = self.grid_info.geographic2cell_ids(x, y)
        valid = ids >= 0
        out = {
            d: np.full(ids.shape, -1, dtype=np.int64)
            for d in (self.face_dim, self.Ydim, self.Xdim)
        }
        f, yy, xx = nested_to_fyx(ids[valid].astype(np.uint64), self.level)
        for dim, a in zip(
            (self.face_dim, self.Ydim, self.Xdim), (f, yy, xx), strict=True
        ):
            out[dim][valid] = a
        return out

    def __repr__(self) -> str:
        return f"HealpixCube(face_dim={self.face_dim!r}, level={self.level}, crs={crs_repr(self.crs)})"

    def select(
        self,
        bbox: BBox,
        *,
        max_cells: int,
        mercator_stretch: bool = True,
        allow_coarsen: bool = True,
    ) -> list[HealpixCubeIndexer]:
        level = (
            coarse_level(bbox, self.level, max_cells, mercator_stretch=mercator_stretch)
            if allow_coarsen
            else self.level
        )
        factor = 2 ** (self.level - level)
        # `and`, not `or`: a full-width polar strip must still go through the budget
        if bbox.east - bbox.west >= 360 and bbox.north - bbox.south >= 180:
            return self._select_globe(level, factor)
        ids = bbox_cell_ids(bbox, level).astype(np.uint64)
        am = np.isin(ids, antimeridian_cells(level), assume_unique=True)
        f, yc, xc = nested_to_fyx(ids, level)
        # ids sorted => faces contiguous
        bounds = np.searchsorted(f, np.arange(13))
        out = []
        for face in range(12):
            m = slice(bounds[face], bounds[face + 1])
            if m.start == m.stop:
                continue
            y0, y1 = int(yc[m].min()), int(yc[m].max()) + 1
            x0, x1 = int(xc[m].min()), int(xc[m].max()) + 1
            out.append(
                HealpixCubeIndexer(
                    indices=np.arange(m.stop - m.start),
                    antimeridian_mask=am[m],
                    cell_ids=ids[m],
                    level=level,
                    face=face,
                    y=slice(y0 * factor, y1 * factor),
                    x=slice(x0 * factor, x1 * factor),
                    factor=factor,
                    ys=yc[m] - y0,
                    xs=xc[m] - x0,
                )
            )
        return out

    def _select_globe(self, level: int, factor: int) -> list[HealpixCubeIndexer]:
        """Whole faces: ids are the contiguous range ``face*4**level ..``; no masking."""
        n = 4**level
        side = 2**self.level
        _, ys, xs = nested_to_fyx(np.arange(n, dtype=np.uint64), level)
        am = np.zeros(12 * n, dtype=bool)
        am[antimeridian_cells(level)] = True
        return [
            HealpixCubeIndexer(
                indices=np.arange(n),
                antimeridian_mask=am[face * n : (face + 1) * n],
                cell_ids=np.arange(face * n, (face + 1) * n, dtype=np.uint64),
                level=level,
                face=face,
                y=slice(0, side),
                x=slice(0, side),
                factor=factor,
                ys=ys,
                xs=xs,
            )
            for face in range(12)
        ]

    def equals(self, other: object) -> bool:
        return (
            type(self) is type(other)
            and isinstance(other, HealpixCube)
            and self.level == other.level
            and self.face_dim == other.face_dim
        )

    def sel(self, *, bbox: BBox) -> Slicers:
        return {
            self.dim: list(
                self.select(bbox, max_cells=max_polygon_cells(max_render_shape()))
            )
        }

    def gather(self, da: xr.DataArray, indexer: HealpixCubeIndexer) -> xr.DataArray:
        """Block-mean a loaded face rectangle by ``factor`` and gather the selected cells."""
        da = da.reset_coords(drop=True)
        if indexer.factor > 1:
            da = coarsen_mean_pad(
                da, {self._Ydim: indexer.factor, self._Xdim: indexer.factor}
            )
        return da.isel(
            {
                self._Ydim: xr.Variable(self.dim, indexer.ys),
                self._Xdim: xr.Variable(self.dim, indexer.xs),
            }
        )

    def cell_corners(
        self, *, slicers: dict[str, list], coarsen_factors: dict[str, int]
    ) -> xr.DataArray:
        (indexer,) = slicers[self.dim]
        assert isinstance(indexer, HealpixCubeIndexer)
        return self._corner_array(
            indexer.cell_ids, indexer.level, self.grid_info.ellipsoid
        )


@dataclass(kw_only=True, eq=False)
class CubedSphere(FacetedGridSystem):
    """Six-face cubed-sphere grid (GFDL/GMAO Mosaic Gridspec layout).

    At the moment, detection is deliberately narrow — see ``find_cubed_sphere_face_dim``.
    """

    supports_locate: ClassVar[bool] = True

    def locate(self, *, x: np.ndarray, y: np.ndarray) -> PointIndexers:
        """Lowest-numbered non-cap face containing each point; -1 on a miss.
        A finite miss with a polar-cap face present raises, as caps are unsupported."""
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        face = np.full(x.shape, -1, dtype=np.int64)
        row = np.full(x.shape, -1, dtype=np.int64)
        col = np.full(x.shape, -1, dtype=np.int64)
        has_cap = False
        for f, grid in enumerate(self.faces):
            if grid.is_polar_cap:
                has_cap = True
                continue
            todo = np.flatnonzero(face < 0)
            if todo.size == 0:
                break
            hit = grid.locate(x=x[todo], y=y[todo])
            found = hit[grid.Xdim] >= 0
            idx = todo[found]
            face[idx] = f
            row[idx] = hit[grid.Ydim][found]
            col[idx] = hit[grid.Xdim][found]
        if (
            has_cap
            and (np.isfinite(x) & np.isfinite(y) & (np.abs(y) <= 90) & (face < 0)).any()
        ):
            raise PointQueryNotSupportedError(
                "Point queries on polar-cap faces are not supported yet."
            )
        return {
            self.face_dim: face.reshape(shape),
            self.Ydim: row.reshape(shape),
            self.Xdim: col.reshape(shape),
        }

    @classmethod
    def from_dataset(
        cls,
        ds: xr.Dataset,
        crs: CRS,
        Xname: str,
        Yname: str,
        *,
        face_dim: str = "nf",
    ) -> Self:
        face_size = ds.sizes[face_dim]
        # Keep only the 2D lon/lat aux coords
        # - Curvilinear.from_dataset does a cf-xarray axis scan so trimming down avoids pulling in unrelated
        #   variables and their attrs.
        # - Use vertex-mesh corner variables (resolved via SGRID node_coordinates or the GMAO `corner_*`
        #   convention) so Curvilinear can use true shared-vertex corners
        # - Keep the SGRID grid_topology variable (a scalar that survives the per-face isel) so per-face
        #   Curvilinear.from_dataset can re-resolve via SGRID.
        corner_x_name = _resolve_corner_name(ds, Xname)
        corner_y_name = _resolve_corner_name(ds, Yname)
        keep = [Xname, Yname]
        if corner_x_name is not None:
            keep.append(corner_x_name)
        if corner_y_name is not None:
            keep.append(corner_y_name)
        topology_name = _sgrid_topology_var(ds)
        if topology_name is not None:
            keep.append(topology_name)
        coord_ds = ds.reset_coords()[keep]
        # Materialize centers + corners + topology for all faces
        sync_load_async(coord_ds)
        faces: list[Curvilinear] = []
        for i in range(face_size):
            face_ds = cast(xr.Dataset, coord_ds.isel({face_dim: i}))
            # A face is a polar cap if its lat mesh reaches a pole. Prefer
            # corner lats (which hit 90° exactly on cubed-sphere caps); fall
            # back to centers with a looser threshold since center-cell max
            # |lat| on an N×N face is bounded well away from 90° (~87.8° at
            # N=32). Checked against raw (pre-unwrap) coords; independent of
            # lon convention.
            if crs.is_geographic:
                lats = (
                    face_ds.variables[corner_y_name]
                    if corner_y_name is not None and corner_y_name in face_ds.variables
                    else face_ds.variables[Yname]
                )
                cap_lat = float(np.nanmax(np.abs(lats.data)))
                is_polar_cap = cap_lat > 80.0
            else:
                is_polar_cap = False
            faces.append(
                Curvilinear.from_dataset(
                    face_ds, crs, Xname, Yname, is_polar_cap=is_polar_cap
                )
            )

        Xdim = faces[0].Xdim
        Ydim = faces[0].Ydim

        west = min(f.bbox.west for f in faces)
        east = max(f.bbox.east for f in faces)
        south = min(f.bbox.south for f in faces)
        north = max(f.bbox.north for f in faces)
        if crs.is_geographic and ((east - west) >= 350 or face_size == 6):
            # Whole-globe cubed sphere
            west, east = -180.0, 180.0
            south, north = -90.0, 90.0
        bbox = BBox(west=west, south=south, east=east, north=north)

        return cls(
            crs=crs,
            bbox=bbox,
            X=Xname,
            Y=Yname,
            Xdim=Xdim,
            Ydim=Ydim,
            face_dim=face_dim,
            faces=tuple(faces),
        )


_CUBED_SPHERE_PATTERN = re.compile(r"cubed?[-_ ]sphere", re.IGNORECASE)


def find_healpix_cube_dims(ds: xr.Dataset) -> tuple[str, str, str] | None:
    """
    Detect the HEALPix xyf cube layout (face=12, y=nside, x=nside).

    There is no CF-convention for the double pixelization scheme, so we use this ad-hoc
    convention from Zeus AI where the dataset has `healpix_nside` and `face_ordering`
    attributes.
    """
    nside = ds.attrs.get("healpix_nside")
    if nside is None:
        return None
    ordering = ds.attrs.get("face_ordering", "standard")
    if ordering != "standard":
        raise UnsupportedGridError(
            f"HEALPix cube face_ordering={ordering!r} is not supported."
        )
    for var in ds.data_vars.values():
        if not {"face", "y", "x"} <= set(var.dims):
            continue
        n = ds.sizes["x"]
        if (
            ds.sizes["face"] == 12
            and ds.sizes["y"] == n
            and n == nside
            and n & (n - 1) == 0
        ):
            return ("face", "y", "x")
        logger.warning("healpix_nside=%r does not match dims %r", nside, dict(ds.sizes))
        return None
    return None


def find_cubed_sphere_face_dim(
    ds: xr.Dataset, var_name: Hashable | None = None
) -> str | None:
    """Detect GFDL/GMAO Mosaic Gridspec cubed-sphere layout.

    Returns the face-dimension name if detected, else ``None``. Both of these
    must hold:

    1. Global attr ``grid_mapping_name`` matches ``cubed?-sphere`` (e.g.
       GMAO files set ``"gnomonic cubed-sphere"``).
    2. There exists a dim of size 6 shared between the 2D-or-higher
       ``longitude`` and ``latitude`` auxiliary coords, and (if ``var_name``
       is given) also present on that data variable.
    """
    gmn = ds.attrs.get("grid_mapping_name", "")
    if not isinstance(gmn, str) or not _CUBED_SPHERE_PATTERN.search(gmn):
        return None
    coords = ds.cf.coordinates
    lon_candidates = coords.get("longitude", [])
    lat_candidates = coords.get("latitude", [])
    for lon_name in lon_candidates:
        for lat_name in lat_candidates:
            lon = ds[lon_name]
            lat = ds[lat_name]
            if lon.ndim < 3 or lat.ndim < 3:
                continue
            shared = set(lon.dims) & set(lat.dims)
            face_candidates = [d for d in shared if ds.sizes.get(d) == 6]
            if not face_candidates:
                continue
            face_dim = str(face_candidates[0])
            if var_name is not None and var_name in ds.variables:
                if face_dim not in ds[var_name].dims:
                    continue
            return face_dim
    return None


# Type alias for 2D grid systems that have X, Y, and crs attributes
GridSystem2D = RasterAffine | Rectilinear | Curvilinear | Polar


def _parse_proj_convention_crs(attrs: dict) -> CRS | None:
    """Parse CRS from proj: convention attributes.

    The proj: convention uses proj:code (e.g. "EPSG:4326") or proj:wkt2.
    """
    if "proj:code" in attrs:
        try:
            return CRS.from_user_input(attrs["proj:code"])
        except Exception as e:
            logger.error(f"Failed to parse proj:code {attrs['proj:code']!r}: {e}")
    if "proj:wkt2" in attrs:
        try:
            return CRS.from_wkt(attrs["proj:wkt2"])
        except Exception as e:
            logger.error(f"Failed to parse proj:wkt2: {e}")
    return None


def _guess_grid_mappings_and_crs(
    ds: xr.Dataset,
) -> list[GridMappingInfo]:
    """
    Returns all grid mappings, CRS pairs, and coordinate pairs using new cf-xarray API.

    Returns
    -------
    list[GridMappingInfo]
        List of (grid_mapping variable, CRS, (coordinates...)) tuples
    """
    # cf_xarray hashes grid mapping attrs, so drop nested dicts (e.g. zarrs' `_zarrs`)
    ds = ds.copy(deep=False)
    for var in ds.variables.values():
        var.attrs = {k: v for k, v in var.attrs.items() if not isinstance(v, dict)}
    grid_mappings = ds.cf.grid_mappings
    if grid_mappings:
        result = []
        for grid_mapping_obj in grid_mappings:
            grid_mapping_var = grid_mapping_obj.array
            crs = grid_mapping_obj.crs
            # Get the coordinates specified in the grid mapping
            coords = grid_mapping_obj.coordinates or None
            coordinates = (
                coords if coords and len(coords) == 2 and coords != ([], []) else None
            )
            result.append(
                GridMappingInfo(
                    dict(grid_mapping_var.attrs),
                    crs,
                    coordinates,
                    grid_mapping_var_name=str(grid_mapping_var.name),
                )
            )
        return result

    # Fall back to existing single grid mapping approach - construct default grid mapping
    grid_mapping_names: tuple[str, ...] = ()
    if "spatial_ref" in ds.variables:
        grid_mapping_names += ("spatial_ref",)
    elif "crs" in ds.variables:
        grid_mapping_names += ("crs",)

    if len(grid_mapping_names) == 0:
        keys = ds.cf.keys()
        if "latitude" in keys and "longitude" in keys:
            # Construct a default geographic grid mapping
            Xname, Yname = guess_coordinate_vars(ds, DEFAULT_CRS)
            coordinates = (
                tuple(itertools.chain(Xname, Yname)) if Xname and Yname else None
            )
            return [GridMappingInfo({}, DEFAULT_CRS, coordinates)]

        # Check for GeoZarr conventions (spatial: on arrays, proj: on group)
        # Per GeoZarr spec: array-level attrs override group-level attrs
        grid_mapping_attrs: dict[str, Any] = {}
        for var in ds.data_vars:
            var_attrs = ds[var].attrs
            if "spatial:transform" in var_attrs:
                grid_mapping_attrs = {
                    k: v for k, v in var_attrs.items() if k.startswith("spatial:")
                }
                break
        if not grid_mapping_attrs and "spatial:transform" in ds.attrs:
            grid_mapping_attrs = {
                k: v for k, v in ds.attrs.items() if k.startswith("spatial:")
            }

        if grid_mapping_attrs:
            # Add proj: attrs from group level
            proj_attrs = {k: v for k, v in ds.attrs.items() if k.startswith("proj:")}
            grid_mapping_attrs.update(proj_attrs)

            crs = _parse_proj_convention_crs(ds.attrs)
            if crs is not None:
                return [GridMappingInfo(grid_mapping_attrs, crs, None)]

        warnings.warn("No CRS detected", UserWarning, stacklevel=2)
        return [GridMappingInfo({}, None, None)]

    # Handle case where spatial_ref is present but not linked to by a grid_mapping attribute
    result = []
    for grid_mapping_var_name in grid_mapping_names:
        grid_mapping_var = ds[grid_mapping_var_name]
        crs = CRS.from_cf(grid_mapping_var.attrs)
        # For legacy approach, we don't have explicit coordinate info, so pass None
        result.append(
            GridMappingInfo(
                dict(grid_mapping_var.attrs),
                crs,
                None,
                grid_mapping_var_name=grid_mapping_var_name,
            )
        )
    return result


def _guess_grid_mapping_and_crs(
    ds: xr.Dataset,
) -> tuple[dict[str, Any], CRS | None]:
    """
    Returns the first grid mapping attrs and CRS (backwards compatibility).

    Returns
    -------
    grid_mapping attrs dict
    CRS
    """
    all_mappings = _guess_grid_mappings_and_crs(ds)
    return (
        (all_mappings[0].grid_mapping, all_mappings[0].crs)
        if all_mappings
        else ({}, None)
    )


def guess_coordinate_vars(
    ds: xr.Dataset, crs: CRS
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    if is_rotated_pole(crs):
        stdnames = ds.cf.standard_names
        Xname, Yname = (
            stdnames.get("grid_longitude", None),
            stdnames.get("grid_latitude", None),
        )
    elif crs.is_geographic:
        coords = ds.cf.coordinates
        Xname, Yname = coords.get("longitude", None), coords.get("latitude", None)
        # Fall back to X/Y axes: a geographic CRS can still be labelled with
        # axis attrs only (or guessed by ``guess_coord_axis``) and no lat/lon names.
        if Xname is None or Yname is None:
            axes = ds.cf.axes
            Xname = Xname or axes.get("X", None)
            Yname = Yname or axes.get("Y", None)
    else:
        axes = ds.cf.axes
        Xname, Yname = axes.get("X", None), axes.get("Y", None)

    # Filter out scalar (0-d) coordinates — they are metadata, not grid coordinates.
    # Radar datasets have scalar latitude/longitude (site location) alongside
    # 2D lat/lon (gate positions). See https://github.com/openradar/xradar/issues/340
    if Xname is not None:
        filtered = tuple(x for x in Xname if ds[x].ndim > 0)
        if Xname and not filtered:
            logger.debug(
                "All X coordinate candidates are scalar: %s. "
                "No spatial grid coordinates found.",
                Xname,
            )
        Xname = filtered or None
    if Yname is not None:
        filtered = tuple(y for y in Yname if ds[y].ndim > 0)
        if Yname and not filtered:
            logger.debug(
                "All Y coordinate candidates are scalar: %s. "
                "No spatial grid coordinates found.",
                Yname,
            )
        Yname = filtered or None

    return Xname, Yname


def _filter_coordinates(
    coords: tuple[str, ...] | None, skip_coordinates: set[str]
) -> tuple[str, ...] | None:
    """Filter out coordinates that should be skipped. Returns None if no coordinates remain."""
    if coords is None:
        return None
    filtered = tuple(coord for coord in coords if coord not in skip_coordinates)
    return filtered or None


def _guess_coordinates_for_mapping(
    ds: xr.Dataset,
    mapping: GridMappingInfo,
    skip_coordinates: set[str],
) -> tuple[str | None, str | None]:
    """
    Shared logic to guess X and Y coordinate variables for a grid mapping.
    """
    assert mapping.crs is not None, "CRS must not be None at this point"

    # Check for GeoZarr spatial:dimensions first
    spatial_dims = mapping.grid_mapping.get("spatial:dimensions")
    if spatial_dims and len(spatial_dims) == 2:
        # spatial:dimensions is [Y, X] order
        Xname: tuple[str, ...] | None = (spatial_dims[1],)
        Yname: tuple[str, ...] | None = (spatial_dims[0],)
    elif mapping.coordinates:
        # Use explicit coordinates from CF conventions
        Xname, Yname = guess_coordinate_vars(
            ds.reset_coords()[list(mapping.coordinates)].set_coords(
                list(mapping.coordinates)
            ),
            mapping.crs,
        )
    else:
        # Fall back to guessing from full dataset
        Xname, Yname = guess_coordinate_vars(ds, mapping.crs)
        if Xname is None or Yname is None:
            # FIXME: Can we be a little more targeted in what we are guessing?
            ds = ds.cf.guess_coord_axis()
            Xname, Yname = guess_coordinate_vars(ds, mapping.crs)

    # Apply coordinate filtering, we don't want to have guessed coordinate vars
    # that belong to *other* grid mapping variables
    Xname = _filter_coordinates(Xname, skip_coordinates)
    Yname = _filter_coordinates(Yname, skip_coordinates)

    if Xname is None or Yname is None:
        return None, None

    if len(Xname) > 1 or (len(Yname) > 1 and len(ds.data_vars) == 1):
        first = next(iter(ds.data_vars.values()))
        Xname = tuple(x for x in Xname if x in first.attrs.get("coordinates", []))
        Yname = tuple(y for y in Yname if y in first.attrs.get("coordinates", []))

    if not Xname or not Yname:
        return None, None

    if len(Xname) > 1 or len(Yname) > 1:
        raise UnsupportedGridError(
            f"Multiple coordinate options found for grid mapping: {Xname=!r}, {Yname=!r}."
        )

    return Xname[0], Yname[0]


def _find_scalar_coord(ds: xr.Dataset, standard_name: str) -> float | None:
    """Find a scalar coordinate by standard_name or name, or fall back to attributes."""
    # 1. Match by standard_name attribute
    for coord in ds.coords.values():
        if coord.ndim == 0 and coord.attrs.get("standard_name") == standard_name:
            return float(coord)
    # 2. Match by coordinate name (FM-301 mandates "latitude"/"longitude")
    if standard_name in ds.coords and ds[standard_name].ndim == 0:
        return float(ds[standard_name])
    # 3. Fall back to dataset attributes
    for attr in [standard_name, f"radar_{standard_name}", f"center_{standard_name}"]:
        if attr in ds.attrs:
            return float(ds.attrs[attr])
    return None


def _find_polar_coords(ds: xr.Dataset) -> tuple[str | None, str | None]:
    """Find azimuth and range coordinate names by standard_name."""
    std_names = ds.cf.standard_names
    az_candidates = std_names.get("ray_azimuth_angle", [])
    rng_candidates = std_names.get("projection_range_coordinate", [])
    az_name = next((str(n) for n in az_candidates if ds[n].ndim == 1), None)
    rng_name = next((str(n) for n in rng_candidates if ds[n].ndim == 1), None)
    if az_name and rng_name:
        return az_name, rng_name
    return None, None


def _is_polar_grid(X: xr.DataArray, Y: xr.DataArray) -> bool:
    """Check if coordinates represent a polar radar grid (1D azimuth + 1D range)."""
    if X.ndim != 1 or Y.ndim != 1:
        return False
    x_sn = X.attrs.get("standard_name", "")
    y_sn = Y.attrs.get("standard_name", "")
    return (x_sn == "ray_azimuth_angle" and y_sn == "projection_range_coordinate") or (
        y_sn == "ray_azimuth_angle" and x_sn == "projection_range_coordinate"
    )


def _detect_grid_metadata(
    ds: xr.Dataset,
    mapping: GridMappingInfo,
    skip_coordinates: set[str],
) -> GridMetadata | None:
    """
    Create a GridMetadata for a specific CRS mapping.
    """
    assert mapping.crs is not None, "CRS must not be None"

    if (mesh := detect_mesh(ds)) is not None:
        node_X, node_Y = mesh.node_coordinates
        return GridMetadata(
            X=node_X,
            Y=node_Y,
            crs=mapping.crs,
            grid_cls=Triangular,
            mesh=mesh,
        )

    Xname, Yname = _guess_coordinates_for_mapping(ds, mapping, skip_coordinates)

    if mapping.grid_mapping.get("grid_mapping_name") == "healpix":
        assert Xname is not None and Yname is not None
        return GridMetadata(X=Xname, Y=Yname, grid_cls=Healpix, crs=mapping.crs)

    # An affine transform (GeoZarr spatial:transform or GDAL GeoTransform) beats
    # 1D coordinate values: the two can disagree by a fraction of a pixel.
    has_transform = (
        mapping.grid_mapping.get("spatial:transform") is not None
        or mapping.grid_mapping.get("GeoTransform") is not None
    )
    if (
        has_transform
        and Xname is not None
        and Yname is not None
        and ds[Xname].ndim == 1
        and ds[Yname].ndim == 1
        and ds[Xname].dims != ds[Yname].dims
    ):
        return GridMetadata(
            X=Xname,
            Y=Yname,
            crs=mapping.crs,
            grid_cls=RasterAffine,
        )

    if Xname is None or Yname is None:
        # Handle the fallback case where coordinates can't be determined normally
        # Check for GeoZarr spatial:dimensions in mapping (already collected from array/group attrs)
        spatial_dims = mapping.grid_mapping.get("spatial:dimensions")
        if spatial_dims is not None and len(spatial_dims) == 2:
            # spatial:dimensions is [Y, X] order
            y_dim, x_dim = spatial_dims[0], spatial_dims[1]
            Xname, Yname = x_dim, y_dim
            return GridMetadata(
                X=Xname,
                Y=Yname,
                crs=mapping.crs,
                grid_cls=RasterAffine,
            )

        if not mapping.grid_mapping:
            raise UnsupportedGridError(
                "Creating raster affine grid system failed. "
                "No explicit coordinate variables were detected and "
                "no grid_mapping variable was detected."
            )

        # Check for spatial:transform (GeoZarr) or GeoTransform (CF/GDAL)
        spatial_transform = mapping.grid_mapping.get("spatial:transform")
        geo_transform = mapping.grid_mapping.get("GeoTransform")

        if spatial_transform is None and geo_transform is None:
            raise UnsupportedGridError(
                "Creating raster affine grid system failed. "
                "No explicit coordinate variables were detected and "
                "no spatial:transform or GeoTransform attribute is present on "
                f"grid mapping variable: {mapping.grid_mapping_var_name!r}"
            )

        # Use regex patterns to find coordinate dimensions
        x_dim = match_coord_dim(X_COORD_PATTERN, ds.dims)
        y_dim = match_coord_dim(Y_COORD_PATTERN, [d for d in ds.dims if str(d) != x_dim])
        if not (x_dim and y_dim):
            raise UnsupportedGridError(
                "Creating raster affine grid system failed. "
                "No explicit coordinate variables were detected and "
                "no x or y dimensions could be inferred. "
            )
        return GridMetadata(
            X=x_dim,
            Y=y_dim,
            crs=mapping.crs,
            grid_cls=RasterAffine,
        )

    # From here, Xname and Yname are known - determine the appropriate grid class
    X = ds[Xname]
    Y = ds[Yname]

    if _is_polar_grid(X, Y):
        grid_cls = Polar
    elif X.ndim == 1 and Y.ndim == 1:
        if is_rotated_pole(mapping.crs):
            raise UnsupportedGridError("Rotated pole grids are not supported yet.")
        if X.dims == Y.dims:
            grid_cls = Triangular
        elif mapping.grid_mapping.get("grid_mapping_name") == "geostationary":
            grid_cls = Geostationary
        else:
            grid_cls = Rectilinear
    elif X.ndim == 2 and Y.ndim == 2:
        grid_cls = Curvilinear
    else:
        raise UnsupportedGridError(
            f"Unsupported coordinate dimensionality: {Xname} has ndim={X.ndim}, "
            f"{Yname} has ndim={Y.ndim}. Expected 1D or 2D coordinate arrays."
        )

    return GridMetadata(X=Xname, Y=Yname, crs=mapping.crs, grid_cls=grid_cls)


def find_geometry(ds: xr.Dataset) -> str | None:
    """Name of the first xvec geometry coordinate or CF geometry container. Imports nothing."""
    for name, index in ds.xindexes.items():
        if (
            type(index).__name__ == "GeometryIndex"
            and type(index).__module__.startswith("xvec")
            and ds[name].ndim == 1
        ):
            return str(name)
    for name, var in ds.variables.items():
        if "geometry_type" in var.attrs:
            return str(name)
    return None


def detect_features(ds: xr.Dataset) -> GridMetadata | None:
    """Detect a vector data cube: an xvec geometry coordinate or a CF geometry container.

    Raises ``UnsupportedGridError`` for an xvec coordinate that has no CRS or is not
    all polygons or all points. A CF container that is neither polygon nor point, or
    has no CRS, is not ``Features``.
    """
    name = find_geometry(ds)
    if name is None:
        return None
    if "geometry_type" in ds[name].attrs:
        try:
            return features_metadata(ds, name)
        except UnsupportedGridError:
            return None
    return features_metadata(ds, name)


def features_metadata(ds: xr.Dataset, name: str) -> GridMetadata:
    """``PolygonFeatures`` or ``PointFeatures`` metadata for the geometry ``name``.

    Raises ``UnsupportedGridError`` for geometries that are not all polygons or all
    points, or no CRS.
    """
    container = ds[name]
    if "geometry_type" not in container.attrs:
        index = ds.xindexes[name]
        return _features_metadata_from_xvec(ds, name, index)
    return _features_metadata_from_cf(ds, name)


def _features_metadata_from_xvec(ds: xr.Dataset, name: str, index: Any) -> GridMetadata:
    import shapely
    from shapely import GeometryType

    if index.crs is None:
        raise UnsupportedGridError(f"Geometry coordinate {name!r} has no CRS.")
    type_ids = shapely.get_type_id(ds[name].values)
    if np.isin(type_ids, (GeometryType.POLYGON, GeometryType.MULTIPOLYGON)).all():
        grid_cls = PolygonFeatures
    elif np.isin(type_ids, (GeometryType.POINT, GeometryType.MULTIPOINT)).all():
        grid_cls = PointFeatures
    else:
        raise UnsupportedGridError(
            f"Geometry coordinate {name!r} must hold only polygons or only points."
        )
    return GridMetadata(X=name, Y=name, crs=index.crs, grid_cls=grid_cls)


CF_GEOMETRY_GRIDS: dict[str, type[Features]] = {
    "polygon": PolygonFeatures,
    "point": PointFeatures,
}


def _features_metadata_from_cf(ds: xr.Dataset, name: str) -> GridMetadata:
    container = ds[name]
    geometry_type = container.attrs["geometry_type"]
    if geometry_type not in CF_GEOMETRY_GRIDS:
        raise UnsupportedGridError(
            f"CF geometry container {name!r} has unsupported geometry_type "
            f"{geometry_type!r}; only {sorted(CF_GEOMETRY_GRIDS)} are supported."
        )
    mappings = _guess_grid_mappings_and_crs(ds)
    grid_mapping = cf_ref_attr(container, "grid_mapping")
    mapping = next(
        (m for m in mappings if m.grid_mapping_var_name == grid_mapping),
        mappings[0] if mappings else None,
    )
    if mapping is None or mapping.crs is None:
        raise UnsupportedGridError(f"CF geometry container {name!r} has no CRS.")
    return GridMetadata(
        X=name, Y=name, crs=mapping.crs, grid_cls=CF_GEOMETRY_GRIDS[geometry_type]
    )


def guess_grid_metadata(
    ds: xr.Dataset,
    *,
    all_mappings: list[GridMappingInfo] | None = None,
    detect_vector: bool = True,
) -> GridMetadata | None:
    """Return ``GridMetadata`` for ``ds``'s primary grid mapping, or ``None``
    if no CRS can be detected from attributes alone.

    Inspects grid_mapping variables, CF coordinate attributes, and coordinate
    shapes only. Use this when you need the grid class or primary X/Y coordinate names
    without paying to construct the full grid system.

    Pass ``all_mappings`` to reuse a previously computed
    ``_guess_grid_mappings_and_crs(ds)`` result and avoid recomputing it.

    ``detect_vector=False`` skips ``Features`` detection, for callers that
    handle vector data cubes separately.
    """
    if detect_vector and (features_meta := detect_features(ds)) is not None:
        return features_meta

    cube_dims = find_healpix_cube_dims(ds)
    if cube_dims is not None:
        return GridMetadata(
            X="longitude",
            Y="latitude",
            crs=DEFAULT_CRS,
            grid_cls=HealpixCube,
            face_dim=cube_dims[0],
        )

    face_dim = find_cubed_sphere_face_dim(ds)
    if face_dim is not None:
        cf_coords = ds.cf.coordinates
        lon_name = next(
            (str(c) for c in cf_coords.get("longitude", []) if face_dim in ds[c].dims),
            None,
        )
        lat_name = next(
            (str(c) for c in cf_coords.get("latitude", []) if face_dim in ds[c].dims),
            None,
        )
        if lon_name is not None and lat_name is not None:
            return GridMetadata(
                X=lon_name,
                Y=lat_name,
                crs=DEFAULT_CRS,
                grid_cls=CubedSphere,
                face_dim=face_dim,
            )

    if all_mappings is None:
        all_mappings = _guess_grid_mappings_and_crs(ds)
    if not all_mappings or all_mappings[0].crs is None:
        return None
    skip_coordinates = set(
        itertools.chain(*(mapping.coordinates or [] for mapping in all_mappings[1:]))
    )
    return _detect_grid_metadata(ds, all_mappings[0], skip_coordinates)


@time_debug
def _guess_grid_for_dataset(ds: xr.Dataset) -> GridSystem:
    """
    Does some grid_mapping & CRS auto-guessing with support for multiple grid mappings.

    Raises RuntimeError to indicate that we might try again.
    """
    all_mappings = _guess_grid_mappings_and_crs(ds)
    primary_grid_metadata = guess_grid_metadata(
        ds, all_mappings=all_mappings, detect_vector=False
    )
    if primary_grid_metadata is None:
        raise UnsupportedGridError("CRS/grid system not detected")
    extra: dict[str, Any] = {}
    if primary_grid_metadata.face_dim is not None:
        extra["face_dim"] = primary_grid_metadata.face_dim
    if primary_grid_metadata.mesh is not None:
        extra["mesh"] = (
            primary_grid_metadata.mesh
        )  # TODO: review interaction with alternates
    primary_grid = primary_grid_metadata.grid_cls.from_dataset(
        ds,
        primary_grid_metadata.crs,
        primary_grid_metadata.X,
        primary_grid_metadata.Y,
        **extra,
    )

    # Create alternate grid systems from remaining mappings
    alternates = []
    for mapping in all_mappings[1:]:
        try:
            alternate_grid = _detect_grid_metadata(ds, mapping, set())
            if alternate_grid is not None:
                alternates.append(alternate_grid)
            else:
                raise UnsupportedGridError("Could not detect grid metadata")
        except UnsupportedGridError as e:
            # Skip grid systems that can't be created but warn about it
            gm_name = mapping.grid_mapping_var_name or "unknown"
            warnings.warn(
                f"Could not create alternate grid for grid mapping '{gm_name}': {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

    # Update primary grid with alternates
    # Since dataclass is frozen=False for base class, we can modify alternates directly
    primary_grid.alternates = tuple(alternates)

    return primary_grid


#: Domain geometry, not vertical coordinates. cf-xarray flags them ``vertical``
#: because a ``positive`` attr alone meets its criteria (FVCOM/ROMS ``h``).
NOT_VERTICAL_COORDINATE_STANDARD_NAMES = frozenset(
    {
        "sea_floor_depth_below_geoid",
        "sea_floor_depth_below_mean_sea_level",
        "sea_floor_depth_below_reference_ellipsoid",
        "sea_floor_depth_below_sea_surface",
        "sea_surface_height_above_geoid",
        "sea_surface_height_above_mean_sea_level",
        "sea_surface_height_above_reference_ellipsoid",
        "surface_altitude",
        "water_surface_height_above_reference_datum",
    }
)


def _guess_z_dimension(da: xr.DataArray, *, exclude_dims: set[str]) -> str | None:
    # Returns the name of a Z coordinate variable on ``da`` whose underlying
    # dimension is in ``da.dims``. The coordinate may itself be a dim coord
    # (e.g. ``depth`` on dim ``depth``) or a 1D non-dim coord (e.g. ``deptht``
    # on dim ``k``).
    # ``exclude_dims``: the horizontal grid dims. A Z coord never lives on one;
    # this rejects bathymetry that has no standard_name.
    possible = set(da.cf.coordinates.get("vertical", {})) | set(da.cf.axes.get("Z", {}))
    for z in sorted(possible):
        if z not in da.coords:
            continue
        zda = da.coords[z]
        if zda.attrs.get("standard_name") in NOT_VERTICAL_COORDINATE_STANDARD_NAMES:
            continue
        if zda.ndim == 1 and zda.dims[0] in da.dims and zda.dims[0] not in exclude_dims:
            return z
    return None


def _check_edge_located(grid: GridSystem, var: xr.DataArray) -> None:
    """Per-variable check: depends on ``location`` attrs, not dims, so it must
    run outside the dim-keyed grid cache or it poisons siblings on the same dims."""
    if (
        isinstance(grid, Triangular)
        and grid.mesh is not None
        and var.attrs.get("location") == "edge"
    ):
        raise UnsupportedGridError(
            f"Variable {var.name!r} is edge-located on a UGRID mesh; "
            "edge-located rendering is not yet supported."
        )


def _validate_grid_dims(grid: GridSystem, var: xr.DataArray) -> None:
    spatial = grid.dims_for(var)
    if not spatial:
        raise UnsupportedGridError(
            f"Variable {var.name!r} has no dim matching detected grid "
            f"{type(grid).__name__} (grid dims: {sorted(grid.dims)}, "
            f"var dims: {var.dims!r})"
        )
    if not isinstance(grid, Triangular):
        missing = grid.dims - spatial
        if missing:
            raise UnsupportedGridError(
                f"Variable {var.name!r} is missing spatial dim(s) "
                f"{sorted(missing)} required by detected grid "
                f"{type(grid).__name__}"
            )


def _lookup_cached_grid(cache_key: tuple | None, name: Hashable) -> GridSystem | None:
    """Return a cached grid for ``cache_key``, or ``None`` if absent.

    Raises ``UnsupportedGridError`` if a previous detection failure was cached for
    this key (see ``_DetectionFailure``).
    """
    if cache_key is None or cache_key not in _GRID_CACHE:
        return None
    if isinstance(cached := _GRID_CACHE[cache_key], _DetectionFailure):
        raise UnsupportedGridError(
            f"No grid system detected for {name!r} (cached failure): {cached.reason}"
        )
    return cached


def _coordinates_attr_error(ds: xr.Dataset, name: Hashable) -> str | None:
    """CF requires each ``coordinates`` entry to use only the variable's dims; xarray decoding moves the attr into ``encoding``."""
    var = ds[name]
    attr = var.attrs.get("coordinates", var.encoding.get("coordinates"))
    if not isinstance(attr, str):
        return None
    foreign = {
        coord: ds[coord].dims
        for coord in attr.split()
        if coord in ds.variables and not set(ds[coord].dims) <= set(var.dims)
    }
    if not foreign:
        return None
    listed = ", ".join(f"{coord!r} (dims {dims!r})" for coord, dims in foreign.items())
    return (
        f"Variable {name!r} (dims {var.dims!r}) has coordinates={attr!r}, but "
        f"{listed} use dims the variable does not have. Point the `coordinates` "
        "attribute at coordinates on the variable's own dims, or remove it."
    )


def guess_grid_system(
    ds: xr.Dataset,
    name: Hashable,
    *,
    cf_coords: dict | None = None,
) -> GridSystem:
    """
    Guess the grid system for a dataset.

    Uses caching with ds.attrs['_xpublish_id'] as cache key if present.
    If no _xpublish_id, skips caching to avoid cross-contamination.

    ``cf_coords`` may be the precomputed ``ds.cf.coordinates`` mapping;
    passing it avoids redundant cf-accessor lookups when this function is
    called repeatedly per variable.
    """
    if name not in ds:
        raise VariableNotFoundError(f"Variable {name!r} not found in dataset.")

    if cf_coords is None:
        cf_coords = ds.cf.coordinates

    if (xpublish_id := ds.attrs.get("_xpublish_id")) is None:
        logger.warning(
            "Dataset has no '_xpublish_id' attr; grid system caching is disabled "
            "and the grid will be rebuilt on every request."
        )
    cache_key = (
        (xpublish_id, xarray_object_key(ds[name], cf_coords=cf_coords))
        if xpublish_id is not None
        else None
    )

    if (cached := _lookup_cached_grid(cache_key, name)) is not None:
        _validate_grid_dims(cached, ds[name])
        _check_edge_located(cached, ds[name])
        return cached

    with GRID_DETECTION_LOCK, suppress_cf_dangling_ref_warnings():
        # Double-check in case another thread populated cache while we waited
        if (cached := _lookup_cached_grid(cache_key, name)) is not None:
            _validate_grid_dims(cached, ds[name])
            _check_edge_located(cached, ds[name])
            return cached

        try:
            grid = _detect_grid_system(ds, name)
        except UnsupportedGridError as err:
            hint = _coordinates_attr_error(ds, name)
            # Cache the failure so callers sharing this dim-signature don't
            # repeat the (sometimes multi-second) fallback chain.
            if cache_key is not None:
                _GRID_CACHE[cache_key] = _DetectionFailure(hint or str(err))
            if hint is None:
                raise
            raise UnsupportedGridError(hint) from err

        if cache_key is not None:
            _GRID_CACHE[cache_key] = grid

    _check_edge_located(grid, ds[name])
    return grid


def _detect_grid_system(ds: xr.Dataset, name: Hashable) -> GridSystem:
    """Run grid detection for ``name`` without any caching.

    Raises ``UnsupportedGridError`` if no grid applies to ``name`` and
    ``VariableNotFoundError`` if ``name`` isn't in ``ds``.
    """
    try:
        cf_sub = ds.cf[[name]]
    except KeyError:
        raise VariableNotFoundError(f"Variable {name!r} not found in dataset.") from None

    # cf-xarray doesn't follow the UGRID ``mesh`` attribute, so the cf
    # subset drops the mesh_topology variable, connectivity, and node coords.
    # Without those, detect_mesh returns None and detection falls back to
    # Delaunay on face centroids. Work from the full ds whenever the variable
    # points at a UGRID mesh.
    mesh_attr = ds[name].attrs.get("mesh")
    is_ugrid_var = bool(
        mesh_attr
        and mesh_attr in ds.variables
        and ds[mesh_attr].attrs.get("cf_role") == "mesh_topology"
    )
    if is_ugrid_var:
        cf_sub = ds

    geometry = find_geometry(ds)
    if geometry is not None and Features.dim_of(ds, geometry) in ds[name].dims:
        features_meta = features_metadata(ds, geometry)
        grid = features_meta.grid_cls.from_dataset(
            ds, features_meta.crs, features_meta.X, features_meta.Y
        )
        var = cf_get(ds, name)
        grid.Z = _guess_z_dimension(var, exclude_dims=grid.dims_for(var))
        _validate_grid_dims(grid, var)
        return grid
    if geometry is not None:
        # The geometry's node coordinates must not be mistaken for a point cloud.
        structural = Features.structural_names_of(ds, geometry) | {geometry}
        ds = ds.drop_vars(list(structural & set(ds.variables) - {str(name)}))

    try:
        meta = guess_grid_metadata(cf_sub)
    except UnsupportedGridError:
        meta = None

    # Preload the primary mapping's X/Y on the *outer* ds.
    # This allows reuse of loaded coordinates for datasets where
    # some arrays have a vertical dimension.
    # TODO: delete this when we cache the horizontal grid separately
    if (
        meta is not None
        and meta.grid_cls is not RasterAffine
        and meta.X in ds.variables
        and meta.Y in ds.variables
    ):
        _sync_load_coords(ds, meta.X, meta.Y)
        # Refresh cf_sub — for UGRID stay on the full ds to keep mesh+connectivity.
        cf_sub = ds if is_ugrid_var else ds.cf[[name]]

    if meta is not None and meta.grid_cls is HealpixCube:
        dims = find_healpix_cube_dims(ds)
        assert dims is not None
        grid = HealpixCube.from_dataset(ds, meta.crs, meta.X, meta.Y, face_dim=dims[0])
        var = cf_get(ds, name)
        grid.Z = _guess_z_dimension(var, exclude_dims=grid.dims_for(var))
        _validate_grid_dims(grid, var)
        return grid

    # Cubed sphere has its own construction signature (face_dim) and uses
    # the outer ds for Z lookup, so dispatch directly instead of going
    # through ``_guess_grid_for_dataset``.
    if meta is not None and meta.grid_cls is CubedSphere:
        assert meta.face_dim is not None
        grid = CubedSphere.from_dataset(
            ds, meta.crs, meta.X, meta.Y, face_dim=meta.face_dim
        )
        var = cf_get(ds, name)
        grid.Z = _guess_z_dimension(var, exclude_dims=grid.dims_for(var))
        _validate_grid_dims(grid, var)
        return grid

    try:
        grid = _guess_grid_for_dataset(cf_sub)
    except UnsupportedGridError:
        # Check for polar radar grid (needs full ds for scalar lat/lon)
        az_coord, rng_coord = _find_polar_coords(ds)
        if az_coord is not None and rng_coord is not None:
            grid = Polar.from_dataset(ds, CRS.from_epsg(4326), az_coord, rng_coord)
        else:
            try:
                grid = _guess_grid_for_dataset(ds)
            except UnsupportedGridError:
                ds = ds.cf.guess_coord_axis()
                grid = _guess_grid_for_dataset(ds)
    except KeyError:
        raise VariableNotFoundError(f"Variable {name!r} not found in dataset.") from None

    # The full-dataset fallback above can return a grid that doesn't
    # actually apply to ``name`` (e.g. an auxiliary var like ``contacts``
    # on a cubed-sphere dataset shares the ``face_dim`` but lacks the
    # 2D lat/lon dims). Reject these so per-variable callers can skip them.
    var = cf_get(ds, name)
    grid.Z = _guess_z_dimension(var, exclude_dims=grid.dims_for(var))
    _validate_grid_dims(grid, var)
    return grid


def detect_grids(
    ds: xr.Dataset,
    *,
    cf_coords: dict | None = None,
) -> dict[str, GridSystem]:
    """Map each renderable data variable to its grid system.

    Variables that share a spatial-dimension signature (see
    ``xarray_object_key``) share a grid, so detection runs once per signature
    group and the result fans out to every member. This collapses the
    per-variable (and per-TMS) detection the metadata endpoints used to do —
    e.g. a GOES dataset with dozens of bands on one geostationary grid resolves
    to a single detection.

    Groups with no non-time spatial dimensions, or whose detection finds no
    grid (e.g. ancillary/metadata variables like ``goes_imager_projection``),
    are skipped — their variables are not renderable as tiles and are absent
    from the returned mapping.
    """
    if cf_coords is None:
        cf_coords = ds.cf.coordinates

    groups: dict[tuple, list[str]] = {}
    for name, var in ds.data_vars.items():
        if not (signature := xarray_object_key(var, cf_coords=cf_coords)):
            continue
        groups.setdefault(signature, []).append(str(name))

    grids: dict[str, GridSystem] = {}
    for names in groups.values():
        try:
            grid = guess_grid_system(ds, names[0], cf_coords=cf_coords)
        except (UnsupportedGridError, VariableNotFoundError):
            continue
        for name in names:
            # Skip the grid's coordinate vars and UGRID structural vars (e.g.
            # ``nv``); they share a spatial signature but aren't data layers.
            if grid.is_structural_variable(ds[name]):
                continue
            grids[name] = grid
    return grids
