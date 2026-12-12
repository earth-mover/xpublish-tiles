#!/usr/bin/env python3


import asyncio
import io
from dataclasses import replace
from itertools import pairwise
from typing import Any

import cf_xarray  # noqa: F401 - Enable cf accessor
import datashader as dsh
import morecantile
import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from morecantile import Tile
from PIL import Image
from pyproj import CRS
from pyproj.aoi import BBox

import xarray as xr
from src.xpublish_tiles.render.raster import nearest_on_uniform_grid_quadmesh
from tests import NUMERIC_DTYPES, create_query_params
from xarray.testing import assert_equal
from xpublish_tiles import config
from xpublish_tiles.grids import (
    Geostationary,
    HealpixCube,
    guess_grid_system,
)
from xpublish_tiles.lib import (
    THREAD_POOL_NUM_THREADS,
    AsyncLoadTimeoutError,
    IndexingError,
    InvalidCoordinateValues,
    MissingParameterError,
    UnsupportedStyleError,
    VariableNotFoundError,
    async_run,
    check_transparent_pixels,
    decompressed_size_bytes,
    get_data_load_semaphore,
    max_render_shape,
    normalize_slicers,
)
from xpublish_tiles.logger import with_accumulated_logs
from xpublish_tiles.pipeline import (
    apply_query,
    apply_slicers,
    bbox_overlap,
    find_rgb_band_dim,
    has_rgb_bands,
    load_plans,
    pipeline,
    subset_to_bbox,
)
from xpublish_tiles.render.raster import fill_nonfinite_nearest
from xpublish_tiles.testing.datasets import (
    CUBED_SPHERE,
    CURVILINEAR,
    FORECAST,
    FVCOM_MACHIAS_BAY,
    GEOSTATIONARY,
    GLOBAL_6KM,
    GLOBAL_6KM_360,
    GLOBAL_HEALPIX_CUBE_L3,
    GLOBAL_HEALPIX_CUBE_L5,
    GLOBAL_HEALPIX_L3,
    GLOBAL_NANS,
    HRRR,
    IFS,
    PARA,
    REDGAUSS_N320,
    REGIONAL_HEALPIX_NA,
    RGB,
    RGB_UINT8,
    TRIPOLE_ANTIMERIDIAN,
    TRIPOLE_GLOBAL_UNWRAPPED,
    UGRID_TRIANGLES,
    _create_global_healpix,
    create_global_dataset,
)
from xpublish_tiles.testing.lib import (
    as_pytestparams,
    assert_render_matches_snapshot,
    compare_image_buffers,
    compare_image_buffers_with_debug,
    visualize_tile,
)
from xpublish_tiles.testing.tiles import (
    CURVILINEAR_TILES,
    GEOSTATIONARY_TILES,
    HEALPIX_CUBE_TILES,
    PARA_TILES,
    RGB_TILES,
    TILES,
    WEBMERC_TMS,
    WGS84_TMS,
    TileTestParam,
)
from xpublish_tiles.types import (
    ContinuousData,
    DataType,
    ImageFormat,
    OutputBBox,
    OutputCRS,
    PopulatedRenderContext,
    QueryParams,
    RGBData,
)


@st.composite
def bboxes(draw):
    """Generate valid bounding boxes for testing."""
    # Generate latitude bounds (must be within -90 to 90)
    south = draw(st.floats(min_value=-89.9, max_value=89.9))
    north = draw(st.floats(min_value=south + 0.1, max_value=90.0))

    # Generate longitude bounds (can be any range, including wrapped)
    west = draw(st.floats(min_value=-720.0, max_value=720.0))
    east = draw(st.floats(min_value=west + 0.1, max_value=west + 360.0))

    return BBox(west=west, south=south, east=east, north=north)


@given(
    bbox=bboxes(),
    grid_config=st.sampled_from(
        [
            (BBox(west=0.0, south=-90.0, east=360.0, north=90.0), "0-360"),
            (BBox(west=-180.0, south=-90.0, east=180.0, north=90.0), "-180-180"),
        ]
    ),
)
@example(
    bbox=BBox(west=-200.0, south=20.0, east=-190.0, north=40.0),
    grid_config=(BBox(west=0.0, south=-90.0, east=360.0, north=90.0), "0-360"),
)
@example(
    bbox=BBox(west=400.0, south=20.0, east=420.0, north=40.0),
    grid_config=(BBox(west=-180.0, south=-90.0, east=180.0, north=90.0), "-180-180"),
)
@example(
    bbox=BBox(west=-1.0, south=0.0, east=0.0, north=1.0),
    grid_config=(BBox(west=0.0, south=-90.0, east=360.0, north=90.0), "0-360"),
)
def test_bbox_overlap_detection(bbox, grid_config):
    """Test the bbox overlap detection logic handles longitude wrapping correctly."""
    grid_bbox, grid_description = grid_config
    # All valid bboxes should overlap with global grids due to longitude wrapping
    assert bbox_overlap(bbox, grid_bbox, True), (
        f"Valid bbox {bbox} should overlap with global {grid_description} grid. "
        f"Longitude wrapping should handle any longitude values."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
async def test_pipeline_dtypes(dtype, png_snapshot):
    """Test that the full rendering pipeline handles all numeric dtypes."""
    ds = create_global_dataset()
    rng = np.random.default_rng(42)
    shape = ds["foo"].shape
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        lo = max(info.min, -10000)
        hi = min(info.max, 10000)
        data = rng.integers(lo, hi, size=shape, dtype=dtype)
    else:
        data = rng.uniform(-1, 1, size=shape).astype(dtype)
    ds["foo"] = ds["foo"].copy(data=data)
    ds["foo"].attrs["valid_min"] = (
        int(data.min()) if np.issubdtype(dtype, np.integer) else float(data.min())
    )
    ds["foo"].attrs["valid_max"] = (
        int(data.max()) if np.issubdtype(dtype, np.integer) else float(data.max())
    )
    tile = Tile(x=2, y=1, z=2)
    query_params = create_query_params(tile, WEBMERC_TMS)
    with config.set(rectilinear_check_min_size=0):
        result = await pipeline(ds, query_params)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(TILES))
async def test_pipeline_tiles(global_datasets, tile, tms, png_snapshot, pytestconfig):
    """Test pipeline with various tiles using their native TMS CRS."""
    ds = global_datasets
    query_params = create_query_params(tile, tms)
    with config.set(rectilinear_check_min_size=0):
        result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result,
        png_snapshot,
        # we have small rasterization differences in CI
        perceptual_threshold=0.99
        if ds.attrs["name"] == "reduced_gaussian_n320"
        else None,
    )


POLYGON_EDGE_TILES = [
    TileTestParam(
        tile=Tile(x=t.tile.x * 2, y=t.tile.y * 2, z=t.tile.z + 1),
        tms=t.tms,
        name=t.name,
    )
    for t in TILES
    if 3 <= t.tile.z <= 5
    and any(
        k in t.name for k in ("antimeridian", "corner", "prime", "small_bbox", "zoom")
    )
]


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(POLYGON_EDGE_TILES))
async def test_pipeline_tiles_polygons(
    global_datasets, tile, tms, png_snapshot, pytestconfig
):
    """Test pipeline with polygons style rendering."""
    ds = global_datasets
    query_params = create_query_params(
        tile, tms, style="polygons", colorscalerange=(-0.5, 0.5)
    )
    with config.set(rectilinear_check_min_size=0):
        result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    is_global = ds.attrs["name"] == "reduced_gaussian_n320"
    assert_render_matches_snapshot(
        result,
        png_snapshot,
        skip_transparency_check=not is_global,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ds", [GLOBAL_6KM.create(), GLOBAL_6KM_360.create()])
@pytest.mark.parametrize(
    "tile",
    [
        Tile(x=0, y=1, z=2),
        Tile(x=1, y=1, z=2),
        Tile(x=0, y=2, z=2),
        Tile(x=0, y=3, z=3),
        Tile(x=0, y=6, z=4),
        Tile(x=0, y=788, z=11),
    ],
)
async def test_global_6km_regression(ds, tile, png_snapshot, pytestconfig):
    # GLOBAL_6KM carries R/G/B bands; colormap variants must pick one.
    query_params = create_query_params(tile, WEBMERC_TMS)
    query_params.selectors = {"band": "B"}
    query_params.width = 512
    query_params.height = 512
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot)


async def test_pipeline_bad_bbox(global_datasets, png_snapshot, pytestconfig):
    """Test pipeline with various tiles using their native TMS CRS."""
    ds = global_datasets
    query = QueryParams(
        variables=["foo"],
        crs=OutputCRS(CRS.from_user_input(3857)),
        # This bbox will transform to west=179.999CXXX, east=-157.XXX
        bbox=OutputBBox(
            BBox(
                west=-20037508.3428,
                south=7514065.628550399,
                east=-17532819.799950078,
                north=10018754.17140032,
            )
        ),
        selectors={},
        style="raster",
        width=256,
        height=256,
        variant="viridis",
        colorscalerange=None,
        format=ImageFormat.PNG,
    )
    result = await pipeline(ds, query)
    assert_render_matches_snapshot(
        result,
        png_snapshot,
        # we have small rasterization differences in CI
        perceptual_threshold=0.99
        if ds.attrs["name"] == "reduced_gaussian_n320"
        else None,
    )


@pytest.mark.asyncio
async def test_high_zoom_tile_global_dataset(global_datasets, png_snapshot, pytestconfig):
    ds = global_datasets
    tms = WEBMERC_TMS
    tile = morecantile.Tile(x=524288 + 2916, y=262144, z=20)
    query_params = create_query_params(tile, tms, colorscalerange=(-1, 1))
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot)


async def test_projected_coordinate_data(
    projected_dataset_and_tile, png_snapshot, pytestconfig
):
    ds, tile, tms = projected_dataset_and_tile
    query_params = create_query_params(tile, tms)
    with config.set(rectilinear_check_min_size=0):
        result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, dataset_bbox=ds.attrs["bbox"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(CURVILINEAR_TILES))
async def test_curvilinear_data(tile, tms, png_snapshot, pytestconfig):
    ds = CURVILINEAR.create()
    query_params = create_query_params(tile, tms)
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot, tile=tile, tms=tms)

    transposed = ds.assign_coords(lat=ds.lat.transpose(), lon=ds.lon.transpose())
    with config.set(transform_chunk_size=ds.foo.shape[-1] + 10):
        transposed_result = await pipeline(transposed, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)

    # Can't use a snapshot twice in a test sadly
    result.seek(0)
    transposed_result.seek(0)
    _, _ = compare_image_buffers_with_debug(
        result,  # Expected (original)
        transposed_result,  # Actual (transposed)
        test_name=f"test_curvilinear_data_transposed_vs_original[{tile.z}/{tile.x}/{tile.y}]",
        tile_info=(tile, tms),
        debug_visual=pytestconfig.getoption("--debug-visual"),
        debug_visual_save=pytestconfig.getoption("--debug-visual-save"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(GEOSTATIONARY_TILES))
async def test_geostationary_data(tile, tms, png_snapshot, pytestconfig):
    ds = GEOSTATIONARY.create()
    query_params = create_query_params(tile, tms, colorscalerange=(-1.0, 1.0))
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    # Full-disk geostationary coverage leaves off-disk corners transparent
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, skip_transparency_check=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(GEOSTATIONARY_TILES))
async def test_geostationary_quadmesh_coords_finite(tile, tms, monkeypatch):
    # datashader casts NaN vertices to int, so each off-disk quad scans a
    # canvas-wide bounding box: 5-10x slower renders near the limb.
    seen = []
    original = dsh.Canvas.quadmesh

    def spy(self, source, x=None, y=None, agg=None):
        seen.append((np.asarray(source[x]), np.asarray(source[y])))
        return original(self, source, x=x, y=y, agg=agg)

    monkeypatch.setattr(dsh.Canvas, "quadmesh", spy)
    ds = GEOSTATIONARY.create()
    await pipeline(ds, create_query_params(tile, tms, colorscalerange=(-1.0, 1.0)))
    for xs, ys in seen:
        assert np.isfinite(xs).all() and np.isfinite(ys).all()


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(GEOSTATIONARY_TILES))
async def test_geostationary_metres_matches_radians(tile, tms, pytestconfig):
    # x/y stored in projection metres must take the Geostationary off-disk path too.
    ds = GEOSTATIONARY.create()
    h = ds.goes_imager_projection.attrs["perspective_point_height"]
    metres = ds.assign_coords(
        x=(ds.x * h).assign_attrs(ds.x.attrs, units="m"),
        y=(ds.y * h).assign_attrs(ds.y.attrs, units="m"),
    )
    metres.attrs["_xpublish_id"] = "geostationary-metres"
    assert isinstance(guess_grid_system(metres, "foo"), Geostationary)
    query_params = create_query_params(tile, tms, colorscalerange=(-1.0, 1.0))
    expected = await pipeline(ds, query_params)
    actual = await pipeline(metres, query_params)
    assert compare_image_buffers_with_debug(
        expected,
        actual,
        test_name=f"test_geostationary_metres_matches_radians[{tile.z}/{tile.x}/{tile.y}]",
        tile_info=(tile, tms),
        debug_visual=pytestconfig.getoption("--debug-visual"),
        debug_visual_save=pytestconfig.getoption("--debug-visual-save"),
    )[0]


def test_geostationary_height_from_crs():
    # Metre coords with only crs_wkt on the grid mapping: height comes from the CRS.
    ds = GEOSTATIONARY.create()
    h = ds.goes_imager_projection.attrs["perspective_point_height"]
    wkt = CRS.from_cf(ds.goes_imager_projection.attrs).to_wkt()
    metres = ds.assign_coords(
        x=(ds.x * h).assign_attrs(ds.x.attrs, units="m"),
        y=(ds.y * h).assign_attrs(ds.y.attrs, units="m"),
    )
    metres.goes_imager_projection.attrs = {
        "grid_mapping_name": "geostationary",
        "crs_wkt": wkt,
    }
    metres.attrs["_xpublish_id"] = "geostationary-metres-wkt"
    grid = guess_grid_system(metres, "foo")
    assert isinstance(grid, Geostationary)
    assert grid.height == h


def _offdisk_coords(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-1, 1, (2, 40, 30))
    x[rng.uniform(size=x.shape) < 0.3] = np.nan
    y[rng.uniform(size=y.shape) < 0.1] = np.inf
    x[5], y[:, 7], x[:3, :] = np.nan, -np.inf, np.nan  # fully off-disk row/col/edge
    return x, y


async def test_fill_nonfinite_nearest_concurrent_in_executor():
    # numbagg's workqueue guard keys on "ThreadPoolExecutor" thread names, so it
    # went parallel in the "xpublish-tiles-pool" threads and numba aborted.
    x, y = _offdisk_coords(0)
    await asyncio.gather(
        *(
            async_run(fill_nonfinite_nearest, x, y)
            for _ in range(4 * THREAD_POOL_NUM_THREADS)
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("time_index", [0, 2])
async def test_features_data(
    features_dataset_and_tile, time_index, png_snapshot, pytestconfig
):
    ds, tile, tms = features_dataset_and_tile
    ds = ds.isel(time=[time_index])
    query = create_query_params(tile, tms, style="polygons", colorscalerange=(10, 62))
    result = await pipeline(ds, query)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, skip_transparency_check=True
    )


@pytest.mark.asyncio
async def test_features_points_data(
    features_points_dataset_and_tile, png_snapshot, pytestconfig
):
    ds, tile, tms = features_points_dataset_and_tile
    ds = ds.isel(time=[0])
    query = create_query_params(tile, tms, style="points", colorscalerange=(10, 62))
    result = await pipeline(ds, query)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, skip_transparency_check=True
    )


@pytest.mark.asyncio
async def test_radar_data(radar_dataset_and_tile, png_snapshot, pytestconfig):
    ds, tile, tms = radar_dataset_and_tile
    query_params = create_query_params(tile, tms)
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    # Radar polar data has transparent corners (circular coverage)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, skip_transparency_check=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tile",
    [
        Tile(x=16, y=23, z=6),
        Tile(x=17, y=23, z=6),
        Tile(x=14, y=23, z=6),
        Tile(x=3, y=5, z=4),
        Tile(x=3, y=7, z=4),
        # edge-case where there is not data in the tile but the bbox overlaps
        Tile(x=4, y=7, z=4),
    ],
)
async def test_curvilinear_polygons(tile, png_snapshot, pytestconfig):
    ds = CURVILINEAR.create()
    query_params = create_query_params(tile, WEBMERC_TMS, style="polygons")
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=WEBMERC_TMS, skip_transparency_check=True
    )


@pytest.fixture(scope="module")
def n320_dataset():
    return REDGAUSS_N320.create()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tile,colorscalerange",
    [
        # Near-polar tiles where the N320 reduced Gaussian grid has sparse
        # longitudinal coverage, so individual triangles are large enough
        # to be clearly visible in the rendered output.
        (Tile(x=0, y=0, z=5), (-0.5, 0.5)),
        (Tile(x=32, y=8, z=6), (0.6, 0.8)),
    ],
)
async def test_n320_polygons_triangles_visible(
    n320_dataset, tile, colorscalerange, png_snapshot, pytestconfig
):
    query_params = create_query_params(
        tile, WEBMERC_TMS, style="polygons", colorscalerange=colorscalerange
    )
    result = await pipeline(n320_dataset, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot, tile=tile, tms=WEBMERC_TMS)


@pytest.mark.parametrize("tile,tms", as_pytestparams(PARA_TILES))
async def test_categorical_data(tile, tms, png_snapshot, pytestconfig):
    ds = PARA.create().squeeze("time")
    query_params = create_query_params(tile, tms)
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, dataset_bbox=ds.attrs["bbox"]
    )


async def test_categorical_data_with_custom_colormap(png_snapshot, pytestconfig):
    """Test categorical data with custom colormap renders correctly."""
    ds = PARA.create().squeeze("time")

    # PARA has 10 categories (flag_values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    # Create a custom colormap with 10 distinct colors
    custom_colormap = {
        "0": "#ff0000",  # red
        "1": "#00ff00",  # green
        "2": "#0000ff",  # blue
        "3": "#ffff00",  # yellow
        "4": "#ff00ff",  # magenta
        "5": "#00ffff",  # cyan
        "6": "#800000",  # maroon
        "7": "#008000",  # dark green
        "8": "#000080",  # navy
        "9": "#808080",  # gray
    }

    tile = PARA_TILES[0].tile
    tms = PARA_TILES[0].tms
    query_params = create_query_params(
        tile, tms, style="raster", variant="custom", colormap=custom_colormap
    )
    result = await pipeline(ds, query_params)

    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, dataset_bbox=ds.attrs["bbox"]
    )


@pytest.mark.asyncio
async def test_categorical_out_of_range_values_are_transparent(pytestconfig):
    """Test that categorical values outside flag_values render as transparent with custom colormap."""
    ds = PARA.create().squeeze("time")

    # PARA has 10 categories (flag_values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    # Create a custom colormap with only the valid flag_values
    custom_colormap = {
        "0": "#ff0000",
        "1": "#00ff00",
        "2": "#0000ff",
        "3": "#ffff00",
        "4": "#ff00ff",
        "5": "#00ffff",
        "6": "#800000",
        "7": "#008000",
        "8": "#000080",
        "9": "#808080",
    }

    # Use the Belém tile (capital area) which should have good data coverage
    tile, tms = Tile(x=22, y=31, z=6), WEBMERC_TMS
    query_params = create_query_params(
        tile, tms, style="raster", variant="custom", colormap=custom_colormap
    )

    # Render unmodified data and get baseline transparency
    unmodified_result = await pipeline(ds, query_params)
    baseline_transparent_percent = check_transparent_pixels(unmodified_result.getvalue())

    # Replace all values > 2 with 99 (out of range)
    ds_modified = ds.compute()
    ds_modified["foo"].values[ds_modified["foo"].values > 2] = 99

    # Render modified data
    modified_result = await pipeline(ds_modified, query_params)
    modified_transparent_percent = check_transparent_pixels(modified_result.getvalue())

    # Assert that modified data has more transparent pixels than unmodified
    assert modified_transparent_percent > baseline_transparent_percent, (
        f"Expected transparency to increase with out-of-range values. "
        f"Baseline: {baseline_transparent_percent:.1f}%, Modified: {modified_transparent_percent:.1f}%"
    )

    if pytestconfig.getoption("--visualize"):
        visualize_tile(modified_result, tile)


@pytest.mark.asyncio
@pytest.mark.parametrize("style", ["raster", "polygons"])
@pytest.mark.parametrize(
    "abovemaxcolor,belowmincolor",
    [
        pytest.param("transparent", "transparent", id="transparent"),
        pytest.param("#ff0000", "#0000ff", id="red_blue"),
        pytest.param("extend", "extend", id="extend"),
    ],
)
async def test_continuous_data_with_range_colors(
    abovemaxcolor, belowmincolor, style, png_snapshot, pytestconfig
):
    """Test continuous data with abovemaxcolor/belowmincolor parameters.

    Note: This test verifies that the abovemaxcolor/belowmincolor parameters
    are passed through the pipeline correctly. The IFS dataset has data in
    the range [-0.92, 0.92], and we set colorscalerange=(-0.5, 0.5) so that
    ~25% of values are above max and ~25% are below min.
    """
    ds = IFS.create().isel(time=0, step=0)

    tile, tms = Tile(x=2, y=1, z=2), WGS84_TMS
    query_params = create_query_params(
        tile,
        tms,
        style=style,
        colorscalerange=(-0.5, 0.5),
        abovemaxcolor=abovemaxcolor,
        belowmincolor=belowmincolor,
    )
    result = await pipeline(ds, query_params)

    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result,
        png_snapshot,
        tile=tile,
        tms=tms,
        skip_transparency_check=(
            abovemaxcolor == "transparent" or belowmincolor == "transparent"
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(GLOBAL_NANS.tiles))
async def test_global_nans_data(tile, tms, png_snapshot, pytestconfig):
    """Test pipeline with global dataset containing diagonal NaN patterns."""
    ds = GLOBAL_NANS.create()
    query_params = create_query_params(tile, tms)
    with config.set(rectilinear_check_min_size=0):
        result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)

    # Skip transparency validation for NaN data - just check the snapshot directly
    assert isinstance(result, io.BytesIO)
    result.seek(0)
    content = result.read()
    assert len(content) > 0
    assert content == png_snapshot


def test_apply_query_errors():
    ds = FORECAST.copy(deep=True)
    ds["foo2"] = ds["sst"] * 2

    with pytest.raises(VariableNotFoundError):
        apply_query(ds, variables=["foooooooo"], selectors={})
    with pytest.raises(IndexingError):
        apply_query(ds, variables=["sst"], selectors={"L": 123123123})

    hrrr = HRRR.create()

    with pytest.raises(IndexingError, match="Invalid selection method 'invalid'"):
        apply_query(
            hrrr, variables=["foo"], selectors={"time": "invalid::2018-01-01T01:00"}
        )

    with pytest.raises(IndexingError, match="Invalid selection method 'badmethod'"):
        apply_query(
            hrrr, variables=["foo"], selectors={"time": "badmethod::2018-01-01T01:00"}
        )


def test_apply_query_selectors():
    ds = FORECAST.copy(deep=True)
    ds["foo2"] = ds["sst"] * 2

    result = apply_query(ds, variables=["sst"], selectors={})
    assert result["sst"].da.dims == ("Y", "X")
    assert len(result) == 1

    result = apply_query(ds, variables=["sst", "foo2"], selectors={})
    assert len(result) == 2
    assert result["sst"].grid.equals(result["foo2"].grid)

    result = apply_query(
        ds,
        variables=["sst"],
        selectors={"L": 0, "S": "1960-02-01 00:00:00"},
    )
    assert_equal(
        result["sst"].da,
        FORECAST.sst.sel(L=0, S="1960-02-01 00:00:00").isel(M=-1, S=-1),
    )

    curvilinear_ds = CURVILINEAR.create()
    result = apply_query(curvilinear_ds, variables=["foo"], selectors={})
    assert_equal(result["foo"].da, curvilinear_ds.foo.sel(s_rho=0, method="nearest"))

    hrrr = HRRR.create()
    hrrr.time.attrs = {"standard_name": "time"}
    result = apply_query(hrrr, variables=["foo"], selectors={"time": "2018-01-01"})
    expected = hrrr.foo.isel(time=0, step=-1)
    assert_equal(result["foo"].da, expected)

    # second time coordinate with same CF-compliant attrs
    hrrr.coords["time2"] = hrrr.time.copy()
    result = apply_query(hrrr, variables=["foo"], selectors={"time": "2018-01-01"})
    assert_equal(result["foo"].da, expected.assign_coords(time2=hrrr.time.data.item()))

    # out of order Z coordinates
    ds = ds.isel(M=[1, 0, 2])
    ds["M"].attrs["axis"] = "Z"
    ds.attrs["_xpublish_id"] = "foo"
    with pytest.raises(MissingParameterError):
        apply_query(ds, variables=["sst"], selectors={})


@pytest.mark.parametrize(
    "selector",
    ["1 hours", "1h", "3600000000000 nanoseconds", "PT1H", "PT60M", "P0DT1H"],
)
def test_apply_query_timedelta_selector_formats(selector):
    """Pandas-style and ISO 8601 durations both select along a timedelta dim."""
    hrrr = HRRR.create()
    actual = apply_query(hrrr, variables=["foo"], selectors={"step": selector})
    xr.testing.assert_equal(actual["foo"].da, hrrr.foo.sel(step="1h").isel(time=-1))


def test_apply_query_timedelta_selector_iso_long_components():
    """pandas' own ISO parser rejects >2-digit components; ours must not."""
    step = pd.to_timedelta(np.arange(0, 15 * 24 + 1, 3), unit="h")
    hrrr = HRRR.create().reindex(step=step)
    actual = apply_query(hrrr, variables=["foo"], selectors={"step": "PT354H"})
    xr.testing.assert_equal(actual["foo"].da, hrrr.foo.sel(step="354h").isel(time=-1))


def test_apply_query_timedelta_selector_errors():
    step = pd.to_timedelta(np.arange(0, 15 * 24 + 1, 3), unit="h")
    hrrr = HRRR.create().reindex(step=step)

    # Off-grid value: the message names the nearest label and the spacing.
    with pytest.raises(IndexingError) as excinfo:
        apply_query(hrrr, variables=["foo"], selectors={"step": "353 hours"})
    message = str(excinfo.value)
    assert "P14DT18H" in message
    assert "PT3H" in message
    assert "nearest::353 hours" in message

    # Unparsable values raise IndexingError (a 422), not a bare ValueError.
    for value in ["garbage", ""]:
        with pytest.raises(IndexingError, match="as a duration"):
            apply_query(hrrr, variables=["foo"], selectors={"step": value})


def test_apply_query_integral_float_selector_on_int_coord():
    """Clients that echo a JSON number as ``1995.0`` still select an int coordinate."""
    ds = xr.Dataset(
        {"v": (("year", "lat", "lon"), np.arange(70.0).reshape(7, 2, 5))},
        coords={
            "year": ("year", np.arange(1990, 2021, 5, dtype="int32")),
            "lat": ("lat", [0.0, 1.0], {"axis": "Y", "standard_name": "latitude"}),
            "lon": ("lon", np.arange(5.0), {"axis": "X", "standard_name": "longitude"}),
        },
    )
    actual = apply_query(ds, variables=["v"], selectors={"year": "1995.0"})
    xr.testing.assert_equal(actual["v"].da, ds.v.sel(year=1995))

    with pytest.raises(IndexingError, match=r"could not interpret '1995\.5'"):
        apply_query(ds, variables=["v"], selectors={"year": "1995.5"})

    with pytest.raises(IndexingError, match=r"could not interpret 'abc'"):
        apply_query(ds, variables=["v"], selectors={"year": "abc"})


def test_apply_query_selectors_method_nearest():
    hrrr = HRRR.create().reindex(
        time=pd.date_range("2018-01-01", "2018-01-02", freq="6h")
    )
    actual = apply_query(
        hrrr,
        variables=["foo"],
        selectors={
            "time": "nearest::2018-01-01T01:15",
        },
    )
    expected = hrrr.sel(time="2018-01-01T01:15", method="nearest").isel(step=-1)
    xr.testing.assert_equal(actual["foo"].da, expected["foo"])

    # Test with multiple selectors (using existing step dimension)
    actual_multi = apply_query(
        hrrr,
        variables=["foo"],
        selectors={
            "time": "nearest::2018-01-01T01:15",
            "step": "nearest::45min",
        },
    )
    expected_multi = hrrr.sel(time="2018-01-01T01:15", method="nearest").sel(
        step="45min", method="nearest"
    )
    xr.testing.assert_equal(actual_multi["foo"].da, expected_multi["foo"])

    # Test ffill
    target_time = "2018-01-01T04:00"  # Between first two timestamps
    actual_ffill = apply_query(
        hrrr, variables=["foo"], selectors={"time": f"ffill::{target_time}"}
    )
    expected_ffill = hrrr.sel(time=target_time, method="ffill").isel(step=-1)
    xr.testing.assert_equal(actual_ffill["foo"].da, expected_ffill["foo"])

    # Test bfill
    actual_bfill = apply_query(
        hrrr, variables=["foo"], selectors={"time": f"bfill::{target_time}"}
    )
    expected_bfill = hrrr.sel(time=target_time, method="bfill").isel(step=-1)
    xr.testing.assert_equal(actual_bfill["foo"].da, expected_bfill["foo"])

    # Test backfill (alias for bfill)
    actual_backfill = apply_query(
        hrrr, variables=["foo"], selectors={"time": f"backfill::{target_time}"}
    )
    expected_backfill = hrrr.sel(time=target_time, method="backfill").isel(step=-1)
    xr.testing.assert_equal(actual_backfill["foo"].da, expected_backfill["foo"])

    target_time = "2018-01-01T04:00"
    actual = apply_query(
        hrrr, variables=["foo"], selectors={"time": f"pad::{target_time}"}
    )
    expected = hrrr.sel(time=target_time, method="pad").isel(step=-1)
    xr.testing.assert_equal(actual["foo"].da, expected["foo"])


@pytest.mark.parametrize(
    "selector, expected_index",
    [
        ("1921-02-15T00:00:00", 1),
        ("nearest::1921-02-16T12:00:00", 1),  # UI steps P1M from interval[0]
        ("ffill::1921-03-01T00:00:00", 1),
    ],
)
def test_apply_query_cftime_selectors(selector, expected_index):
    """A non-standard calendar decodes to cftime; selectors parse to that class."""
    starts = xr.date_range(
        "1921-01-01", periods=4, freq="MS", calendar="julian", use_cftime=True
    )
    time = [a + (b - a) / 2 for a, b in pairwise(starts)]
    hrrr = HRRR.create().isel(time=[0] * 3).assign_coords(time=time)
    actual = apply_query(hrrr, variables=["foo"], selectors={"time": selector})
    expected = hrrr.isel(time=expected_index, step=-1)
    xr.testing.assert_equal(actual["foo"].da, expected["foo"])


def test_apply_query_selectors_exact():
    """Test exact selection method (explicit and implicit)"""
    hrrr = HRRR.create().reindex(
        time=pd.date_range("2018-01-01", "2018-01-02", freq="6h")
    )

    # Implicit exact (no method prefix)
    actual_implicit = apply_query(
        hrrr, variables=["foo"], selectors={"time": "2018-01-01T00:00"}
    )
    expected = hrrr.sel(time="2018-01-01T00:00").isel(step=-1)
    xr.testing.assert_equal(actual_implicit["foo"].da, expected["foo"])

    # Explicit exact
    actual_explicit = apply_query(
        hrrr, variables=["foo"], selectors={"time": "exact::2018-01-01T00:00"}
    )
    xr.testing.assert_equal(actual_explicit["foo"].da, expected["foo"])


def test_apply_query_with_string_selectors():
    ds = xr.Dataset(
        data_vars={
            "foo": (
                ("band", "band2", "offset", "x", "y"),
                np.arange(3240).reshape(3, 3, 3, 30, 4),
            )
        },
        coords={
            "x": (["x"], np.arange(30), {"axis": "X", "standard_name": "longitude"}),
            "y": (["y"], np.arange(4), {"axis": "Y", "standard_name": "latitude"}),
            "offset": (
                ["offset"],
                np.array(
                    [
                        np.timedelta64(i, "ns")
                        for i in [0, 3_600_000_000_000, 3_600_000_000_000 * 2]
                    ]
                ),
                {"standard_name": "offset"},
            ),
            "band": (["band"], [1, 2, 3], {"standard_name": "wavelength"}),
            "band2": (["band2"], ["1", "2", "3"], {"standard_name": "wavelength"}),
        },
    )

    selectors = {"band": "1", "band2": 2, "offset": "1 hours"}
    result = apply_query(ds, variables=["foo"], selectors=selectors)
    assert_equal(result["foo"].da, ds.foo.sel(band=1, band2="2", offset="1 hours"))


@pytest.mark.parametrize(
    "dim, selector, expected",
    [
        # each end is an instant, not a whole day
        ("time", "2013-01-01/2013-01-02", slice("2013-01-01T00:00", "2013-01-02T00:00")),
        ("time", "../2013-01-01T12:00:00", slice(None, "2013-01-01T12:00:00")),
        ("time", "2014-12-31T06:00:00/..", slice("2014-12-31T06:00:00", None)),
        ("time", "../..", slice(None, None)),
        # latitudes run north to south; the range is still given low/high
        ("lat", "30/40", slice(40, 30)),
    ],
)
def test_apply_query_range_selector(air_dataset, dim, selector, expected):
    (validated,) = apply_query(
        air_dataset, variables=["air"], selectors={dim: selector}, allow_ranges=True
    ).values()
    selected = air_dataset.air.sel({dim: expected})
    if dim != "time":
        selected = selected.isel(time=-1)
    assert_equal(validated.da, selected)


@pytest.mark.parametrize(
    "selectors, kwargs, dims",
    [
        pytest.param(
            {"time": "2013-01-01/2013-01-02"},
            {"allow_ranges": True},
            {"time", "lat", "lon"},
            id="ranged-dim-kept",
        ),
        pytest.param(
            {}, {"squeeze": False}, {"level", "time", "lat", "lon"}, id="no-squeeze"
        ),
    ],
)
def test_apply_query_squeeze(air_dataset, selectors, kwargs, dims):
    ds = air_dataset.expand_dims(level=[1000.0, 850.0])
    (validated,) = apply_query(
        ds, variables=["air"], selectors=selectors, **kwargs
    ).values()
    assert set(validated.da.dims) == dims


@pytest.mark.parametrize(
    "selector, kwargs, match",
    [
        ("2013-01-01/2013-01-02", {}, "not supported"),
        ("nearest::2013-01-01/2013-01-02", {"allow_ranges": True}, "method"),
        ("2020-01-01/2021-01-01", {"allow_ranges": True}, "No values"),
        ("2013-01-01/2013-01-02/2013-01-03", {"allow_ranges": True}, "start/end"),
    ],
)
def test_apply_query_range_selector_errors(air_dataset, selector, kwargs, match):
    with pytest.raises(IndexingError, match=match):
        apply_query(
            air_dataset, variables=["air"], selectors={"time": selector}, **kwargs
        )


def test_apply_query_string_label_with_slash():
    ds = xr.Dataset(
        {"foo": (("model", "x", "y"), np.zeros((2, 3, 4)))},
        coords={
            "model": ["ecmwf/ifs", "noaa/gfs"],
            "x": ("x", np.arange(3), {"axis": "X", "standard_name": "longitude"}),
            "y": ("y", np.arange(4), {"axis": "Y", "standard_name": "latitude"}),
        },
    )
    (validated,) = apply_query(
        ds, variables=["foo"], selectors={"model": "noaa/gfs"}, allow_ranges=True
    ).values()
    assert validated.da.model.item() == "noaa/gfs"


def test_datashader_nearest_regridding():
    ds = xr.Dataset(
        {"foo": (("x", "y"), np.arange(120).reshape(30, 4))},
        coords={"x": np.arange(30), "y": np.arange(4)},
    ).drop_indexes(("x", "y"))
    res = nearest_on_uniform_grid_quadmesh(ds.foo, "x", "y")
    assert_equal(ds.foo, res.astype(ds.foo.dtype).transpose(*ds.foo.dims))


@pytest.mark.parametrize("data_type", ["discrete", "continuous"])
@pytest.mark.parametrize("size", [1, 2, 4, 8])
@pytest.mark.parametrize("kind", ["u", "i", "f"])
async def test_datashader_casting(data_type, size, kind, pytestconfig):
    """
    For all dtypes, we render a bbox that will contain NaNs.
    Ensure that output is identical to that of rendering a float64 input.
    """
    if kind == "f" and size == 1:
        pytest.skip()
    if data_type == "discrete":
        attrs = {
            "flag_values": [0, 1, 2, 3],
            "flag_meanings": "a b c d",
        }
    else:
        attrs = {"valid_min": 0, "valid_max": 3}
    ds = xr.Dataset(
        {
            "foo": (
                ("x", "y"),
                np.array([[1, 2, 3], [0, 1, 2]], dtype=f"{kind}{size}"),
                attrs,
            )
        },
        coords={
            "x": ("x", [1, 2], {"standard_name": "longitude"}),
            "y": ("y", [1, 2, 3], {"standard_name": "latitude"}),
        },
    )
    query = QueryParams(
        variables=["foo"],
        crs=OutputCRS(CRS.from_user_input(4326)),
        bbox=OutputBBox(BBox(west=-5, east=5, south=-5, north=5)),
        selectors={},
        style="raster",
        width=256,
        height=256,
        variant="viridis",
        colorscalerange=None,
        format=ImageFormat.PNG,
    )
    actual = await pipeline(ds, query)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(actual, morecantile.Tile(0, 0, 0))
    expected = await pipeline(ds.astype(np.float64), query)
    assert compare_image_buffers(expected, actual)


async def test_bad_latitude_coordinates(png_snapshot, pytestconfig):
    """
    Regression test for https://github.com/holoviz/datashader/issues/1431
    IMPORTANT: This only fails on linux with datshader < 0.18.2
    """
    lon = -179.875 + 0.25 * np.arange(1440)
    lat = 89.875 - 0.25 * np.arange(720)
    ds = xr.DataArray(
        np.ones(shape=(720, 1440), dtype="f4"),
        dims=("lat", "lon"),
        coords={
            "lon": ("lon", lon, {"standard_name": "longitude"}),
            "lat": ("lat", lat, {"standard_name": "latitude"}),
        },
        attrs={"valid_min": 0, "valid_max": 2},
        name="foo",
    ).to_dataset()
    tile = morecantile.Tile(x=8, y=8, z=4)
    query = create_query_params(tms=WEBMERC_TMS, tile=tile)
    render = await pipeline(ds, query)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(render, tile)
    assert_render_matches_snapshot(render, png_snapshot)


async def test_transparent_tile_no_coverage(pytestconfig):
    """Test that a fully transparent PNG is returned when there's no bbox coverage."""
    # Create dataset bounded between lon=0 to 90, lat=0 to 90
    lon = np.linspace(0, 90, 91)
    lat = np.linspace(0, 90, 91)
    ds = xr.DataArray(
        np.ones(shape=(91, 91), dtype="f4"),
        dims=("lat", "lon"),
        coords={
            "lon": ("lon", lon, {"standard_name": "longitude"}),
            "lat": ("lat", lat, {"standard_name": "latitude"}),
        },
        attrs={"valid_min": 0, "valid_max": 1},
        name="foo",
    ).to_dataset()

    # Request a tile in bbox (-180 to -10, -80 to -70) - no overlap with dataset
    query = QueryParams(
        variables=["foo"],
        crs=OutputCRS(CRS.from_user_input(4326)),
        bbox=OutputBBox(BBox(west=-180, south=-80, east=-10, north=-70)),
        selectors={},
        style="raster",
        width=256,
        height=256,
        variant="viridis",
        colorscalerange=None,
        format=ImageFormat.PNG,
    )

    result = await pipeline(ds, query)

    # Verify the tile is fully transparent
    result.seek(0)
    img = Image.open(result)
    img = img.convert("RGBA")

    # Check that all pixels are fully transparent (alpha = 0)
    alpha_channel = np.array(img)[:, :, 3]
    assert np.all(alpha_channel == 0), "All pixels should be fully transparent"

    # Also check image dimensions
    assert img.size == (256, 256), "Image should have correct dimensions"


@pytest.mark.asyncio
@pytest.mark.parametrize("tile,tms", as_pytestparams(HRRR.tiles))
async def test_hrrr_multiple_vs_hrrr_rendering(tile, tms, pytestconfig):
    """Test that HRRR_MULTIPLE renders identically to HRRR for the same tiles."""
    from xpublish_tiles.testing.datasets import HRRR_MULTIPLE

    # Create both datasets
    hrrr_ds = HRRR.create()
    hrrr_multiple_ds = HRRR_MULTIPLE.create()

    # Create query params for the tile
    query_params = create_query_params(tile, tms)

    # Render both datasets with the same parameters
    hrrr_result = await pipeline(hrrr_ds, query_params)
    hrrr_multiple_result = await pipeline(hrrr_multiple_ds, query_params)

    if pytestconfig.getoption("--visualize"):
        visualize_tile(hrrr_result, tile)
        visualize_tile(hrrr_multiple_result, tile)

    # Compare the rendered images
    images_similar, _ = compare_image_buffers_with_debug(
        hrrr_result,
        hrrr_multiple_result,
        test_name="hrrr_multiple",
        tile_info=(tile, tms),
        debug_visual=pytestconfig.getoption("--debug-visual", default=False),
        debug_visual_save=pytestconfig.getoption("--debug-visual-save", default=False),
        mode="perceptual",
        perceptual_threshold=0.99,
    )
    assert images_similar, (
        f"HRRR_MULTIPLE should render identically to HRRR for tile {tile} "
        f"but images differ"
    )


@pytest.mark.asyncio
async def test_async_load_timeout():
    """Test that async load timeout raises AsyncLoadTimeoutError."""
    import asyncio
    from unittest.mock import patch

    ds = GLOBAL_6KM.create()
    tile = Tile(x=0, y=0, z=1)
    tms = morecantile.tms.get("WebMercatorQuad")
    query_params = create_query_params(tile, tms)
    query_params.selectors = {"band": "B"}

    original_load_async = xr.Dataset.load_async

    async def slow_load_async(self, **kwargs):
        await asyncio.sleep(2)
        return await original_load_async(self, **kwargs)

    with (
        config.set(async_load_timeout_per_tile=0.5),
        patch.object(xr.Dataset, "load_async", slow_load_async),
    ):
        with pytest.raises(AsyncLoadTimeoutError, match=r"timed out after 0\.5s"):
            await pipeline(ds, query_params)


@pytest.mark.asyncio
@pytest.mark.parametrize("ds", [TRIPOLE_ANTIMERIDIAN.create()])
@pytest.mark.parametrize(
    "tile",
    [Tile(x=0, y=0, z=2), Tile(x=0, y=1, z=2), Tile(x=0, y=0, z=1), Tile(z=3, y=2, x=1)],
)
async def test_tripole(ds, tile, png_snapshot, pytestconfig):
    tms = WEBMERC_TMS
    query_params = create_query_params(tile, tms)
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    # this dataset does not have global coverage, so we must skip the transparency check
    assert_render_matches_snapshot(result, png_snapshot, skip_transparency_check=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tile",
    [
        pytest.param(Tile(x=0, y=0, z=0), id="0/0/0"),  # full image
        pytest.param(Tile(x=3, y=0, z=2), id="2/0/3"),  # antimeridian, north
        pytest.param(Tile(x=1, y=2, z=2), id="2/2/1"),  # no overlap
        pytest.param(Tile(x=7, y=7, z=4), id="4/7/7"),  # no overlap
        pytest.param(Tile(x=8, y=12, z=5), id="5/8/12"),  # artifacts?
        pytest.param(Tile(x=7, y=12, z=5), id="5/7/12"),  # artifacts?
        # Antimeridian coverage (WebMercator wraps at 180°; x=0 and x=2^z-1 at the seam).
        pytest.param(Tile(x=0, y=15, z=5), id="5/0/15"),  # west side of antimeridian
        pytest.param(Tile(x=31, y=15, z=5), id="5/31/15"),  # east side of antimeridian
        pytest.param(
            Tile(x=148, y=134, z=9), id="9/134/148"
        ),  # fully zoomed in, one pixel
    ],
)
async def test_healpix_tile(tile, png_snapshot, pytestconfig):
    """Test rendering a global healpix dataset tile."""
    ds = GLOBAL_HEALPIX_L3.create().compute()
    query_params = create_query_params(tile, WEBMERC_TMS, style="polygons")
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    # Pole-touching Healpix cells project to y≈∞ in Mercator, leaving a
    # handful of sliver pixels (<0.01%) uncovered at the tile's top edge.
    # Only tiles abutting the top of the map (y=0) are affected.
    assert_render_matches_snapshot(
        result, png_snapshot, skip_transparency_check=tile.y == 0
    )


CUBE_TILE_PARAMS = [pytest.param(t, id=i) for t, i in HEALPIX_CUBE_TILES]


@pytest.mark.asyncio
@pytest.mark.parametrize("tile", CUBE_TILE_PARAMS)
async def test_healpix_cube_tile(tile, png_snapshot, pytestconfig):
    ds = GLOBAL_HEALPIX_CUBE_L5.create()
    query_params = create_query_params(tile, WEBMERC_TMS, style="polygons")
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    # same pole-sliver exemption as test_healpix_tile
    assert_render_matches_snapshot(
        result, png_snapshot, skip_transparency_check=tile.y == 0
    )


def _pixels(buf):
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGBA"))


@pytest.mark.asyncio
async def test_cube_time_selector():
    cube = GLOBAL_HEALPIX_CUBE_L3.create()
    query = create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, style="polygons")
    default = _pixels(await pipeline(cube, query))
    query.selectors = {"time": "2000-01-01"}
    first = _pixels(await pipeline(cube, query))
    assert not np.array_equal(first, default)


@pytest.mark.asyncio
async def test_cube_coarsened_matches_parent_mean():
    # L5 cube coarsened to L3 must render like a 1-D L3 grid of child means.
    cube = GLOBAL_HEALPIX_CUBE_L5.create()
    parent = _create_global_healpix(level=3, dtype=np.float64)
    child = _create_global_healpix(level=5, dtype=np.float64)["foo"].values
    parent["foo"].values[:] = child.reshape(-1, 16).mean(axis=1)
    parent["foo"].attrs.update(cube["foo"].attrs)
    # 16² px × stretch(z0) ≈ 1212 cells -> L3
    query = create_query_params(
        Tile(x=0, y=0, z=0), WEBMERC_TMS, style="polygons", size=16
    )
    with config.set({"max_pixel_factor": 1}):
        actual = _pixels(await pipeline(cube, query))
    expected = _pixels(await pipeline(parent, query))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.asyncio
async def test_cube_discrete_not_coarsened(monkeypatch):
    cube = GLOBAL_HEALPIX_CUBE_L5.create()
    cube["foo"] = (cube["foo"] > 0).astype(np.int8)
    cube["foo"].attrs.update(flag_values=[0, 1], flag_meanings="no yes")
    calls = []
    original = HealpixCube.select

    def spy(self, bbox, *, allow_coarsen=True, **kwargs):
        calls.append(allow_coarsen)
        return original(self, bbox, allow_coarsen=allow_coarsen, **kwargs)

    monkeypatch.setattr(HealpixCube, "select", spy)
    query = create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, style="polygons")
    await pipeline(cube, query)
    assert calls == [False]


@pytest.mark.asyncio
async def test_cube_budget_one_cell_per_pixel(monkeypatch):
    # z1 NW tile of L5 ≈ 3061 cells; 16² px × stretch 4.73 ≈ 1211 -> L4.
    # A 3×3-per-pixel budget (≈ 10.9k) would keep L5.
    cube = GLOBAL_HEALPIX_CUBE_L5.create()
    levels = []
    original = HealpixCube.select

    def spy(self, bbox, **kwargs):
        out = original(self, bbox, **kwargs)
        levels.extend(ix.level for ix in out)
        return out

    monkeypatch.setattr(HealpixCube, "select", spy)
    query = create_query_params(
        Tile(x=0, y=0, z=1), WEBMERC_TMS, style="polygons", size=16
    )
    assert config.get("max_pixel_factor") == 3
    await pipeline(cube, query)
    assert set(levels) == {4}


@pytest.mark.asyncio
async def test_cube_raster_rejected():
    cube = GLOBAL_HEALPIX_CUBE_L3.create()
    query = create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, style="raster")
    with pytest.raises(ValueError, match="only supports style='polygons'"):
        await pipeline(cube, query)


@pytest.mark.parametrize("face_chunk", [1, 12])
def test_cube_decompressed_size(face_chunk):
    cube = GLOBAL_HEALPIX_CUBE_L3.create()
    grid = guess_grid_system(cube, "foo")
    assert isinstance(grid, HealpixCube)
    (ix, *_) = grid.select(BBox(west=0, south=0, east=10, north=10), max_cells=10**9)
    da = cube["foo"].isel(time=0, face=ix.face, y=ix.y, x=ix.x)
    chunks = {"time": 1, "face": face_chunk, "y": 8, "x": 8}
    got = decompressed_size_bytes({grid.dim: [ix]}, da, grid, chunks=chunks)
    # one 8x8 y/x chunk of float64, times the face and time chunks it sits in
    assert got == face_chunk * 1 * 8 * 8 * 8


@pytest.mark.xfail(reason="HEALPix L1 polar base cell not covering tile at z=9")
@pytest.mark.asyncio
async def test_healpix_l1_polar_high_zoom(png_snapshot):
    """HEALPix L1 has only 48 global cells (~60° across). A high-zoom
    WebMercator tile sitting inside a polar base cell should still render the
    cell — the polygon must cover the tile even though pole vertices project
    to y≈∞ (clamped).

    Regression for fully-transparent Tile(1, 0, 9) at HEALPix L1.
    """
    ds = _create_global_healpix(level=1, dtype=np.float64)
    tile = Tile(x=1, y=0, z=9)
    query_params = create_query_params(tile, WEBMERC_TMS, style="polygons")
    result = await pipeline(ds, query_params)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
async def test_healpix_crs84_nonzero_lon_convention(png_snapshot):
    """HEALPix vertices come out in the 0–360° lon convention. The CRS84 target
    is geographic-but-not-exact-EPSG:4326, so pyproj preserves lon values
    as-is (no wrap). Without a general degree-geographic fastpath, every cell
    lands off a western-hemisphere canvas.

    Regression for fully-transparent Tile(1,1,2) at CRS84 / HEALPix L2.
    """
    import morecantile

    ds = _create_global_healpix(level=2, dtype=np.float64)
    tms = morecantile.tms.get("WorldCRS84Quad")
    tile = Tile(x=1, y=1, z=2)
    query_params = create_query_params(tile, tms, style="polygons")
    result = await pipeline(ds, query_params)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tile",
    [
        pytest.param(Tile(x=0, y=0, z=0), id="0/0/0"),  # full globe, NA visible
        pytest.param(Tile(x=1, y=1, z=2), id="2/1/1"),  # NA tile
        pytest.param(Tile(x=5, y=6, z=4), id="4/5/6"),  # zoomed over NA
        pytest.param(Tile(x=0, y=0, z=2), id="2/0/0"),  # outside NA (Pacific)
    ],
)
async def test_healpix_regional_na(tile, png_snapshot, pytestconfig):
    """Test rendering a regional (North America) healpix subset."""
    ds = REGIONAL_HEALPIX_NA.create().compute()
    query_params = create_query_params(tile, WEBMERC_TMS, style="polygons")
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot, skip_transparency_check=True)


_WORLDCRS84_TMS = morecantile.tms.get("WorldCRS84Quad")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tile", "tms"),
    [
        pytest.param(Tile(x=0, y=0, z=0), WEBMERC_TMS, id="0/0/0"),  # full globe
        pytest.param(Tile(x=0, y=0, z=1), WEBMERC_TMS, id="1/0/0"),  # NW quadrant
        pytest.param(Tile(x=1, y=1, z=1), WEBMERC_TMS, id="1/1/1"),  # SE quadrant
        pytest.param(Tile(x=1, y=1, z=2), WEBMERC_TMS, id="2/1/1"),  # equatorial face 0
        pytest.param(Tile(x=0, y=0, z=2), WEBMERC_TMS, id="2/0/0"),  # north polar cap
        pytest.param(Tile(x=0, y=3, z=2), WEBMERC_TMS, id="2/0/3"),  # south polar cap
        pytest.param(Tile(x=0, y=1, z=2), WEBMERC_TMS, id="2/0/1"),  # antimeridian west
        pytest.param(Tile(x=3, y=1, z=2), WEBMERC_TMS, id="2/3/1"),  # antimeridian east
        pytest.param(
            Tile(x=2, y=3, z=2), WEBMERC_TMS, id="2/2/3"
        ),  # south polar, east hemisphere
        pytest.param(Tile(x=7, y=5, z=3), WEBMERC_TMS, id="3/7/5"),  # rendering artifact
        pytest.param(Tile(x=4, y=4, z=4), WEBMERC_TMS, id="4/4/4"),  # rendering artifact
        pytest.param(Tile(x=1, y=2, z=3), WEBMERC_TMS, id="3/1/2"),  # rendering artifact
        pytest.param(Tile(x=6158, y=25779, z=16), WEBMERC_TMS, id="16/6158/25779"),
        # High-zoom tile near the north pole that triggers the polar-cap
        # cube-edge-seam fallback in CurvilinearCellIndex.sel: the AND-combine
        # of lat & lon masks is empty, so without the OR-union fallback the
        # tile renders fully transparent. Found by hypothesis (PR #242 CI).
        pytest.param(Tile(x=30948, y=0, z=16), WEBMERC_TMS, id="16/30948/0"),
        # WorldCRS84Quad reaches lat=±90 so these exercise the polar pole-edge
        # split; the high-zoom WebMercator tile sits on a face-cell edge that
        # was previously dropped by the cell-center-based lon break.
        pytest.param(Tile(x=0, y=0, z=0), _WORLDCRS84_TMS, id="wcrs84-0/0/0"),
        pytest.param(Tile(x=1, y=0, z=0), _WORLDCRS84_TMS, id="wcrs84-0/1/0"),
    ],
)
async def test_cubed_sphere_tile(tile, tms, png_snapshot, pytestconfig):
    """Render cubed-sphere tiles via the polygons pipeline."""
    ds = CUBED_SPHERE.create().compute()
    query_params = create_query_params(tile, tms, style="polygons")
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tile,tms",
    [
        pytest.param(Tile(x=160, y=184, z=9), WEBMERC_TMS, id="9/160/184"),
        pytest.param(Tile(x=320, y=369, z=10), WEBMERC_TMS, id="10/320/369"),
        pytest.param(Tile(x=641, y=739, z=11), WEBMERC_TMS, id="11/641/739"),
    ],
)
async def test_pipeline_fvcom_ugrid(tile, tms, png_snapshot, pytestconfig):
    """Full pipeline render for the FVCOM UGRID dataset at multiple zoom levels."""
    ds = FVCOM_MACHIAS_BAY.create()
    query_params = create_query_params(tile, tms)
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=tms, skip_transparency_check=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("var_name", ["foo", "ua"])
async def test_pipeline_fvcom_ugrid_polygons(var_name, png_snapshot, pytestconfig):
    """Node (``foo``) and face (``ua``) variables of the real FVCOM mesh as polygons."""
    ds = FVCOM_MACHIAS_BAY.create()
    tile = Tile(x=160, y=184, z=9)
    query_params = replace(
        create_query_params(tile, WEBMERC_TMS, style="polygons"), variables=[var_name]
    )
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile, tms=WEBMERC_TMS, skip_transparency_check=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("var_name", ["zeta", "u"])
async def test_pipeline_ugrid_triangles(var_name, png_snapshot, pytestconfig):
    """Full pipeline render for both node- and face-located variables."""
    ds = UGRID_TRIANGLES.create()
    ds.attrs["_xpublish_id"] = f"ugrid_triangles_{var_name}"

    tms = morecantile.tms.get("WebMercatorQuad")
    tile_obj = morecantile.Tile(x=75, y=95, z=8)
    query_params = create_query_params(tile_obj, tms)
    query_params = replace(query_params, variables=[var_name])
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile_obj)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile_obj, tms=tms, skip_transparency_check=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("var_name", ["zeta", "u"])
async def test_pipeline_ugrid_triangles_polygons(var_name, png_snapshot, pytestconfig):
    """Face-located variables carry no node coords; corners must come from the mesh."""
    ds = UGRID_TRIANGLES.create()

    tms = morecantile.tms.get("WebMercatorQuad")
    tile_obj = morecantile.Tile(x=75, y=95, z=8)
    query_params = create_query_params(tile_obj, tms, style="polygons")
    query_params = replace(query_params, variables=[var_name])
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile_obj)
    assert_render_matches_snapshot(
        result, png_snapshot, tile=tile_obj, tms=tms, skip_transparency_check=True
    )


async def test_pipeline_raster_style_not_supported():
    ds = CUBED_SPHERE.create()
    tms = morecantile.tms.get("WebMercatorQuad")
    tile = morecantile.Tile(x=0, y=0, z=0)
    query_params = create_query_params(tile, tms, style="raster")
    with pytest.raises(ValueError, match="polygons"):
        await pipeline(ds, query_params)


@pytest.mark.asyncio
async def test_tripole_global_unwrapped_does_not_hang():
    """RTOFS/HYCOM fold-row lons past 360° map to inf in Web Mercator; this used
    to hang forever in ``unwrap_phase``."""
    ds = TRIPOLE_GLOBAL_UNWRAPPED.create()
    with pytest.raises(InvalidCoordinateValues):
        await pipeline(ds, create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS))


@pytest.mark.asyncio
@pytest.mark.parametrize("style", ["raster", "polygons"])
@pytest.mark.parametrize("tile,tms", as_pytestparams(RGB_TILES))
async def test_rgb_data(tile, tms, style, png_snapshot, pytestconfig):
    """``{style}/rgb`` on a variable with an ``rgb`` band dim: red must ramp
    east, green north."""
    ds = RGB.create()
    query_params = create_query_params(tile, tms, style=style, variant="rgb")
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot, tile=tile, tms=tms)


@pytest.mark.parametrize(
    "labels, expected",
    [
        pytest.param(["red", "green", "blue"], "rgb", id="colour-names"),
        pytest.param(["R", "G", "B"], "rgb", id="colour-letters"),
        pytest.param([1, 2, 3], "rgb", id="positional"),
        pytest.param(None, "rgb", id="no-coordinate"),
        pytest.param(["mean", "q05", "q95"], None, id="statistics"),
        pytest.param(["blue", "green", "red"], None, id="bgr-order"),
    ],
)
def test_find_rgb_band_dim_labels(labels, expected):
    ds = RGB.create()
    ds = ds.drop_vars("rgb") if labels is None else ds.assign_coords(rgb=labels)
    assert find_rgb_band_dim(ds.foo) == expected
    assert has_rgb_bands(ds) is (expected is not None)


def test_rgb_plan_size_counts_every_band():
    ds = RGB.create()
    grid = guess_grid_system(ds, "foo")
    slicers = normalize_slicers(
        {grid.Ydim: [slice(0, 10)], grid.Xdim: [slice(0, 10)]}, dict(ds.foo.sizes)
    )
    chunks = {grid.Ydim: 10, grid.Xdim: 10, "rgb": 1}

    def size_bytes(datatype: DataType) -> int:
        return apply_slicers(
            ds.foo,
            grid=grid,
            alternate=grid.to_metadata(),
            slicers=slicers,
            datatype=datatype,
            chunks=chunks,
        ).size_bytes

    rgb = size_bytes(RGBData(band_dim="rgb", valid_range=(0, 1)))
    assert rgb == 3 * size_bytes(ContinuousData(valid_min=0, valid_max=1))


@pytest.mark.asyncio
async def test_post_load_runs_inside_the_data_load_slot():
    ds = IFS.create()
    grid = guess_grid_system(ds, "foo")
    da = ds["foo"].isel(time=-1, step=-1)
    slicers = normalize_slicers(
        {grid.Ydim: [slice(0, 4)], grid.Xdim: [slice(0, 4)]}, dict(da.sizes)
    )
    plan = apply_slicers(
        da,
        grid=grid,
        alternate=grid.to_metadata(),
        slicers=slicers,
        datatype=ContinuousData(valid_min=0, valid_max=1),
    )
    slot_held = []

    async def post_load(i: int, array: xr.DataArray) -> xr.DataArray:
        slot_held.append(get_data_load_semaphore().locked())
        return array

    with config.set(num_concurrent_data_loads=1):
        (loaded,) = await load_plans([plan], post_load=post_load)
    assert slot_held == [True]
    assert loaded.shape == (4, 4)


@pytest.mark.asyncio
async def test_rgb_uint8_positional_bands():
    """uint8 bands along a ``band`` dim default to a 0..255 stretch; result
    matches the float 0..1 encoding to rounding."""
    tile = Tile(x=0, y=0, z=0)
    query_params = create_query_params(tile, WEBMERC_TMS, variant="rgb")
    float_result = await pipeline(RGB.create(), query_params)
    uint8_result = await pipeline(RGB_UINT8.create(), query_params)
    a = np.asarray(Image.open(float_result).convert("RGBA")).astype(int)
    b = np.asarray(Image.open(uint8_result).convert("RGBA")).astype(int)
    assert np.abs(a - b).max() <= 1


@pytest.mark.asyncio
async def test_rgb_colorscalerange_stretch():
    """A saturating colorscalerange applies to every band."""
    ds = RGB.create()
    tile = Tile(x=0, y=0, z=0)
    base = create_query_params(tile, WEBMERC_TMS, variant="rgb")
    stretched = replace(base, colorscalerange=(-1.0, 0.0))
    a = np.asarray(Image.open(await pipeline(ds, base)).convert("RGBA"))
    b = np.asarray(Image.open(await pipeline(ds, stretched)).convert("RGBA"))
    assert (b[..., :3] == 255).all()
    np.testing.assert_array_equal(a[..., 3], b[..., 3])


def test_apply_query_rgb_keeps_band_dim():
    ds = RGB.create()
    validated = apply_query(ds, variables=["foo"], selectors={}, rgb=True)
    array = validated["foo"]
    assert isinstance(array.datatype, RGBData)
    assert array.datatype.band_dim == "rgb"
    assert "rgb" in array.da.dims

    # without the rgb variant the band dim is squeezed like any extra dim
    validated = apply_query(ds, variables=["foo"], selectors={"rgb": "red"})
    assert validated["foo"].da.dims == ("latitude", "longitude")


@pytest.mark.asyncio
async def test_rgb_lazy_array_stays_sliceable(tmp_path):
    """The rgb variant must not transpose the lazy array: xarray rewrites a
    lazy transpose as a vectorized indexer over every element, and zarr then
    gathers pointwise with full-size int64 index arrays. The band dim is moved
    first only once the subset is in memory."""
    from xarray.core.indexing import LazilyIndexedArray, LazilyVectorizedIndexedArray

    RGB.create().to_zarr(
        tmp_path / "rgb.zarr", mode="w", zarr_format=3, consolidated=False
    )
    ds = xr.open_zarr(
        tmp_path / "rgb.zarr", chunks=None, consolidated=False, zarr_format=3
    )

    validated = apply_query(ds, variables=["foo"], selectors={}, rgb=True)
    data: Any = validated["foo"].da.variable._data
    chain: list[Any] = [data]
    while hasattr(data, "array"):
        data = data.array
        chain.append(data)
    assert any(isinstance(a, LazilyIndexedArray) for a in chain), chain
    assert not any(isinstance(a, LazilyVectorizedIndexedArray) for a in chain), chain

    query = create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, variant="rgb")
    contexts = await subset_to_bbox(
        validated,
        bbox=query.bbox,
        crs=query.crs,
        max_shape=max_render_shape(width=256, height=256),
    )
    context = contexts["foo"]
    assert isinstance(context, PopulatedRenderContext)
    (patch,) = context.patches
    assert patch.da.dims[0] == "rgb"


@pytest.mark.asyncio
async def test_rgb_band_selector_renders_single_band(png_snapshot):
    """Colormap variants pick one band with a selector."""
    ds = RGB.create()
    query_params = replace(
        create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, colorscalerange=(0, 1)),
        selectors={"rgb": "red"},
    )
    result = await pipeline(ds, query_params)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,match",
    [
        pytest.param(
            {"variant": "rgb", "selectors": {"rgb": "red"}},
            "needs a dimension named",
            id="rgb-on-2d-var",
        ),
        pytest.param(
            {"variant": "rgb", "abovemaxcolor": "red"},
            "does not accept abovemaxcolor",
            id="rgb-abovemaxcolor",
        ),
    ],
)
async def test_rgb_error_paths(overrides, match):
    ds = RGB.create()
    query_params = replace(
        create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, variant="rgb"), **overrides
    )
    with pytest.raises(MissingParameterError, match=match):
        await pipeline(ds, query_params)


@pytest.mark.asyncio
async def test_rgb_colormap_rejected():
    from xpublish_tiles.lib import ColormapError

    ds = RGB.create()
    query_params = replace(
        create_query_params(Tile(x=0, y=0, z=0), WEBMERC_TMS, variant="rgb"),
        colormap={"0": "#000000", "255": "#ffffff"},
    )
    with pytest.raises(ColormapError, match="does not accept a colormap"):
        await pipeline(ds, query_params)


def _geotransform(lon: np.ndarray, lat: np.ndarray) -> str:
    dx, dy = lon[1] - lon[0], lat[1] - lat[0]
    return f"{lon[0] - dx / 2} {dx} 0.0 {lat[0] - dy / 2} 0.0 {dy}"


def _triangle_wave_datasets(
    nlon: int, *, lon0: float, seam_copy: bool
) -> tuple[xr.Dataset, xr.Dataset]:
    """The same periodic field as Rectilinear (lon/lat coords) and as RasterAffine (GeoTransform)."""
    if seam_copy:
        lon = np.linspace(lon0, lon0 + 360, nlon + 1)
    else:
        lon = np.linspace(lon0, lon0 + 360, nlon, endpoint=False)
    lat = np.linspace(-89.5, 89.5, 180)
    tri = np.abs(((lon + 180) % 360) - 180) / 180
    data = (0.5 * tri[np.newaxis, :] + 0.25 * (1 + lat[:, np.newaxis] / 90)).astype(
        "float32"
    )
    attrs = {"valid_min": 0, "valid_max": 1}
    rect = xr.Dataset(
        {"foo": (("latitude", "longitude"), data, attrs)},
        coords={
            "latitude": ("latitude", lat, {"units": "degrees_north", "axis": "Y"}),
            "longitude": ("longitude", lon, {"units": "degrees_east", "axis": "X"}),
        },
    )
    raster = xr.Dataset(
        {"foo": (("y", "x"), data, attrs | {"grid_mapping": "spatial_ref"})}
    )
    raster.coords["spatial_ref"] = (
        (),
        0,
        CRS.from_epsg(4326).to_cf() | {"GeoTransform": _geotransform(lon, lat)},
    )
    return rect, raster


# x=0 / x=2**z - 1 touch the antimeridian; x=3, 4 at z=3 touch lon 0 (the seam of [0, 360) grids)
SEAM_TILES = [
    Tile(0, 0, 0),
    Tile(0, 0, 1),
    Tile(1, 0, 1),
    Tile(0, 3, 3),
    Tile(3, 3, 3),
    Tile(4, 3, 3),
    Tile(7, 3, 3),
    Tile(0, 15, 5),
    Tile(31, 15, 5),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("lon0", [-180.0, 0.0])
@pytest.mark.parametrize("seam_copy", [False, True])
@pytest.mark.parametrize("tile", SEAM_TILES)
async def test_raster_affine_matches_rectilinear_at_seam(lon0, seam_copy, tile):
    # 119 columns avoid cell edges on the z0 pixel edges (+-22.5, +-67.5), where pyproj
    # gives 1-ulp different results for lon and lon+-360
    rect, raster = _triangle_wave_datasets(119, lon0=lon0, seam_copy=seam_copy)
    tms = morecantile.tms.get("WebMercatorQuad")
    query = create_query_params(tile, tms)
    expected = await pipeline(rect, query)
    # a broken reference is a Rectilinear bug (cf. #206 high-zoom patchiness): report, do not fix here
    assert check_transparent_pixels(expected.getvalue()) == 0, (
        "Rectilinear reference has transparent pixels"
    )
    actual = await pipeline(raster, query)
    assert check_transparent_pixels(actual.getvalue()) == 0
    assert compare_image_buffers(expected, actual)


@pytest.mark.asyncio
@pytest.mark.parametrize("lon0", [-180.0, 0.0])
@pytest.mark.parametrize("tile", [Tile(0, 0, 0), Tile(1, 0, 1)])
async def test_raster_affine_matches_rectilinear_at_seam_coarsened(lon0, tile):
    # 2399 columns (>> 256 px at z0/z1): the coarsening path
    rect, raster = _triangle_wave_datasets(2399, lon0=lon0, seam_copy=False)
    tms = morecantile.tms.get("WebMercatorQuad")
    query = create_query_params(tile, tms)
    expected = await pipeline(rect, query)
    actual = await pipeline(raster, query)
    assert check_transparent_pixels(actual.getvalue()) == 0
    assert compare_image_buffers(expected, actual)


@pytest.mark.asyncio
@pytest.mark.parametrize("lon0", [-180.0, 0.0])
@pytest.mark.parametrize("seam_copy", [False, True])
@pytest.mark.parametrize("tile", [Tile(0, 0, 0), Tile(0, 3, 3), Tile(7, 3, 3)])
async def test_raster_affine_polygons_at_seam(lon0, seam_copy, tile):
    """Smoke test: polygons style across the seam renders without error or holes."""
    _, raster = _triangle_wave_datasets(119, lon0=lon0, seam_copy=seam_copy)
    query = create_query_params(
        tile, morecantile.tms.get("WebMercatorQuad"), style="polygons"
    )
    result = await pipeline(raster, query)
    assert check_transparent_pixels(result.getvalue()) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("tile", [Tile(0, 0, 0), Tile(0, 3, 3), Tile(7, 3, 3)])
async def test_issue_206_mock_renders(tile):
    """The literal mock from #206 (not periodic) with a GeoTransform: no error, no transparent pixels."""
    n = 100
    x = np.linspace(-180, 180, n)
    y = np.linspace(-90, 90, n)
    xx, yy = np.meshgrid(x, y)
    data = ((xx - xx.min()) + (yy - yy.min())) / 2
    data = (data / data.max()).astype("float32")
    ds = xr.Dataset(
        {
            "foo": (
                ("y", "x"),
                data,
                {"valid_min": 0, "valid_max": 1, "grid_mapping": "spatial_ref"},
            )
        }
    )
    ds.coords["spatial_ref"] = (
        (),
        0,
        CRS.from_epsg(4326).to_cf() | {"GeoTransform": _geotransform(x, y)},
    )
    result = await pipeline(
        ds, create_query_params(tile, morecantile.tms.get("WebMercatorQuad"))
    )
    assert check_transparent_pixels(result.getvalue()) == 0


@pytest.mark.asyncio
async def test_pipeline_writes_stage_metrics(fake_span):
    param = GEOSTATIONARY_TILES[2]
    tile, tms = param.tile, param.tms

    @with_accumulated_logs(log_message_fn=lambda: "geos")
    async def endpoint():
        return await pipeline(
            GEOSTATIONARY.create(),
            create_query_params(tile, tms, colorscalerange=(-1.0, 1.0)),
        )

    await endpoint()
    stages = {
        "query",
        "select",
        "load",
        "transform",
        "rewrite",
        "render",
        "shade",
        "encode",
    }
    assert {f"tiles.stage_ms.{k}" for k in stages} <= fake_span.metrics.keys()
    assert {"tiles.total_ms", "tiles.wait_ms.thread_pool"} <= fake_span.metrics.keys()
    assert fake_span.tags == {"tiles.status": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edgecolor,edgewidth",
    [
        pytest.param("#ffffff80", 1, id="default-1px"),
        pytest.param("black", 3, id="black-3px"),
    ],
)
async def test_polygons_edgecolor(edgecolor, edgewidth, png_snapshot, pytestconfig):
    ds = GLOBAL_HEALPIX_L3.create().compute()
    tile = Tile(x=1, y=1, z=2)
    query_params = create_query_params(
        tile, WEBMERC_TMS, style="polygons", edgecolor=edgecolor, edgewidth=edgewidth
    )
    result = await pipeline(ds, query_params)
    if pytestconfig.getoption("--visualize"):
        visualize_tile(result, tile)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
async def test_polygons_edgecolor_rgb(png_snapshot):
    tile = Tile(x=17, y=11, z=5)
    query_params = create_query_params(
        tile, WEBMERC_TMS, style="polygons", variant="rgb", edgecolor="#ffffff80"
    )
    result = await pipeline(RGB.create(), query_params)
    assert_render_matches_snapshot(result, png_snapshot)


@pytest.mark.asyncio
async def test_polygons_edges_on_cell_borders():
    """Edge pixels sit on fill colour changes; no lines on the tile border.

    Two random fields make equal colours across a cell border negligible.
    Radius 3: antialiased lines touch the pixels on both sides of a border, and
    where a border leaves the tile the fill's colour change lies outside it.
    """
    ds = GLOBAL_HEALPIX_L3.create().compute()
    tile = Tile(x=1, y=1, z=2)
    base = create_query_params(
        tile, WEBMERC_TMS, style="polygons", colorscalerange=(0, 1)
    )
    rng = np.random.default_rng(0)
    fills = []
    for _ in range(2):
        ds["foo"].values = rng.random(ds.foo.shape)
        fills.append(_pixels(await pipeline(ds, base)).astype(int))
    edged = _pixels(await pipeline(ds, replace(base, edgecolor="#ff0000"))).astype(int)

    fill = fills[-1]
    changed = (fill != edged).any(axis=-1)
    assert changed.any()
    # Composited toward red.
    assert (edged[changed][:, 0] >= fill[changed][:, 0]).all()

    h, w, _ = fill.shape
    differs = np.zeros((h, w), dtype=bool)
    for f in fills:
        padded = np.pad(f, ((3, 3), (3, 3), (0, 0)), mode="edge")
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                shifted = padded[3 + dy : 3 + dy + h, 3 + dx : 3 + dx + w]
                differs |= (shifted != f).any(axis=-1)
    assert not (changed & ~differs).any()


@pytest.mark.asyncio
async def test_polygons_1px_edges_are_crisp():
    """1px edges are not antialiased: every edge pixel is the full edge colour."""
    ds = GLOBAL_HEALPIX_L3.create()
    base = create_query_params(Tile(x=1, y=1, z=2), WEBMERC_TMS, style="polygons")
    fill = _pixels(await pipeline(ds, base)).astype(int)
    edged = _pixels(await pipeline(ds, replace(base, edgecolor="#ff0000"))).astype(int)
    changed = (fill != edged).any(axis=-1)
    assert changed.any()
    assert (edged[changed] == [255, 0, 0, 255]).all()


@pytest.mark.asyncio
async def test_edgecolor_requires_polygons_style():
    ds = GLOBAL_HEALPIX_L3.create()
    query_params = create_query_params(
        Tile(x=0, y=0, z=0), WEBMERC_TMS, style="raster", edgecolor="#ffffff80"
    )
    with pytest.raises(UnsupportedStyleError, match="edgecolor"):
        await pipeline(ds, query_params)
