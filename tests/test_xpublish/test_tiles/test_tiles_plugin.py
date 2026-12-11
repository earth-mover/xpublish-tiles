import io
import json
import urllib.parse
from pathlib import Path
from unittest.mock import patch

import mapbox_vector_tile
import morecantile
import numpy as np
import pandas as pd
import pyproj
import pytest
import xpublish
from fastapi.testclient import TestClient
from PIL import Image

import xarray as xr
from xpublish_tiles.config import config
from xpublish_tiles.lib import TileTooBigError
from xpublish_tiles.testing.datasets import (
    CUBED_SPHERE,
    EU3035,
    FEATURES_POINTS,
    FEATURES_POLYGONS,
    GEOZARR_MULTISCALE,
    GLOBAL_HEALPIX_CUBE_L3,
    GLOBAL_HEALPIX_L3,
    IFS,
    NATIVE_AT_ROOT_MULTISCALE,
    RADAR,
    REDGAUSS_N320,
    RGB,
    create_global_dataset,
    create_rotated_pole_dataset,
)
from xpublish_tiles.tiles_lib import _MIN_ZOOM_CACHE
from xpublish_tiles.types import MVT_MEDIA_TYPE
from xpublish_tiles.xpublish.tiles import TilesPlugin
from xpublish_tiles.xpublish.tiles.tile_matrix import extract_dimension_extents

CUSTOM_COLORMAP = urllib.parse.quote(json.dumps({"0": "#000000", "255": "#ffffff"}))


@pytest.fixture(scope="session")
def xpublish_app(air_dataset):
    rest = xpublish.Rest({"air": air_dataset}, plugins={"tiles": TilesPlugin()})
    return rest.app


@pytest.fixture(scope="session")
def xpublish_client(xpublish_app):
    app = xpublish_app
    return TestClient(app)


def test_tilesets_list_endpoint(xpublish_client):
    """Test the enhanced tilesets list endpoint at /tiles/"""
    response = xpublish_client.get("/datasets/air/tiles/")
    assert response.status_code == 200

    data = response.json()
    assert "tilesets" in data
    assert len(data["tilesets"]) >= 1

    # Check the first tileset
    tileset = data["tilesets"][0]
    assert "title" in tileset
    assert "crs" in tileset
    assert "dataType" in tileset
    assert tileset["dataType"] == "map"
    assert "links" in tileset
    assert len(tileset["links"]) >= 2  # self and tiling-scheme links

    # Check for enhanced fields
    assert "tileMatrixSetURI" in tileset
    assert "tileMatrixSetLimits" in tileset
    assert isinstance(tileset["tileMatrixSetLimits"], list)
    assert len(tileset["tileMatrixSetLimits"]) > 0

    # Check tile matrix set limits structure
    limit = tileset["tileMatrixSetLimits"][0]
    assert "tileMatrix" in limit
    assert "minTileRow" in limit
    assert limit["minTileRow"] == 0
    assert "maxTileRow" in limit
    assert limit["maxTileRow"] == 179
    assert "minTileCol" in limit
    assert limit["minTileCol"] == 0
    assert "maxTileCol" in limit
    assert limit["maxTileCol"] == 359

    # Check layers if present
    if tileset.get("layers"):
        layer = tileset["layers"][0]
        assert "id" in layer
        assert "dataType" in layer
        assert "links" in layer


def test_tilesets_list_with_metadata():
    """Test that dataset metadata is properly included in the tilesets response"""
    # Create a dataset with rich metadata including time dimension
    import pandas as pd

    time_coords = pd.date_range("2020-01-01", periods=12, freq="MS")

    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(12, 90, 180),
                dims=["time", "lat", "lon"],
                coords={
                    "time": (
                        ["time"],
                        time_coords,
                        {"axis": "T", "standard_name": "time"},
                    ),
                    "lat": (
                        ["lat"],
                        np.linspace(-90, 90, 90),
                        {
                            "axis": "Y",
                            "standard_name": "latitude",
                            "units": "degrees_north",
                        },
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(-180, 180, 180),
                        {
                            "axis": "X",
                            "standard_name": "longitude",
                            "units": "degrees_east",
                        },
                    ),
                },
                attrs={
                    "long_name": "Surface Temperature",
                    "description": "Global surface temperature data",
                    "units": "degC",
                },
            ),
        },
        attrs={
            "title": "Global Climate Data",
            "description": "Sample global climate dataset",
            "keywords": "climate, temperature, global",
            "attribution": "Test Data Corporation",
            "license": "CC-BY-4.0",
            "version": "1.0.0",
            "contact": "data@example.com",
        },
    )

    # Create app with the metadata-rich dataset
    rest = xpublish.Rest({"climate": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Test the endpoint
    response = client.get("/datasets/climate/tiles/")
    assert response.status_code == 200

    data = response.json()
    tileset = data["tilesets"][0]

    # Check that metadata fields are populated
    # The title should contain the dataset title and a TMS name
    assert tileset["title"].startswith("Global Climate Data - ")
    assert " - " in tileset["title"]  # Should have format "Dataset Title - TMS_ID"
    assert tileset["description"] == "Sample global climate dataset"
    assert tileset["keywords"] == ["climate", "temperature", "global"]
    assert tileset["attribution"] == "Test Data Corporation"
    assert tileset["license"] == "CC-BY-4.0"
    assert tileset["version"] == "1.0.0"
    assert tileset["pointOfContact"] == "data@example.com"
    assert tileset["mediaTypes"] == ["image/png", "image/jpeg", MVT_MEDIA_TYPE]

    # Check layers
    assert "layers" in tileset
    assert len(tileset["layers"]) == 1
    layer = tileset["layers"][0]
    assert layer["id"] == "temperature"
    assert layer["title"] == "Surface Temperature"
    assert layer["description"] == "Global surface temperature data"

    # Check that dimensions are no longer in layers (moved to tileset level)
    assert "dimensions" not in layer or layer["dimensions"] is None

    # Check bounding box
    assert "boundingBox" in layer
    bbox = layer["boundingBox"]
    assert bbox["lowerLeft"] == [-180.0, -90.0]
    assert bbox["upperRight"] == [180.0, 90.0]
    assert "crs" in bbox

    # Check that extents are now in the layer
    assert "extents" in layer
    assert layer["extents"] is not None
    assert "time" in layer["extents"]

    time_extent = layer["extents"]["time"]
    assert "interval" in time_extent
    assert len(time_extent["interval"]) == 2
    assert time_extent["interval"][0] == "2020-01-01T00:00:00"
    assert time_extent["interval"][1] == "2020-12-01T00:00:00"

    # Test the tileset metadata endpoint - extents should no longer be at tileset level
    metadata_response = client.get("/datasets/climate/tiles/WebMercatorQuad")
    assert metadata_response.status_code == 200

    metadata = metadata_response.json()
    assert "extents" not in metadata


def test_one_dimensional_dataset():
    ds = REDGAUSS_N320.create().isel(point=slice(2000))
    rest = xpublish.Rest(
        {"n320": ds},
        plugins={"tiles": TilesPlugin()},
    )
    client = TestClient(rest.app)

    response = client.get("/datasets/n320/tiles/")
    assert response.status_code == 200
    response_data = response.json()
    tileset = next(iter(response_data["tilesets"]))
    assert "layers" in tileset
    assert len(tileset["layers"]) == 1

    layer = next(iter(tileset["layers"]))
    assert "extents" in layer
    assert len(layer["extents"]) == 0

    response = client.get(
        "/datasets/n320/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&style=raster/custom&width=512&height=512&colorscalerange=-3,3"
    )
    assert response.status_code == 200
    tilejson = response.json()

    # Zoom levels should be valid
    assert tilejson["minzoom"] == 0
    assert tilejson["maxzoom"] == 24

    rest = xpublish.Rest(
        {
            "n320": ds.expand_dims(
                {"time": pd.date_range("2001-01-01", periods=5, freq="D")}
            )
        },
        plugins={"tiles": TilesPlugin()},
    )
    client = TestClient(rest.app)

    response = client.get("/datasets/n320/tiles/")
    assert response.status_code == 200
    response_data = response.json()
    tileset = next(iter(response_data["tilesets"]))
    assert "layers" in tileset
    assert len(tileset["layers"]) == 1

    layer = next(iter(tileset["layers"]))
    assert "extents" in layer
    assert layer["extents"] == {
        "time": {
            "default": "2001-01-05T00:00:00",
            "resolution": "P1D",
            "interval": ["2001-01-01T00:00:00", "2001-01-05T00:00:00"],
            "values": [f"2001-01-0{d}T00:00:00" for d in range(1, 6)],
        }
    }

    response = client.get(
        "/datasets/n320/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&style=raster/custom&width=512&height=512&colorscalerange=-3,3"
    )
    assert response.status_code == 200
    tilejson = response.json()

    # Zoom levels should be valid
    assert tilejson["minzoom"] == 0
    assert tilejson["maxzoom"] == 24


def test_multi_dimensional_dataset():
    """Test dataset with multiple dimension types (time, elevation, custom)"""
    import pandas as pd

    # Create a dataset with multiple dimensions
    time_coords = pd.date_range("2020-01-01", periods=6, freq="MS")
    elevation_coords = [0, 100, 500, 1000, 2000]
    scenario_coords = ["RCP45", "RCP85", "Historical"]

    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(6, 5, 3, 90, 180),
                dims=["time", "elevation", "scenario", "lat", "lon"],
                coords={
                    "time": (
                        ["time"],
                        time_coords,
                        {"axis": "T", "standard_name": "time"},
                    ),
                    "elevation": (
                        ["elevation"],
                        elevation_coords,
                        {
                            "units": "meters",
                            "long_name": "Elevation above sea level",
                            "axis": "Z",
                            "positive": "up",
                        },
                    ),
                    "scenario": (
                        ["scenario"],
                        scenario_coords,
                        {"long_name": "Climate scenario"},
                    ),
                    "lat": (
                        ["lat"],
                        np.linspace(-90, 90, 90),
                        {
                            "axis": "Y",
                            "standard_name": "latitude",
                            "units": "degrees_north",
                        },
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(-180, 180, 180),
                        {
                            "axis": "X",
                            "standard_name": "longitude",
                            "units": "degrees_east",
                        },
                    ),
                },
                attrs={
                    "long_name": "Air Temperature",
                    "description": "Multi-dimensional temperature data",
                    "units": "degC",
                },
            ),
        },
        attrs={
            "title": "Multi-dimensional Climate Data",
            "description": "Climate dataset with multiple dimensions",
        },
    )

    # Create app with the multi-dimensional dataset
    rest = xpublish.Rest({"climate": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Test the endpoint
    response = client.get("/datasets/climate/tiles/")
    assert response.status_code == 200

    response_data = response.json()
    tileset = response_data["tilesets"][0]
    layer = tileset["layers"][0]

    # Check that dimensions are no longer in layers (moved to tileset level)
    assert "dimensions" not in layer or layer["dimensions"] is None

    # Check that extents are now in the layer
    assert "extents" in layer
    assert layer["extents"] is not None
    assert len(layer["extents"]) == 3  # time, elevation, scenario

    # Check time extent
    assert "time" in layer["extents"]
    time_extent = layer["extents"]["time"]
    assert "interval" in time_extent
    assert len(time_extent["interval"]) == 2

    # Test the tileset metadata endpoint - extents should no longer be at tileset level
    metadata_response = client.get("/datasets/climate/tiles/WebMercatorQuad")
    assert metadata_response.status_code == 200

    metadata = metadata_response.json()
    assert "extents" not in metadata
    assert time_extent["interval"][0] == "2020-01-01T00:00:00"
    assert time_extent["interval"][1] == "2020-06-01T00:00:00"

    # Check elevation extent (now in layer)
    assert "elevation" in layer["extents"]
    elevation_extent = layer["extents"]["elevation"]
    assert "interval" in elevation_extent
    assert "units" in elevation_extent
    assert elevation_extent["units"] == "meters"
    assert "description" in elevation_extent
    assert elevation_extent["description"] == "Elevation above sea level"
    assert elevation_extent["interval"] == [0.0, 2000.0]

    # Check scenario extent (custom, now in layer)
    assert "scenario" in layer["extents"]
    scenario_extent = layer["extents"]["scenario"]
    assert "interval" not in scenario_extent
    assert "description" in scenario_extent
    assert scenario_extent["description"] == "Climate scenario"
    assert scenario_extent["values"] == ["RCP45", "RCP85", "Historical"]


async def test_dimension_extraction_utilities():
    """Test the dimension extraction utility functions directly"""

    # Create test data array with various dimension types
    time_coords = pd.date_range("2021-01-01", periods=4, freq="D")

    data_array = xr.DataArray(
        np.random.randn(4, 3, 10, 20),
        dims=["time", "depth", "lat", "lon"],
        coords={
            "time": (["time"], time_coords, {"axis": "T", "standard_name": "time"}),
            "depth": (
                ["depth"],
                [0, 10, 50],
                {
                    "units": "m",
                    "long_name": "Ocean depth",
                    "axis": "Z",
                    "positive": "down",
                },
            ),
            "lat": (
                ["lat"],
                np.linspace(-5, 5, 10),
                {"axis": "Y", "standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon": (
                ["lon"],
                np.linspace(-10, 10, 20),
                {"axis": "X", "standard_name": "longitude", "units": "degrees_east"},
            ),
        },
    )

    ds = data_array.to_dataset(name="foo")
    ds["scalar"] = ((), 0, {"foo": "bar"})
    dimensions = await extract_dimension_extents(ds, "foo")

    # Should extract time and depth, but not lat/lon (spatial)
    assert len(dimensions) == 2

    # Check time dimension
    time_dim = next(d for d in dimensions if d.name == "time")
    assert time_dim.type.value == "temporal"
    assert time_dim.values is not None
    assert len(time_dim.values) == 4
    assert time_dim.extent[0] == "2021-01-01T00:00:00"
    assert time_dim.extent[1] == "2021-01-04T00:00:00"
    assert time_dim.default == "2021-01-04T00:00:00"

    # Check depth dimension
    depth_dim = next(d for d in dimensions if d.name == "depth")
    assert depth_dim.type.value == "vertical"
    assert depth_dim.units == "m"
    assert depth_dim.description == "Ocean depth"
    assert depth_dim.extent == [0.0, 50.0]
    assert depth_dim.default == 0.0


def test_no_dimensions_dataset():
    """Test dataset with only spatial dimensions"""
    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(90, 180),
                dims=["lat", "lon"],
                coords={
                    "lat": (
                        ["lat"],
                        np.linspace(-90, 90, 90),
                        {
                            "axis": "Y",
                            "standard_name": "latitude",
                            "units": "degrees_north",
                        },
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(-180, 180, 180),
                        {
                            "axis": "X",
                            "standard_name": "longitude",
                            "units": "degrees_east",
                        },
                    ),
                },
                attrs={"long_name": "Temperature"},
            ),
        }
    )

    rest = xpublish.Rest({"simple": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get("/datasets/simple/tiles/")
    assert response.status_code == 200

    response_data = response.json()
    tileset = response_data["tilesets"][0]
    layer = tileset["layers"][0]

    # Should have no dimensions (or dimensions should be None/empty)
    dimensions = layer.get("dimensions")
    assert dimensions is None or len(dimensions) == 0


async def test_cf_axis_detection():
    """Test that CF axis detection works correctly"""
    # Create dataset with non-standard dimension names but proper CF attributes
    time_coords = pd.date_range("2022-01-01", periods=3, freq="ME")

    data_array = xr.DataArray(
        np.random.randn(3, 2, 5, 8),
        dims=["month", "level", "y_coord", "x_coord"],  # Non-standard names
        coords={
            "month": (["month"], time_coords, {"axis": "T", "standard_name": "time"}),
            "level": (
                ["level"],
                [1000, 500],
                {"axis": "Z", "units": "hPa", "positive": "down"},
            ),
            "y_coord": (
                ["y_coord"],
                np.linspace(40, 50, 5),
                {"axis": "Y", "standard_name": "latitude"},
            ),
            "x_coord": (
                ["x_coord"],
                np.linspace(-10, 0, 8),
                {"axis": "X", "standard_name": "longitude"},
            ),
        },
    )

    ds = data_array.to_dataset(name="foo")
    ds["scalar"] = ((), 0, {"foo": "bar"})
    dimensions = await extract_dimension_extents(ds, "foo")

    # Should detect temporal and vertical dimensions despite non-standard names
    assert len(dimensions) == 2

    # Check that CF axis detection worked
    dim_names = {d.name for d in dimensions}
    assert "month" in dim_names  # Detected as temporal via CF axis T
    assert "level" in dim_names  # Detected as vertical via CF axis Z

    # Verify types are correctly assigned
    month_dim = next(d for d in dimensions if d.name == "month")
    level_dim = next(d for d in dimensions if d.name == "level")

    assert month_dim.type.value == "temporal"
    assert level_dim.type.value == "vertical"
    assert level_dim.units == "hPa"


async def test_helper_functions(air_dataset):
    """Test the helper functions for extracting bounds and generating limits"""
    from xpublish_tiles.xpublish.tiles.tile_matrix import (
        get_all_tile_matrix_set_ids,
        get_tile_matrix_limits,
    )

    # Test getting all TMS IDs
    tms_ids = get_all_tile_matrix_set_ids()
    assert isinstance(tms_ids, list)
    assert "WebMercatorQuad" in tms_ids
    assert len(tms_ids) >= 1

    limits = get_tile_matrix_limits("WebMercatorQuad", range(3))
    assert len(limits) == 3
    assert limits[0].tileMatrix == "0"
    assert limits[1].tileMatrix == "1"
    assert limits[2].tileMatrix == "2"


def test_no_bbox_overlap_transparent_png():
    """Test that requesting a tile with no overlap with dataset bounds returns transparent PNG"""
    # EU3035 covers Europe, so we'll request a tile that's far away (e.g., in Pacific Ocean)
    rest = xpublish.Rest({"europe": EU3035.create()}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Request a tile that's completely outside the dataset bounds
    # This tile at zoom 9 should be in the Pacific Ocean, far from Europe
    response = client.get(
        "/datasets/europe/tiles/WebMercatorQuad/9/10/200"
        "?variables=foo&style=raster/viridis&width=512&height=512"
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    # Verify the returned image is fully transparent
    img = Image.open(io.BytesIO(response.content))
    img = img.convert("RGBA")

    # Check that all pixels are fully transparent (alpha = 0)
    alpha_channel = np.array(img)[:, :, 3]
    assert np.all(alpha_channel == 0), "All pixels should be fully transparent"

    # Also check image dimensions
    assert img.size == (512, 512), "Image should have correct dimensions"


def test_zoom_level_below_minimum():
    """Test that requesting a zoom level below the minimum returns 413 error"""
    # Clear the minzoom cache to ensure fresh computation with our config
    _MIN_ZOOM_CACHE.clear()

    # Use IFS dataset which has proper grid detection
    rest = xpublish.Rest({"ifs": IFS.create()}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # With a very small max_renderable_size, the tile will be too big to render
    with config.set(max_renderable_size=1000):
        response = client.get(
            "/datasets/ifs/tiles/WebMercatorQuad/0/0/0"
            "?variables=foo&style=raster/viridis&width=256&height=256"
        )
    assert response.status_code == 413
    error_detail = response.json()["detail"]
    assert "too big" in error_detail
    assert "higher zoom level" in error_detail


def test_tile_too_big_error():
    """Test that TileTooBigError (413) is triggered when rendering exceeds memory limits"""
    # Clear the minzoom cache to ensure clean state
    _MIN_ZOOM_CACHE.clear()

    rest = xpublish.Rest({"ifs": IFS.create()}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Mock the pipeline to raise TileTooBigError to test the error handling path
    # Minimum zoom error will be triggered before we get to TileTooBigError, so we mock
    with patch(
        "xpublish_tiles.xpublish.tiles.plugin.pipeline",
        side_effect=TileTooBigError("test error"),
    ):
        response = client.get(
            "/datasets/ifs/tiles/WebMercatorQuad/5/10/10"
            "?variables=foo&style=raster/viridis&width=256&height=256"
        )
    assert response.status_code == 413
    error_detail = response.json()["detail"]
    assert "request too big" in error_detail
    assert "Please choose a higher zoom level" in error_detail


def test_tilejson_endpoint():
    """Test the TileJSON endpoint functionality comprehensively"""
    import pandas as pd

    # Create dataset with rich metadata and time dimension
    time_coords = pd.date_range("2020-01-01", periods=3, freq="MS")
    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(3, 90, 180),
                dims=["time", "lat", "lon"],
                coords={
                    "time": (
                        ["time"],
                        time_coords,
                        {"axis": "T", "standard_name": "time"},
                    ),
                    "lat": (
                        ["lat"],
                        np.linspace(-90, 90, 90),
                        {
                            "axis": "Y",
                            "standard_name": "latitude",
                            "units": "degrees_north",
                        },
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(-180, 180, 180),
                        {
                            "axis": "X",
                            "standard_name": "longitude",
                            "units": "degrees_east",
                        },
                    ),
                },
                attrs={"long_name": "Temperature"},
            ),
        },
        attrs={
            "title": "Global Temperature Data",
            "description": "Sample temperature dataset",
            "attribution": "Test Data Corp",
            "version": "2.0.1",
        },
    )

    rest = xpublish.Rest({"temp": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Test TileJSON endpoint with dimension selectors and colormap
    response = client.get(
        "/datasets/temp/tiles/WebMercatorQuad/tilejson.json"
        "?variables=temperature&style=raster/custom&width=512&height=512&time=2020-02-01&"
        f"colorscalerange=-3,3&colormap={CUSTOM_COLORMAP}"
    )
    assert response.status_code == 200

    tilejson = response.json()

    # Check required TileJSON fields
    assert tilejson["tilejson"] == "3.0.0"
    assert "tiles" in tilejson
    assert len(tilejson["tiles"]) == 1

    # Check tile URL template format
    tile_url = tilejson["tiles"][0]
    print(tile_url)
    assert "{z}" in tile_url
    assert "{y}" in tile_url
    assert "{x}" in tile_url
    assert "variables=temperature" in tile_url
    assert "style=raster/custom" in tile_url
    assert "width=512" in tile_url
    assert "height=512" in tile_url
    assert "time=2020-02-01" in tile_url  # Dimension selector preserved
    assert "colorscalerange=-3,3" in tile_url  # Additional param preserved
    assert "render_errors=false" in tile_url  # Default param included
    assert f"colormap={CUSTOM_COLORMAP}" in tile_url  # Additional param preserved

    # Check optional fields
    assert tilejson["scheme"] == "xyz"
    assert "bounds" in tilejson
    assert "minzoom" in tilejson
    assert "maxzoom" in tilejson

    # Check that dataset metadata is included
    assert tilejson["name"] == "Global Temperature Data"
    assert tilejson["description"] == "Sample temperature dataset"
    assert tilejson["attribution"] == "Test Data Corp"
    assert tilejson["version"] == "2.0.1"

    # Bounds should be a 4-element array [west, south, east, north]
    if tilejson["bounds"] is not None:
        assert len(tilejson["bounds"]) == 4
        west, south, east, north = tilejson["bounds"]
        assert west < east
        assert south < north

    # Zoom levels should be valid
    if tilejson["minzoom"] is not None:
        assert 0 <= tilejson["minzoom"] <= 30
    if tilejson["maxzoom"] is not None:
        assert tilejson["maxzoom"] == 24
        if tilejson["minzoom"] is not None:
            assert tilejson["minzoom"] <= tilejson["maxzoom"]

    # Test that belowmincolor and abovemaxcolor are passed to tile URL
    response = client.get(
        "/datasets/temp/tiles/WebMercatorQuad/tilejson.json",
        params={
            "variables": "temperature",
            "width": 256,
            "height": 256,
            "belowmincolor": "transparent",
            "abovemaxcolor": "#FF0000",
        },
    )
    assert response.status_code == 200
    body = response.json()
    tile_url = body["tiles"][0]
    assert "belowmincolor=transparent" in tile_url
    assert "abovemaxcolor=%23ff0000" in tile_url

    # Legend URL is populated with the same styling params
    legend_url = body["legend"]
    assert "/datasets/temp/tiles/legend" in legend_url
    assert "variables=temperature" in legend_url
    assert "style=raster/default" in legend_url
    assert "belowmincolor=transparent" in legend_url
    assert "abovemaxcolor=%23ff0000" in legend_url

    # Large/high-precision colorscalerange must not be serialized in scientific
    # notation: the '+' of the exponent decodes back as a space, and %g would
    # also round away significant digits.
    response = client.get(
        "/datasets/temp/tiles/WebMercatorQuad/tilejson.json",
        params={
            "variables": "temperature",
            "width": 256,
            "height": 256,
            "colorscalerange": "0,1234567.5",
        },
    )
    assert response.status_code == 200
    body = response.json()
    tile_url = body["tiles"][0]
    assert "colorscalerange=0,1234567.5" in tile_url
    assert "colorscalerange=0,1234567.5" in body["legend"]

    # The advertised template must be usable as-is
    tile_response = client.get(
        tile_url.replace("{z}", "0").replace("{y}", "0").replace("{x}", "0")
    )
    assert tile_response.status_code == 200, tile_response.text


@pytest.fixture(scope="module")
def legend_dataset():
    return xr.Dataset(
        {
            "temperature": xr.DataArray(
                np.zeros((10, 10), dtype="float32"),
                dims=["lat", "lon"],
                coords={
                    "lat": (
                        ["lat"],
                        np.linspace(-90, 90, 10),
                        {"axis": "Y", "standard_name": "latitude"},
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(-180, 180, 10),
                        {"axis": "X", "standard_name": "longitude"},
                    ),
                },
                attrs={
                    "long_name": "Temperature",
                    "units": "degC",
                    "valid_min": -3.0,
                    "valid_max": 3.0,
                },
            ),
            "category": xr.DataArray(
                np.zeros((10, 10), dtype=np.int8),
                dims=["lat", "lon"],
                coords={
                    "lat": (["lat"], np.linspace(-90, 90, 10), {"axis": "Y"}),
                    "lon": (["lon"], np.linspace(-180, 180, 10), {"axis": "X"}),
                },
                attrs={
                    "flag_values": [0, 1, 2],
                    "flag_meanings": "low medium high",
                },
            ),
        },
    )


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(
            "variables=temperature&style=raster/viridis&colorscalerange=-3,3",
            id="continuous_vertical_viridis",
        ),
        pytest.param(
            "variables=temperature&style=raster/plasma&colorscalerange=-10,10"
            "&width=400&height=80&vertical=false",
            id="continuous_horizontal_plasma",
        ),
        pytest.param(
            "variables=temperature&style=raster/viridis&colorscalerange=0,1"
            "&belowmincolor=transparent&abovemaxcolor=%23ff0000",
            id="continuous_extend_both",
        ),
        pytest.param("variables=category&style=raster/default", id="discrete_default"),
        pytest.param(
            "variables=temperature&style=raster/viridis&colorscalerange=-3,3"
            "&background_color=%23222222&text_color=white",
            id="dark_theme",
        ),
        pytest.param(
            "variables=temperature&style=raster/viridis&colorscalerange=-3,3"
            "&show_label=false",
            id="no_label",
        ),
    ],
)
def test_legend_endpoint_snapshot(legend_dataset, png_snapshot, params):
    """Snapshot legend images across continuous/discrete and orientations."""
    rest = xpublish.Rest({"d": legend_dataset}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)
    r = client.get(f"/datasets/d/tiles/legend?{params}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content == png_snapshot


def test_legend_endpoint_error_paths(legend_dataset):
    """Cover error branches in the legend endpoint."""
    rest = xpublish.Rest({"d": legend_dataset}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Missing variable -> 422
    r = client.get("/datasets/d/tiles/legend?variables=nope")
    assert r.status_code == 422
    assert "not found" in r.json()["detail"]

    # Invalid color value -> 422 from validator
    r = client.get(
        "/datasets/d/tiles/legend?variables=temperature&style=raster/viridis"
        "&colorscalerange=240,300&background_color=notacolor"
    )
    assert r.status_code == 422

    # Continuous variable without colorscalerange or valid_min/max -> 422
    no_range = xr.Dataset(
        {
            "x": xr.DataArray(
                np.zeros((10, 10), dtype="float32"),
                dims=["lat", "lon"],
                coords={
                    "lat": (["lat"], np.linspace(-90, 90, 10), {"axis": "Y"}),
                    "lon": (["lon"], np.linspace(-180, 180, 10), {"axis": "X"}),
                },
            )
        }
    )
    rest2 = xpublish.Rest({"d": no_range}, plugins={"tiles": TilesPlugin()})
    client2 = TestClient(rest2.app)
    r = client2.get("/datasets/d/tiles/legend?variables=x")
    assert r.status_code == 422
    assert "colorscalerange" in r.json()["detail"]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(
            "variables=temperature&style=raster/viridis&colorscalerange=-3,3"
            "&f=application/json",
            id="continuous_viridis",
        ),
        pytest.param(
            "variables=temperature&style=raster/plasma&colorscalerange=0,1"
            "&belowmincolor=transparent&abovemaxcolor=%23ff0000&f=json",
            id="continuous_extend_both",
        ),
        pytest.param(
            "variables=category&style=raster/default&f=json",
            id="discrete",
        ),
    ],
)
def test_legend_endpoint_json_snapshot(legend_dataset, snapshot, params):
    """JSON legend snapshots lock in the full color-stop structure."""
    from syrupy.extensions.json import JSONSnapshotExtension

    rest = xpublish.Rest({"d": legend_dataset}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)
    r = client.get(f"/datasets/d/tiles/legend?{params}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/json"
    assert r.json() == snapshot.use_extension(JSONSnapshotExtension)


def test_legend_endpoint_jpeg_and_flag_colors(png_snapshot):
    """JPEG output (with white fallback) + DiscreteData with flag_colors."""
    ds = xr.Dataset(
        {
            "land_cover": xr.DataArray(
                np.zeros((10, 10), dtype=np.int8),
                dims=["lat", "lon"],
                coords={
                    "lat": (["lat"], np.linspace(-90, 90, 10), {"axis": "Y"}),
                    "lon": (["lon"], np.linspace(-180, 180, 10), {"axis": "X"}),
                },
                attrs={
                    "flag_values": [1, 2, 3],
                    "flag_meanings": "forest grass urban",
                    "flag_colors": "#006600 #FAAA00 #888888",
                },
            ),
        }
    )
    rest = xpublish.Rest({"d": ds}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    r = client.get("/datasets/d/tiles/legend?variables=land_cover&f=image/jpeg")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content == png_snapshot


def test_tilejson_invalid_tile_matrix_set():
    """Test TileJSON endpoint returns 404 for invalid tile matrix set"""
    rest = xpublish.Rest({"air": xr.Dataset()}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get(
        "/datasets/air/tiles/InvalidTMS/tilejson.json"
        "?variables=air&style=raster/viridis&width=256&height=256"
    )
    assert response.status_code == 404
    assert "Tile matrix set not found" in response.json()["detail"]


def test_tilejson_zoom_range_within_spec_for_negative_zoom_tms():
    """CDB1GlobalGrid defines tile matrices from -10 upward, but TileJSON 3.0
    bounds minzoom and maxzoom to 0..30, so the advertised range is clamped."""
    ds = xr.Dataset(
        {
            "data": xr.DataArray(
                np.zeros((18, 36), dtype=np.float32),
                dims=["lat", "lon"],
                coords={
                    "lat": (["lat"], np.linspace(-85, 85, 18), {"axis": "Y"}),
                    "lon": (["lon"], np.linspace(-175, 175, 36), {"axis": "X"}),
                },
                attrs={"valid_min": 0, "valid_max": 1},
            ),
        }
    )
    rest = xpublish.Rest({"d": ds}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get(
        "/datasets/d/tiles/CDB1GlobalGrid/tilejson.json"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    tilejson = response.json()
    assert 0 <= tilejson["minzoom"] <= tilejson["maxzoom"] <= 30


def test_tilejson_missing_variables():
    """Test TileJSON endpoint handles validation errors for missing required fields"""
    rest = xpublish.Rest({"air": xr.Dataset()}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Test missing variables parameter (required field)
    response = client.get(
        "/datasets/air/tiles/WebMercatorQuad/tilejson.json"
        "?style=raster/viridis&width=256&height=256"
    )
    assert response.status_code == 422
    # Check that validation error mentions missing variables field
    detail = response.json()["detail"]
    assert any(error.get("loc") == ["query", "variables"] for error in detail)


def test_tilejson_bounds_normalized_from_0_360_global():
    """TileJSON bounds should normalize 0..360 longitudes to [-180, 180]."""
    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(90, 180),
                dims=["lat", "lon"],
                coords={
                    "lat": (
                        ["lat"],
                        np.linspace(-90, 90, 90),
                        {"axis": "Y", "standard_name": "latitude"},
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(0, 360, 180),
                        {"axis": "X", "standard_name": "longitude"},
                    ),
                },
            ),
        }
    )

    rest = xpublish.Rest({"globe": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    resp = client.get(
        "/datasets/globe/tiles/WebMercatorQuad/tilejson.json"
        "?variables=temperature&style=raster/viridis&width=256&height=256&f=png"
    )
    assert resp.status_code == 200
    tj = resp.json()
    assert tj["bounds"][0] == -180.0
    assert tj["bounds"][2] == 180.0


def test_tilejson_bounds_dateline_crossing_0_360():
    """For dateline-crossing 0..360 datasets, use full world longitudes in TileJSON."""
    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(10, 20),
                dims=["lat", "lon"],
                coords={
                    "lat": (
                        ["lat"],
                        np.linspace(10, -10, 10),
                        {"axis": "Y", "standard_name": "latitude"},
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(10, 350, 20),
                        {"axis": "X", "standard_name": "longitude"},
                    ),
                },
            ),
        }
    )

    rest = xpublish.Rest({"cross": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    resp = client.get(
        "/datasets/cross/tiles/WebMercatorQuad/tilejson.json"
        "?variables=temperature&style=raster/viridis&width=256&height=256&f=png"
    )
    assert resp.status_code == 200
    tj = resp.json()
    bounds = tj.get("bounds")
    if bounds is not None:
        assert bounds[0] == -180.0
        assert bounds[2] == 180.0


def test_selection_method_dsl():
    ds = IFS.create()
    t0 = ds.time.data[0]
    ds = ds.reindex(time=pd.date_range(t0, periods=ds.sizes["time"] + 3, freq="6h"))

    rest = xpublish.Rest({"ifs": ds}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)
    resp = client.get(
        "/datasets/ifs/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&time=nearest::2000-01-01T04:00"
        "&style=raster/viridis&width=256&height=256&f=png"
    )
    assert resp.status_code == 200

    resp = client.get(
        "/datasets/ifs/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&time=nearest::2000-01-01T04:00&step=3h"
        "&style=raster/viridis&width=256&height=256&f=png"
    )
    assert resp.status_code == 200


def test_tilejson_bounds_with_decreasing_lat_lon():
    """Bounds should normalize correctly when lat and lon coords decrease."""
    data = xr.Dataset(
        {
            "scalar": ((), 0, {"foo": "bar"}),
            "temperature": xr.DataArray(
                np.random.randn(90, 180),
                dims=["lat", "lon"],
                coords={
                    "lat": (
                        ["lat"],
                        np.linspace(90, -90, 90),
                        {"axis": "Y", "standard_name": "latitude"},
                    ),
                    "lon": (
                        ["lon"],
                        np.linspace(0, 360, 180, endpoint=False),
                        {"axis": "X", "standard_name": "longitude"},
                    ),
                },
            ),
        }
    )

    rest = xpublish.Rest({"dec": data}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    resp = client.get(
        "/datasets/dec/tiles/WebMercatorQuad/tilejson.json"
        "?variables=temperature&style=raster/viridis&width=256&height=256&f=png"
    )
    assert resp.status_code == 200
    tj = resp.json()
    bounds = tj.get("bounds")
    if bounds is not None:
        assert bounds == [-180.0, -90.0, 180.0, 90.0]


def test_colormap_tile_endpoint(xpublish_client):
    """Test that tiles can be generated with custom colormap using raster/custom style."""
    from urllib.parse import quote

    colormap = {"0": "#ff0000", "255": "#0000ff"}  # Red to blue
    colormap_json = json.dumps(colormap)
    colormap_encoded = quote(colormap_json)

    # Must specify style=raster/custom when using colormap
    url = (
        f"/datasets/air/tiles/WebMercatorQuad/0/0/0"
        f"?variables=air&width=256&height=256&style=raster/custom&colormap={colormap_encoded}"
    )
    response = xpublish_client.get(url)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    # Verify it's a valid PNG image
    image_data = io.BytesIO(response.content)
    img = Image.open(image_data)
    assert img.format == "PNG"
    assert img.size == (256, 256)

    # Test that invalid colormap keys are rejected
    bad_colormap = {"0": "#ff0000", "2": "#0000ff"}
    colormap_encoded = quote(json.dumps(bad_colormap))
    url = (
        f"/datasets/air/tiles/WebMercatorQuad/0/0/0"
        f"?variables=air&width=256&height=256&style=raster/custom&colormap={colormap_encoded}"
    )
    response = xpublish_client.get(url)
    assert response.status_code == 422


def test_colormap_with_style_parameter_succeeds(xpublish_client):
    """Test that colormap requires raster/custom style, other styles return 422."""
    from urllib.parse import quote

    colormap = {"0": "#ff0000", "255": "#0000ff"}
    colormap_json = json.dumps(colormap)
    colormap_encoded = quote(colormap_json)

    # Test that colormap with raster/custom succeeds
    response = xpublish_client.get(
        f"/datasets/air/tiles/WebMercatorQuad/0/0/0"
        f"?variables=air&width=256&height=256&colormap={colormap_encoded}&style=raster/custom"
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    # Verify it's a valid PNG image
    image_data = io.BytesIO(response.content)
    img = Image.open(image_data)
    assert img.format == "PNG"
    assert img.size == (256, 256)

    # Test that colormap with raster/viridis fails with 422
    response = xpublish_client.get(
        f"/datasets/air/tiles/WebMercatorQuad/0/0/0"
        f"?variables=air&width=256&height=256&colormap={colormap_encoded}&style=raster/viridis"
    )
    assert response.status_code == 422

    # Test that colormap with raster/default fails with 422
    response = xpublish_client.get(
        f"/datasets/air/tiles/WebMercatorQuad/0/0/0"
        f"?variables=air&width=256&height=256&colormap={colormap_encoded}&style=raster/default"
    )
    assert response.status_code == 422


def test_geozarr_multiscale_tiles():
    """Test tiles plugin works with GeoZarr multiscale DataTree."""
    tree = GEOZARR_MULTISCALE.create()
    rest = xpublish.Rest({"pyramid": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Tiles list
    response = client.get("/datasets/pyramid/tiles/")
    assert response.status_code == 200
    data = response.json()
    assert "tilesets" in data and len(data["tilesets"]) >= 1
    tileset = data["tilesets"][0]
    assert "layers" in tileset
    layer_ids = [layer["id"] for layer in tileset["layers"]]
    assert "data" in layer_ids

    # Tileset metadata
    response = client.get("/datasets/pyramid/tiles/WebMercatorQuad")
    assert response.status_code == 200

    # TileJSON
    response = client.get(
        "/datasets/pyramid/tiles/WebMercatorQuad/tilejson.json"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    tilejson = response.json()
    assert "tiles" in tilejson
    assert "{z}" in tilejson["tiles"][0]

    # High zoom should use finest level (level "0")
    high_zoom = 15
    response = client.get(
        f"/datasets/pyramid/tiles/WebMercatorQuad/{high_zoom}/16/15"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["X-Multiscale-Level"] == "0"

    # Low zoom should use coarsest level (level "2")
    low_zoom = 0
    response = client.get(
        f"/datasets/pyramid/tiles/WebMercatorQuad/{low_zoom}/0/0"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    assert response.headers["X-Multiscale-Level"] == "2"


def test_native_at_root_multiscale_tiles():
    """Test tiles plugin works with native-at-root multiscale DataTree."""
    tree = NATIVE_AT_ROOT_MULTISCALE.create()
    rest = xpublish.Rest({"native_root": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Tiles list
    response = client.get("/datasets/native_root/tiles/")
    assert response.status_code == 200
    data = response.json()
    assert "tilesets" in data and len(data["tilesets"]) >= 1
    tileset = data["tilesets"][0]
    layer_ids = [layer["id"] for layer in tileset["layers"]]
    assert "data" in layer_ids

    # TileJSON
    response = client.get(
        "/datasets/native_root/tiles/WebMercatorQuad/tilejson.json"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200

    # High zoom should use finest level (root)
    high_zoom = 15
    response = client.get(
        f"/datasets/native_root/tiles/WebMercatorQuad/{high_zoom}/16/15"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["X-Multiscale-Level"] == "root"

    # Low zoom should use coarsest level (level "1")
    low_zoom = 0
    response = client.get(
        f"/datasets/native_root/tiles/WebMercatorQuad/{low_zoom}/0/0"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    assert response.headers["X-Multiscale-Level"] == "1"


def _overview_with_foreign_coordinates_attr(path: Path) -> xr.DataTree:
    wkt = pyproj.CRS.from_epsg(4326).to_wkt()

    def level(n: int, suffix: str) -> xr.Dataset:
        res = 180 / n
        y, x = f"y{suffix}", f"x{suffix}"
        return xr.Dataset(
            {
                "mask": (
                    ("year", y, x),
                    np.ones((2, n, 2 * n), dtype="uint8"),
                    {"grid_mapping": "spatial_ref", "coordinates": "year y x"},
                ),
                "spatial_ref": (
                    (),
                    0,
                    {
                        "crs_wkt": wkt,
                        "GeoTransform": f"-180.0 {res} 0.0 90.0 0.0 {-res}",
                    },
                ),
            },
            coords={
                y: (y, 90 - (np.arange(n) + 0.5) * res, {"standard_name": "latitude"}),
                x: (
                    x,
                    -180 + (np.arange(2 * n) + 0.5) * res,
                    {"standard_name": "longitude"},
                ),
            },
            attrs={"spatial:transform": [res, 0.0, -180.0, 0.0, -res, 90.0]},
        )

    root = level(64, "").assign_coords(year=("year", [2020, 2021]))
    xr.DataTree.from_dict({"/": root, "4x": level(16, "_4x")}).to_zarr(
        path, mode="w", consolidated=False
    )
    return xr.open_datatree(path, engine="zarr", consolidated=False)


def test_foreign_coordinates_attr_on_overview_returns_422(tmp_path):
    """An overview whose `coordinates` attr names the root's x/y is a client error that names the attr."""
    tree = _overview_with_foreign_coordinates_attr(tmp_path / "tree.zarr")
    rest = xpublish.Rest({"foreign_coords": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    listing = client.get("/datasets/foreign_coords/tiles/")
    tile = client.get(
        "/datasets/foreign_coords/tiles/WebMercatorQuad/0/0/0"
        "?variables=mask&width=256&height=256&colorscalerange=0,1"
    )

    for response in (listing, tile):
        assert response.status_code == 422
        assert "coordinates='year y x'" in response.json()["detail"]


def test_tilejson_minzoom_uses_coarsest_level():
    """Test that tilejson minzoom is calculated from the coarsest overview level.

    For multiscale datasets, minzoom should be based on the coarsest (lowest
    resolution) overview level, not the finest. This enables low-zoom rendering
    since coarse overviews have fewer pixels per tile and won't hit TileTooBigError.
    """
    tree = GEOZARR_MULTISCALE.create()
    rest = xpublish.Rest({"pyramid": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get(
        "/datasets/pyramid/tiles/WebMercatorQuad/tilejson.json"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    tilejson = response.json()

    # For GEOZARR_MULTISCALE with 64x64 native and 4x downsampled coarsest level,
    # minzoom should be 0 (the coarsest 16x16 level can render at any zoom).
    # If minzoom were calculated from the finest level, it would be higher.
    assert tilejson["minzoom"] == 0


def test_tilejson_unrenderable_tms_returns_422():
    """A TMS with no renderable zoom is a client error with a reason, not a 500."""
    ds = create_global_dataset(lat_ascending=False, nlat=181, nlon=361)
    ds.foo.encoding["preferred_chunks"] = {"latitude": 10, "longitude": 10}
    rest = xpublish.Rest({"polar": ds}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    _MIN_ZOOM_CACHE.clear()
    with config.set(max_renderable_size=20_000, minzoom_polar_cutoff=90):
        bad = client.get(
            "/datasets/polar/tiles/CanadianNAD83_LCC/tilejson.json?variables=foo&width=256&height=256"
        )
        good = client.get(
            "/datasets/polar/tiles/WebMercatorQuad/tilejson.json?variables=foo&width=256&height=256"
        )
    _MIN_ZOOM_CACHE.clear()
    assert bad.status_code == 422
    assert "CanadianNAD83_LCC" in bad.json()["detail"]
    assert good.status_code == 200


def test_pole_tile_at_minzoom_returns_413():
    """minzoom leaves pole tiles out; requesting one is still refused as too big."""
    ds = create_global_dataset(lat_ascending=False, nlat=181, nlon=361)
    ds.foo.encoding["preferred_chunks"] = {"latitude": 10, "longitude": 10}
    rest = xpublish.Rest({"polar": ds}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)
    tms = morecantile.tms.get("CanadianNAD83_LCC")

    _MIN_ZOOM_CACHE.clear()
    # the pole tile reads one 10-row chunk band over all longitudes: 16 kB
    with config.set(max_renderable_size=10_000):
        tilejson = client.get(
            "/datasets/polar/tiles/CanadianNAD83_LCC/tilejson.json"
            "?variables=foo&width=256&height=256"
        )
        assert tilejson.status_code == 200
        z = tilejson.json()["minzoom"]
        tile = tms.tile(0, 90, z)
        response = client.get(
            f"/datasets/polar/tiles/CanadianNAD83_LCC/{z}/{tile.y}/{tile.x}"
            "?variables=foo&width=256&height=256"
        )
    _MIN_ZOOM_CACHE.clear()
    assert response.status_code == 413


@pytest.mark.parametrize(
    "strategy,expected_level",
    [
        ("nearest", "0"),
        ("coarser", "1"),
        ("finer", "0"),
    ],
)
def test_overview_selection_strategy_query_param(strategy, expected_level):
    """The query param overrides which overview a tile is rendered from."""
    tree = GEOZARR_MULTISCALE.create()
    rest = xpublish.Rest({"pyramid": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    # Zoom 7 tiles sit between the 0.01° and 0.02° levels, closer to 0.01°
    response = client.get(
        "/datasets/pyramid/tiles/WebMercatorQuad/7/43/60"
        f"?variables=data&width=256&height=256&overview_selection_strategy={strategy}"
    )
    assert response.status_code == 200
    assert response.headers["X-Multiscale-Level"] == expected_level


def test_overview_selection_strategy_invalid():
    tree = GEOZARR_MULTISCALE.create()
    rest = xpublish.Rest({"pyramid": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get(
        "/datasets/pyramid/tiles/WebMercatorQuad/7/43/60"
        "?variables=data&width=256&height=256&overview_selection_strategy=bogus"
    )
    assert response.status_code == 422
    assert "overview_selection_strategy" in response.text


@pytest.mark.parametrize(
    "zoom,tile_row,tile_col,expected_level",
    [
        # Zoom 7: tile ~2.8° each, data (0.64°) fills ~23% - uses finest level
        pytest.param(7, 43, 60, "0", id="zoom7_finest"),
        # Zoom 5: tile ~11° each, uses coarsest level
        pytest.param(5, 10, 15, "2", id="zoom5_coarsest"),
    ],
)
def test_geozarr_multiscale_snapshot(
    png_snapshot, zoom, tile_row, tile_col, expected_level
):
    """Snapshot test for GeoZarr multiscale tiles at different zoom levels."""
    tree = GEOZARR_MULTISCALE.create()
    rest = xpublish.Rest({"pyramid": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get(
        f"/datasets/pyramid/tiles/WebMercatorQuad/{zoom}/{tile_row}/{tile_col}"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    assert response.headers["X-Multiscale-Level"] == expected_level
    assert response.content == png_snapshot


@pytest.mark.parametrize(
    "zoom,tile_row,tile_col,expected_level",
    [
        # Zoom 7: tile ~2.8° each, data (0.64°) fills ~23% - uses finest level (root)
        pytest.param(7, 43, 60, "root", id="zoom7_root"),
        # Zoom 5: tile ~11° each, uses coarsest overview
        pytest.param(5, 10, 15, "1", id="zoom5_overview1"),
    ],
)
def test_native_at_root_multiscale_snapshot(
    png_snapshot, zoom, tile_row, tile_col, expected_level
):
    """Snapshot test for native-at-root multiscale tiles at different zoom levels."""
    tree = NATIVE_AT_ROOT_MULTISCALE.create()
    rest = xpublish.Rest({"native_root": tree}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)

    response = client.get(
        f"/datasets/native_root/tiles/WebMercatorQuad/{zoom}/{tile_row}/{tile_col}"
        "?variables=data&width=256&height=256"
    )
    assert response.status_code == 200
    assert response.headers["X-Multiscale-Level"] == expected_level
    assert response.content == png_snapshot


def test_rotated_pole_dataset_is_reported_as_not_tileable():
    rest = xpublish.Rest(
        {"rotated": create_rotated_pole_dataset()},
        plugins={"tiles": TilesPlugin()},
    )
    client = TestClient(rest.app)

    response = client.get(
        "/datasets/rotated/tiles/WebMercatorQuad/tilejson.json"
        "?variables=temp&style=raster/viridis&width=256&height=256&colorscalerange=0,1"
    )
    assert response.status_code == 422
    assert "Rotated pole grids are not supported" in response.json()["detail"]

    response = client.get("/datasets/rotated/tiles/")
    assert response.status_code == 422
    assert (
        "No variables in this dataset can be drawn on a map" in response.json()["detail"]
    )


@pytest.fixture(scope="module")
def rgb_client():
    rest = xpublish.Rest({"rgb": RGB.create()}, plugins={"tiles": TilesPlugin()})
    return TestClient(rest.app)


def test_rgb_tile_endpoint(rgb_client):
    """``raster/rgb`` over HTTP; the tile carries real colour."""
    r = rgb_client.get(
        "/datasets/rgb/tiles/WebMercatorQuad/0/0/0"
        "?variables=foo&style=raster/rgb&width=256&height=256"
    )
    assert r.status_code == 200, r.text
    arr = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))
    assert arr.shape == (256, 256, 4)
    assert (arr[..., 3] == 255).all()
    # red ramps west -> east
    assert arr[128, 250, 0] > arr[128, 5, 0]


def test_rgb_variant_error_responses(rgb_client):
    # rgb variant on a variable without a band dim
    r = rgb_client.get(
        "/datasets/rgb/tiles/WebMercatorQuad/0/0/0"
        "?variables=foo&style=raster/rgb&width=256&height=256&rgb=red"
    )
    assert r.status_code == 422
    assert "needs a dimension named" in r.json()["detail"]

    # colormap variant with a band selector works
    r = rgb_client.get(
        "/datasets/rgb/tiles/WebMercatorQuad/0/0/0"
        "?variables=foo&style=raster/viridis&width=256&height=256&colorscalerange=0,1&rgb=red"
    )
    assert r.status_code == 200, r.text

    # no legend for true colour
    r = rgb_client.get("/datasets/rgb/tiles/legend?variables=foo&style=raster/rgb")
    assert r.status_code == 422
    assert "has no legend" in r.json()["detail"]
    r = rgb_client.get("/datasets/rgb/tiles/legend?variables=foo&style=raster/rgb&f=json")
    assert r.status_code == 422


def test_rgb_style_advertised(rgb_client):
    """``rgb`` is listed first among each renderer's variants, right after default."""
    styles = rgb_client.get("/datasets/rgb/tiles/WebMercatorQuad").json()["styles"]
    ids = [s["id"] for s in styles]
    for style in ("raster", "polygons"):
        assert ids.index(f"{style}/rgb") == ids.index(f"{style}/default") + 1


def test_rgb_style_not_advertised_without_band_dim():
    """A dataset with no ``band``/``rgb`` dim of size 3 leaves ``rgb`` out."""
    rest = xpublish.Rest({"ifs": IFS.create()}, plugins={"tiles": TilesPlugin()})
    client = TestClient(rest.app)
    styles = client.get("/datasets/ifs/tiles/WebMercatorQuad").json()["styles"]
    assert not any(s["id"].endswith("/rgb") for s in styles)


POLYGONS_ONLY_DATASETS = [
    FEATURES_POLYGONS,
    CUBED_SPHERE,
    GLOBAL_HEALPIX_L3,
    GLOBAL_HEALPIX_CUBE_L3,
]


@pytest.fixture(params=POLYGONS_ONLY_DATASETS, ids=lambda d: d.name)
def polygons_only_client(request):
    rest = xpublish.Rest(
        {"polys": request.param.create()}, plugins={"tiles": TilesPlugin()}
    )
    return TestClient(rest.app)


def test_polygons_only_grid_default_style(polygons_only_client):
    client = polygons_only_client
    r = client.get(
        "/datasets/polys/tiles/WebMercatorQuad/0/0/0"
        "?variables=foo&width=256&height=256&colorscalerange=0,100"
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    Image.open(io.BytesIO(r.content)).verify()

    r = client.get(
        "/datasets/polys/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&width=256&height=256"
    )
    assert r.status_code == 200, r.text
    (url,) = r.json()["tiles"]
    assert "style=polygons/default" in url

    r = client.get("/datasets/polys/tiles/legend?variables=foo&colorscalerange=0,100")
    assert r.status_code == 200, r.text


def test_polygons_only_grid_raster_style_is_422(polygons_only_client):
    r = polygons_only_client.get(
        "/datasets/polys/tiles/WebMercatorQuad/0/0/0"
        "?variables=foo&style=raster/default&width=256&height=256&colorscalerange=0,100"
    )
    assert r.status_code == 422, r.text
    assert "only supports style='polygons'" in r.json()["detail"]


POLYS_TILE = (
    "/datasets/polys/tiles/WebMercatorQuad/0/0/0"
    "?variables=foo&width=256&height=256&colorscalerange=0,100"
)


def test_polygons_edgecolor(polygons_only_client):
    plain = polygons_only_client.get(POLYS_TILE)
    edged = polygons_only_client.get(f"{POLYS_TILE}&edgecolor=default&edgewidth=2")
    assert plain.status_code == 200, plain.text
    assert edged.status_code == 200, edged.text
    assert plain.content != edged.content


@pytest.mark.parametrize(
    "extra,match",
    [
        pytest.param("&style=raster/default&edgecolor=red", "edgecolor", id="raster"),
        pytest.param("&edgecolor=notacolor", "Invalid color", id="bad-color"),
        pytest.param("&edgecolor=extend", "Invalid color", id="extend"),
        pytest.param("&edgecolor=red&edgewidth=0", "edgewidth", id="width-0"),
        pytest.param("&edgecolor=red&edgewidth=6", "edgewidth", id="width-6"),
    ],
)
def test_edgecolor_422(xpublish_client, extra, match):
    r = xpublish_client.get(
        "/datasets/air/tiles/WebMercatorQuad/0/0/0"
        f"?variables=air&width=256&height=256{extra}"
    )
    assert r.status_code == 422, r.text
    assert match in r.text


def test_tilejson_edgecolor(polygons_only_client):
    r = polygons_only_client.get(
        "/datasets/polys/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&width=256&height=256&edgecolor=default&edgewidth=2"
    )
    assert r.status_code == 200, r.text
    body = r.json()
    (url,) = body["tiles"]
    assert "edgecolor=%23ffffff80&edgewidth=2" in url
    assert "edgecolor" not in body["legend"]


def test_tilejson_edgecolor_raster_is_422(xpublish_client):
    r = xpublish_client.get(
        "/datasets/air/tiles/WebMercatorQuad/tilejson.json"
        "?variables=air&width=256&height=256&edgecolor=red"
    )
    assert r.status_code == 422, r.text
    assert "edgecolor" in r.text


def test_polygons_only_grid_mvt(polygons_only_client):
    r = polygons_only_client.get(f"{POLYS_TILE}&f=mvt")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == MVT_MEDIA_TYPE
    features = mapbox_vector_tile.decode(r.content)["foo"]["features"]
    assert features
    assert all(set(f["properties"]) == {"value", "color"} for f in features)


def test_mvt_defaults_to_polygons_style(xpublish_client):
    tile = "/datasets/air/tiles/WebMercatorQuad/2/1/1?variables=air&width=256&height=256"
    r = xpublish_client.get(f"{tile}&f={MVT_MEDIA_TYPE}")
    assert r.status_code == 200, r.text
    assert mapbox_vector_tile.decode(r.content)["air"]["features"]

    r = xpublish_client.get(f"{tile}&f=mvt&style=raster/default")
    assert r.status_code == 422, r.text
    assert "polygons" in r.json()["detail"]


def test_mvt_errors_are_not_rendered(xpublish_client):
    r = xpublish_client.get(
        "/datasets/air/tiles/WebMercatorQuad/0/0/0"
        "?variables=nope&width=256&height=256&f=mvt&render_errors=true"
    )
    assert r.status_code == 422, r.text
    assert r.headers["content-type"] == "application/json"


def test_tilejson_mvt(xpublish_client):
    # air defaults to raster; vector tiles default to polygons
    r = xpublish_client.get(
        "/datasets/air/tiles/WebMercatorQuad/tilejson.json"
        "?variables=air&width=256&height=256&f=mvt"
    )
    assert r.status_code == 200, r.text
    body = r.json()
    (url,) = body["tiles"]
    assert "f=mvt" in url and "style=polygons/default" in url
    assert body["vector_layers"] == [
        {"id": "air", "fields": {"value": "Number", "color": "String"}}
    ]


def test_polygons_custom_colormap_png(polygons_only_client):
    r = polygons_only_client.get(
        f"{POLYS_TILE}&style=polygons/custom&colormap={CUSTOM_COLORMAP}"
    )
    assert r.status_code == 200, r.text
    rgba = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))
    painted = rgba[rgba[..., 3] == 255][:, :3]
    assert painted.size
    assert (painted == painted[:, :1]).all()


def test_polygons_custom_colormap_mvt(polygons_only_client):
    r = polygons_only_client.get(
        f"{POLYS_TILE}&style=polygons/custom&colormap={CUSTOM_COLORMAP}&f=mvt"
    )
    assert r.status_code == 200, r.text
    features = mapbox_vector_tile.decode(r.content)["foo"]["features"]
    colors = {f["properties"]["color"] for f in features}
    assert colors
    assert all(c[1:3] == c[3:5] == c[5:7] for c in colors)


def mvt_links(layer):
    return [link for link in layer["links"] if link["type"] == MVT_MEDIA_TYPE]


def test_advertised_mvt_links_resolve_without_size(polygons_only_client):
    base = "http://testserver/datasets/polys/tiles/"
    tilesets = polygons_only_client.get(base).json()["tilesets"]
    tileset = next(t for t in tilesets if "WebMercatorQuad" in t["title"])
    assert MVT_MEDIA_TYPE in tileset["mediaTypes"]
    links = [link for layer in tileset["layers"] for link in mvt_links(layer)]
    assert links

    for link in links:
        assert link["rel"] == "item" and link["templated"]
        assert "width" not in link["href"] and "height" not in link["href"]
        url = urllib.parse.urljoin(base, link["href"]).format(
            tileMatrix=0, tileRow=0, tileCol=0
        )
        r = polygons_only_client.get(url)
        assert r.status_code == 200, (url, r.text)
        assert r.headers["content-type"] == MVT_MEDIA_TYPE


def test_tilesets_have_no_vector_twin(xpublish_client):
    tilesets = xpublish_client.get("/datasets/air/tiles/").json()["tilesets"]
    assert tilesets
    assert {t["dataType"] for t in tilesets} == {"map"}
    tms_ids = [t["title"].rsplit(" - ", 1)[-1] for t in tilesets]
    assert len(tms_ids) == len(set(tms_ids))
    for tileset in tilesets:
        (self_link,) = (link for link in tileset["links"] if link["rel"] == "self")
        assert not self_link["href"].startswith("./vector/")


def test_vector_tileset_endpoint_removed(xpublish_client):
    r = xpublish_client.get("/datasets/air/tiles/vector/WebMercatorQuad")
    assert r.status_code == 404, r.text


def test_layers_link_mvt_only_when_polygon_capable(xpublish_client):
    (tileset, *_) = xpublish_client.get("/datasets/air/tiles/").json()["tilesets"]
    assert MVT_MEDIA_TYPE in tileset["mediaTypes"]
    (layer,) = tileset["layers"]
    rels = [(link["rel"], link["type"]) for link in layer["links"]]
    assert rels == [
        ("item", "image/png"),
        ("ogc-rel:legend", "image/png"),
        ("item", MVT_MEDIA_TYPE),
    ]
    (mvt,) = mvt_links(layer)
    png = layer["links"][0]
    assert mvt["href"] == f"{png['href']}&f=mvt"


def test_polar_layers_have_no_mvt_link():
    rest = xpublish.Rest({"radar": RADAR.create()}, plugins={"tiles": TilesPlugin()})
    tilesets = TestClient(rest.app).get("/datasets/radar/tiles/").json()["tilesets"]
    assert tilesets
    for tileset in tilesets:
        assert MVT_MEDIA_TYPE not in tileset["mediaTypes"]
        for layer in tileset["layers"]:
            assert not mvt_links(layer)


@pytest.mark.parametrize("f", ["mvt", MVT_MEDIA_TYPE])
def test_mvt_without_width_height(xpublish_client, f):
    r = xpublish_client.get(
        f"/datasets/air/tiles/WebMercatorQuad/2/1/1?variables=air&f={f}"
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == MVT_MEDIA_TYPE
    assert mapbox_vector_tile.decode(r.content)["air"]["features"]


def test_tilejson_mvt_without_width_height(xpublish_client):
    r = xpublish_client.get(
        "/datasets/air/tiles/WebMercatorQuad/tilejson.json?variables=air&f=mvt"
    )
    assert r.status_code == 200, r.text
    (url,) = r.json()["tiles"]
    assert "width=512&height=512" in url
    path = urllib.parse.urlsplit(url.format(z=2, y=1, x=1))
    r = xpublish_client.get(f"{path.path}?{path.query}")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == MVT_MEDIA_TYPE


@pytest.mark.parametrize("endpoint", ["0/0/0", "tilejson.json"])
def test_image_tiles_require_width_height(xpublish_client, endpoint):
    r = xpublish_client.get(
        f"/datasets/air/tiles/WebMercatorQuad/{endpoint}?variables=air"
    )
    assert r.status_code == 422, r.text
    assert {tuple(e["loc"]) for e in r.json()["detail"]} == {
        ("query", "width"),
        ("query", "height"),
    }


def test_conformance_declares_mvt(xpublish_client):
    conforms = xpublish_client.get("/tiles/conformance").json()["conformsTo"]
    assert "http://www.opengis.net/spec/ogcapi-tiles-1/1.0/conf/mvt" in conforms


@pytest.fixture
def points_client():
    rest = xpublish.Rest(
        {"points": FEATURES_POINTS.create()}, plugins={"tiles": TilesPlugin()}
    )
    return TestClient(rest.app)


POINTS_TILE = (
    "/datasets/points/tiles/WebMercatorQuad/0/0/0"
    "?variables=foo&width=256&height=256&colorscalerange=0,100"
)


def _opaque_pixels(content: bytes) -> int:
    return int(
        (np.asarray(Image.open(io.BytesIO(content)).convert("RGBA"))[..., 3] > 0).sum()
    )


def test_points_grid_default_style(points_client):
    r = points_client.get(POINTS_TILE)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert _opaque_pixels(r.content)

    r = points_client.get(
        "/datasets/points/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&width=256&height=256"
    )
    assert r.status_code == 200, r.text
    (url,) = r.json()["tiles"]
    assert "style=points/default" in url

    r = points_client.get(
        "/datasets/points/tiles/legend?variables=foo&colorscalerange=0,100"
    )
    assert r.status_code == 200, r.text

    styles = points_client.get("/datasets/points/tiles/WebMercatorQuad").json()["styles"]
    assert {s["id"].split("/")[0] for s in styles} == {"points"}


@pytest.mark.parametrize("style", ["raster/default", "polygons/default"])
def test_points_grid_other_style_is_422(points_client, style):
    r = points_client.get(f"{POINTS_TILE}&style={style}")
    assert r.status_code == 422, r.text
    assert "only supports style='points'" in r.json()["detail"]


def test_points_markersize(points_client):
    small = points_client.get(f"{POINTS_TILE}&markersize=3")
    large = points_client.get(f"{POINTS_TILE}&markersize=15")
    assert small.status_code == large.status_code == 200
    assert _opaque_pixels(small.content) < _opaque_pixels(large.content)


@pytest.mark.parametrize("markersize", [0, 65])
def test_points_markersize_out_of_range_is_422(points_client, markersize):
    r = points_client.get(f"{POINTS_TILE}&markersize={markersize}")
    assert r.status_code == 422, r.text
    assert "markersize" in r.text


def test_tilejson_markersize(points_client):
    r = points_client.get(
        "/datasets/points/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&width=256&height=256&markersize=9"
    )
    assert r.status_code == 200, r.text
    (url,) = r.json()["tiles"]
    assert "markersize=9" in url


def test_points_grid_mvt(points_client):
    r = points_client.get(f"{POINTS_TILE}&f=mvt")
    assert r.status_code == 200, r.text
    features = mapbox_vector_tile.decode(r.content)["foo"]["features"]
    assert {f["geometry"]["type"] for f in features} == {"Point", "MultiPoint"}

    r = points_client.get(
        "/datasets/points/tiles/WebMercatorQuad/tilejson.json"
        "?variables=foo&width=256&height=256&f=mvt"
    )
    assert r.status_code == 200, r.text
    (url,) = r.json()["tiles"]
    assert "f=mvt" in url and "style=points/default" in url
    assert "markersize" not in url


def test_points_layers_link_mvt(points_client):
    base = "http://testserver/datasets/points/tiles/"
    (tileset, *_) = points_client.get(base).json()["tilesets"]
    assert MVT_MEDIA_TYPE in tileset["mediaTypes"]
    assert {s["id"].split("/")[0] for s in tileset["styles"]} == {"points"}
    for layer in tileset["layers"]:
        (link,) = mvt_links(layer)
        url = urllib.parse.urljoin(base, link["href"]).format(
            tileMatrix=0, tileRow=0, tileCol=0
        )
        r = points_client.get(url)
        assert r.status_code == 200, (url, r.text)
        assert r.headers["content-type"] == MVT_MEDIA_TYPE
