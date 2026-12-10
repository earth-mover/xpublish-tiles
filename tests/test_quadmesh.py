import datashader as dsh
import datashader.transfer_functions as tf
import matplotlib as mpl
import numpy as np
import pytest
import triangular

import xarray as xr
from xpublish_tiles.render.shade import shade_linear


def _grid(
    rng: np.random.Generator,
    n: int,
    lo: float,
    hi: float,
    *,
    even: bool,
    descending: bool,
    dtype,
) -> np.ndarray:
    if even:
        coord = np.linspace(lo, hi, n)
    else:
        steps = rng.uniform(0.5, 1.5, n)
        coord = lo + (hi - lo) * np.cumsum(steps) / steps.sum()
    coord = coord.astype(dtype)
    return coord[::-1].copy() if descending else coord


def _case(
    seed: int,
) -> tuple[xr.DataArray, tuple[float, float], tuple[float, float], int, int]:
    rng = np.random.default_rng(seed)
    dtype = (np.float32, np.float64)[int(rng.integers(2))]
    ny, nx = (int(v) for v in rng.integers(2, 300, size=2))
    x = _grid(
        rng,
        nx,
        -180.0,
        180.0,
        even=bool(rng.random() < 0.6),
        descending=bool(rng.random() < 0.2),
        dtype=dtype,
    )
    y = _grid(
        rng,
        ny,
        -60.0,
        85.0,
        even=bool(rng.random() < 0.6),
        descending=bool(rng.random() < 0.4),
        dtype=dtype,
    )
    values = rng.normal(size=(ny, nx)).astype(
        (np.float32, np.float64)[int(rng.integers(2))]
    )
    values[rng.random(values.shape) < 0.1] = np.nan
    width, height = (int(v) for v in rng.choice([64, 256, 512], size=2))
    x0 = float(rng.uniform(-200, 150))
    y0 = float(rng.uniform(-70, 60))
    x_range = (x0, x0 + float(rng.uniform(0.5, 400)))
    y_range = (y0, y0 + float(rng.uniform(0.2, 160)))
    da = xr.DataArray(values, dims=("lat", "lon"), coords={"lat": y, "lon": x}, name="v")
    return da, x_range, y_range, width, height


@pytest.mark.parametrize("seed", range(300))
def test_quadmesh_mean_matches_datashader(seed: int) -> None:
    da, x_range, y_range, width, height = _case(seed)
    ours = triangular.quadmesh_mean(
        da.values, da.lon.values, da.lat.values, x_range, y_range, width, height
    )
    canvas = dsh.Canvas(
        plot_width=width, plot_height=height, x_range=x_range, y_range=y_range
    )
    theirs = canvas.quadmesh(da, x="lon", y="lat").values
    np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("seed", range(40))
def test_shade_linear_matches_datashader(seed: int) -> None:
    rng = np.random.default_rng(seed)
    agg = rng.normal(size=(int(rng.integers(1, 64)), int(rng.integers(1, 64))))
    agg[rng.random(agg.shape) < 0.2] = np.nan
    span = tuple(sorted(rng.uniform(-2, 2, size=2)))
    cmap = mpl.colormaps.get_cmap(rng.choice(["viridis", "PuBuGn", "Blues", "RdBu_r"]))
    theirs = np.asarray(
        tf.shade(
            xr.DataArray(agg, dims=("y", "x")), cmap=cmap, how="linear", span=span
        ).to_pil(origin="upper")
    )
    np.testing.assert_array_equal(shade_linear(agg, cmap, span), theirs)


def test_shade_linear_all_nan_is_transparent() -> None:
    rgba = shade_linear(np.full((4, 5), np.nan), mpl.colormaps["viridis"], (0, 1))
    assert rgba.shape == (4, 5, 4)
    assert not rgba.any()
