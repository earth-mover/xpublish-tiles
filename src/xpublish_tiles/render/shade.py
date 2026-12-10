"""datashader's linear shade, bit for bit, without its runtime compile."""

import numpy as np


def shade_linear(agg: np.ndarray, cmap, span: tuple) -> np.ndarray:
    """RGBA bytes of ``tf.shade(agg, cmap=cmap, how="linear", span=span)`` for a matplotlib colormap, row 0 first."""
    data = agg.copy()
    mask = np.isnan(data)
    if mask.all():
        return np.zeros((*data.shape, 4), dtype=np.uint8)
    offset = np.array(span, dtype=data.dtype)[0]
    np.clip(data, span[0], span[1], out=data, where=~mask)
    data -= offset
    with np.errstate(invalid="ignore", divide="ignore"):
        data = np.where(mask, np.nan, data)
        lo, hi = np.where(0, np.nan, [0, span[1] - span[0]])
        scaled = (data - lo) / (hi - lo)
    rgba = cmap(scaled, bytes=True)
    rgba[:, :, 3] = np.where(np.isnan(scaled), 0, 255).astype(np.uint8)
    return rgba
