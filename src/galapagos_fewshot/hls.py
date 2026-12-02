"""Sentinel-2 MSI -> Landsat 8/9 OLI bandpass adjustment (HLS).

Coefficients transcribed from https://hls.gsfc.nasa.gov/bandpass-adjustment/
(accessed 2026-12-01). Applied as OLI_like = slope * MSI + offset, reflectance in 0-1.
NIR uses MSI band 8A (OLI band 5). Sentinel-2C is not covered by that table.

The same numbers are hard-coded in src/gee/export_islas.js; test_hls.py checks
that both files agree.
"""
import numpy as np

# Order: blue, green, red, nir (8A), swir1 (B11), swir2 (B12)
MSI_BANDS = ("B2", "B3", "B4", "B8A", "B11", "B12")

HLS_COEFFS = {
    "Sentinel-2A": {
        "slope": (0.9778, 1.0053, 0.9765, 0.9983, 0.9987, 1.003),
        "offset": (-0.004, -0.0009, 0.0009, -0.0001, -0.0011, -0.0012),
    },
    "Sentinel-2B": {
        "slope": (0.9778, 1.0075, 0.9761, 0.9966, 1.000, 0.9867),
        "offset": (-0.004, -0.0008, 0.001, 0.000, -0.0003, 0.0004),
    },
}


def msi_to_oli(msi, spacecraft):
    """Adjust MSI reflectance (bands first, 0-1) to OLI-like reflectance."""
    if spacecraft not in HLS_COEFFS:
        raise KeyError(f"No HLS coefficients for {spacecraft!r}")
    c = HLS_COEFFS[spacecraft]
    msi = np.asarray(msi, dtype=np.float64)
    shape = (len(c["slope"]),) + (1,) * (msi.ndim - 1)
    slope = np.asarray(c["slope"]).reshape(shape)
    offset = np.asarray(c["offset"]).reshape(shape)
    return slope * msi + offset
