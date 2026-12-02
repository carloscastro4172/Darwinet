"""Loading the GEE exports and building masks and reference labels.

Expected GeoTIFF band order (see src/gee/export_islas.js):
  blue, green, red, nir, swir1, swir2   reflectance x 10000, -32768 = no data
  n_obs                                 valid observations in the median
  land                                  1 land (SRTM > 0), 0 sea
  f_soil, f_veg, f_water                ESA WorldCover macro-class fraction x 100
"""
from dataclasses import dataclass

import numpy as np
import rasterio
from scipy import ndimage

from . import BANDS, NODATA

N_BANDS = len(BANDS)


@dataclass
class Scene:
    refl: np.ndarray        # (6, H, W) float32, 0-1, NaN = no data
    n_obs: np.ndarray       # (H, W) int
    land: np.ndarray        # (H, W) bool
    frac: np.ndarray        # (3, H, W) float32, 0-1, NaN = no data
    transform: object
    crs: object
    path: str = ""

    @property
    def shape(self):
        return self.land.shape

    @property
    def res(self):
        return abs(self.transform.a)


def load_scene(path):
    with rasterio.open(path) as src:
        a = src.read()
        transform, crs = src.transform, src.crs
    if a.shape[0] != 11:
        raise ValueError(f"{path}: expected 11 bands, found {a.shape[0]}")
    refl = a[:N_BANDS].astype(np.float32)
    refl[a[:N_BANDS] == NODATA] = np.nan
    refl /= 10000.0
    frac = a[8:11].astype(np.float32)
    frac[a[8:11] == NODATA] = np.nan
    frac /= 100.0
    return Scene(refl=refl, n_obs=a[6].astype(np.int32), land=a[7] == 1,
                 frac=frac, transform=transform, crs=crs, path=str(path))


def valid_mask(scene):
    """Pixels with all six bands present and at least one observation."""
    return np.all(np.isfinite(scene.refl), axis=0) & (scene.n_obs > 0)


def coastal_zone(land, res, buffer_m):
    """Land plus a strip of sea within `buffer_m` of the coast."""
    if buffer_m <= 0:
        return land.copy()
    dist = ndimage.distance_transform_edt(~land) * res
    return land | (dist <= buffer_m)


def reference_labels(scene, purity=0.9):
    """Macro-class from WorldCover fractions; -1 where mixed or missing.

    Sea pixels outside the SRTM land mask are already water in the export
    (WorldCover leaves the open sea unmapped).
    """
    f = scene.frac
    ok = np.all(np.isfinite(f), axis=0)
    fz = np.where(np.isfinite(f), f, -1.0)
    lab = np.argmax(fz, axis=0).astype(np.int8)
    top = np.max(fz, axis=0)
    lab[~ok | (top < purity)] = -1
    return lab


def pixels(scene, mask):
    """(n, 6) reflectance of the pixels in `mask`, plus their flat indices."""
    idx = np.flatnonzero(mask.ravel())
    X = scene.refl.reshape(N_BANDS, -1)[:, idx].T
    return X, idx


def save_like(path, arr, scene, dtype="int16", nodata=-1):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    profile = dict(driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                   count=arr.shape[0], dtype=dtype, crs=scene.crs,
                   transform=scene.transform, nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype))
