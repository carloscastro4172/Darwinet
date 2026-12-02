"""Synthetic island in the same GeoTIFF format as the GEE export.

FOR SOFTWARE TESTS ONLY. Nothing computed on these files is a research result.

  python src/make_synthetic.py --out /tmp/syn_source.tif --seed 1
  python src/make_synthetic.py --out /tmp/syn_target.tif --seed 2 --shift 0.08
"""
import argparse

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

# Endmember reflectances (blue, green, red, nir, swir1, swir2), rough textbook shapes.
ENDMEMBERS = {
    "dark_basalt":  (0.045, 0.055, 0.060, 0.080, 0.090, 0.080),
    "light_soil":   (0.090, 0.120, 0.150, 0.210, 0.300, 0.260),
    "dense_forest": (0.025, 0.055, 0.030, 0.380, 0.170, 0.075),
    "dry_shrub":    (0.050, 0.080, 0.080, 0.250, 0.250, 0.170),
    "sea":          (0.050, 0.045, 0.025, 0.012, 0.006, 0.004),
}
CLASS_OF = {"dark_basalt": 0, "light_soil": 0, "dense_forest": 1, "dry_shrub": 1, "sea": 2}


def smooth_noise(shape, sigma, rng):
    z = ndimage.gaussian_filter(rng.standard_normal(shape), sigma)
    return (z - z.mean()) / (z.std() + 1e-9)


def make(shape=(360, 480), seed=1, shift=0.0, label_noise=0.03):
    rng = np.random.default_rng(seed)
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H / 2, W / 2
    ang = rng.uniform(0, np.pi)
    u = ((xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)) / (0.40 * W)
    v = (-(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)) / (0.28 * H)
    r = np.hypot(u, v) + 0.12 * smooth_noise(shape, 12, rng)
    land = r < 1.0
    height = np.clip(1.0 - r, 0, None) + 0.15 * smooth_noise(shape, 8, rng)

    # material map
    wet = height + 0.35 * smooth_noise(shape, 10, rng) + 0.3 * (u > 0)  # one side wetter
    mat = np.full(shape, "sea", dtype=object)
    mat[land & (wet >= 0.45)] = "dense_forest"
    mat[land & (wet < 0.45) & (wet >= 0.20)] = "dry_shrub"
    soil = land & (wet < 0.20)
    light = smooth_noise(shape, 6, rng) > 0.3
    mat[soil & light] = "light_soil"
    mat[soil & ~light] = "dark_basalt"

    names = list(ENDMEMBERS)
    onehot = np.stack([(mat == n).astype(float) for n in names])
    frac_mat = np.stack([ndimage.gaussian_filter(o, 0.8) for o in onehot])  # mixed pixels
    frac_mat /= frac_mat.sum(0, keepdims=True)
    E = np.array([ENDMEMBERS[n] for n in names])            # (5, 6)
    refl = np.einsum("mhw,mb->bhw", frac_mat, E)
    refl *= 1.0 + 0.06 * smooth_noise(shape, 4, rng)[None]  # illumination/brightness
    refl += rng.normal(0, 0.004, refl.shape)
    if shift:
        gain = rng.normal(1.0, shift, (6, 1, 1))
        offset = rng.normal(0.0, shift / 8, (6, 1, 1))
        refl = refl * gain + offset

    # WorldCover-like reference: class fractions with some patchy label noise
    cls_frac = np.zeros((3,) + shape)
    for i, n in enumerate(names):
        cls_frac[CLASS_OF[n]] += frac_mat[i]
    flip = ndimage.gaussian_filter(rng.random(shape), 2) > np.quantile(
        ndimage.gaussian_filter(rng.random(shape), 2), 1 - label_noise)
    swapped = cls_frac[[1, 0, 2]]
    cls_frac = np.where(flip[None] & land[None], swapped, cls_frac)

    n_obs = np.where(land, rng.integers(3, 16, shape), rng.integers(5, 20, shape))
    cloud = smooth_noise(shape, 15, rng) > 2.2
    missing = cloud | (rng.random(shape) < 0.005)
    n_obs[missing] = 0

    a = np.zeros((11,) + shape, dtype=np.int16)
    a[:6] = np.round(refl * 10000).astype(np.int16)
    a[:6, missing] = -32768
    a[6] = n_obs
    a[7] = land
    a[8:11] = np.round(cls_frac * 100).astype(np.int16)
    return a, mat


def write(path, a, x0=200010.0, y0=9920010.0, res=30.0, crs="EPSG:32716"):
    profile = dict(driver="GTiff", height=a.shape[1], width=a.shape[2], count=a.shape[0],
                   dtype="int16", crs=crs, transform=from_origin(x0, y0, res, res),
                   compress="deflate")
    names = ["blue", "green", "red", "nir", "swir1", "swir2", "n_obs", "land",
             "f_soil", "f_veg", "f_water"]
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(a)
        for i, n in enumerate(names, 1):
            dst.set_band_description(i, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--width", type=int, default=480)
    args = ap.parse_args()
    a, _ = make((args.height, args.width), args.seed, args.shift)
    write(args.out, a)
    print("wrote", args.out)
