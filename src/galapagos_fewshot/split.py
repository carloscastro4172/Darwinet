"""Spatial block partitions shared by every model and by both sensors.

Blocks are squares of `block_m` metres anchored at the CRS origin, so a
Landsat (30 m) and a Sentinel-2 (10 m) grid in the same CRS get the same
block for the same ground location. Each block's partition depends only on
(seed, block indices), never on which other blocks exist in the scene.
"""
import numpy as np

TRAIN, VAL, TEST = 0, 1, 2
NAMES = {TRAIN: "train", VAL: "val", TEST: "test"}


def pixel_centers(shape, transform):
    h, w = shape
    cols = np.arange(w) + 0.5
    rows = np.arange(h) + 0.5
    x = transform.c + transform.a * cols
    y = transform.f + transform.e * rows
    return np.meshgrid(x, y)


def block_indices(shape, transform, block_m):
    x, y = pixel_centers(shape, transform)
    return np.floor(x / block_m).astype(np.int64), np.floor(y / block_m).astype(np.int64)


def _block_uniform(bx, by, seed):
    ss = np.random.SeedSequence([seed, int(bx) + 2**31, int(by) + 2**31])
    return np.random.default_rng(ss).random()


def partition_map(shape, transform, block_m, seed=0, fractions=(0.6, 0.2, 0.2)):
    """(H, W) int8 with TRAIN / VAL / TEST per pixel."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    bx, by = block_indices(shape, transform, block_m)
    block_id = bx * 1_000_003 + by
    _, first, inv = np.unique(block_id.ravel(), return_index=True, return_inverse=True)
    fx, fy = bx.ravel()[first], by.ravel()[first]
    u = np.array([_block_uniform(kx, ky, seed) for kx, ky in zip(fx, fy)])
    cut = np.cumsum(fractions)
    part = np.searchsorted(cut, u, side="right").clip(0, 2).astype(np.int8)
    return part[inv.ravel()].reshape(shape), block_id


def stratified_by_block(candidates, block_id, n, rng):
    """Sample up to n flat indices from `candidates`, spread evenly over blocks."""
    if n >= candidates.size:
        return np.sort(candidates)
    blocks = block_id.ravel()[candidates]
    order = rng.permutation(candidates.size)
    cand, blk = candidates[order], blocks[order]
    # rank of each pixel inside its block, then take the lowest ranks first
    srt = np.argsort(blk, kind="stable")
    blk_sorted = blk[srt]
    starts = np.r_[0, np.flatnonzero(np.diff(blk_sorted)) + 1]
    rank = np.empty(cand.size, dtype=np.int64)
    for s, e in zip(starts, np.r_[starts[1:], cand.size]):
        rank[srt[s:e]] = np.arange(e - s)
    pick = np.argsort(rank, kind="stable")[:n]
    return np.sort(cand[pick])
