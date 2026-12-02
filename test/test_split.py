"""Spatial partitions agree across sensors and crops, and depend on the seed."""
import numpy as np
from rasterio.transform import from_origin

from galapagos_fewshot import split

X0, Y0 = 200010.0, 9920010.0


def test_landsat_and_s2_grids_agree():
    p30, _ = split.partition_map((300, 300), from_origin(X0, Y0, 30, 30), 1920, seed=3)
    p10, _ = split.partition_map((900, 900), from_origin(X0, Y0, 10, 10), 1920, seed=3)
    # the centre 10 m pixel of each 3x3 group lies in the same 30 m pixel
    assert np.array_equal(p10[1::3, 1::3], p30)


def test_crop_does_not_change_assignment():
    full, _ = split.partition_map((300, 300), from_origin(X0, Y0, 30, 30), 1920, seed=5)
    r0, c0 = 37, 81
    crop, _ = split.partition_map((120, 100), from_origin(X0 + c0 * 30, Y0 - r0 * 30, 30, 30),
                                  1920, seed=5)
    assert np.array_equal(crop, full[r0:r0 + 120, c0:c0 + 100])


def test_failure_control_seed_matters():
    t = from_origin(X0, Y0, 30, 30)
    a, _ = split.partition_map((300, 300), t, 1920, seed=1)
    b, _ = split.partition_map((300, 300), t, 1920, seed=2)
    assert not np.array_equal(a, b)


def test_blocks_are_whole():
    p, bid = split.partition_map((300, 300), from_origin(X0, Y0, 30, 30), 1920, seed=0)
    for b in np.unique(bid):
        assert np.unique(p[bid == b]).size == 1


def test_stratified_sample_spreads_over_blocks():
    rng = np.random.default_rng(0)
    p, bid = split.partition_map((300, 300), from_origin(X0, Y0, 30, 30), 1920, seed=0)
    cand = np.flatnonzero(p.ravel() == split.TRAIN)
    idx = split.stratified_by_block(cand, bid, 200, rng)
    assert len(idx) == 200 and len(np.unique(idx)) == 200
    per_block = np.bincount(np.unique(bid.ravel()[idx], return_inverse=True)[1])
    assert per_block.max() - per_block.min() <= 1


def test_assignment_varies_along_both_axes():
    # 40 x 40 blocks: rows and columns of blocks must each mix partitions
    p, _ = split.partition_map((40, 40), from_origin(X0, Y0, 1920, 1920), 1920, seed=0)
    assert all(np.unique(p[:, j]).size > 1 for j in range(5))
    assert all(np.unique(p[i, :]).size > 1 for i in range(5))
    share = np.bincount(p.ravel(), minlength=3) / p.size
    assert np.allclose(share, (0.6, 0.2, 0.2), atol=0.05)
