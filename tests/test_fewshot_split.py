import numpy as np
from affine import Affine

from galapagos_fewshot.split import block_indices, partition_map, stratified_by_block


def test_block_indices_use_pixel_centers_and_floor_negative_coordinates():
    bx, by = block_indices((2, 4), Affine(1, 0, -2, 0, -1, 2), 2)
    np.testing.assert_array_equal(bx, [[-1, -1, 0, 0], [-1, -1, 0, 0]])
    np.testing.assert_array_equal(by, [[0, 0, 0, 0], [0, 0, 0, 0]])


def test_partition_map_preserves_blocks_proportions_and_seed():
    shape = (80, 80)
    transform = Affine(1, 0, 0, 0, -1, 80)
    partitions, blocks = partition_map(shape, transform, 2, seed=42)
    repeated, repeated_blocks = partition_map(shape, transform, 2, seed=42)
    np.testing.assert_array_equal(partitions, repeated)
    np.testing.assert_array_equal(blocks, repeated_blocks)
    block_parts = []
    for block in np.unique(blocks):
        values = np.unique(partitions[blocks == block])
        assert values.size == 1
        block_parts.append(values[0])
    np.testing.assert_allclose(np.bincount(block_parts, minlength=3) / len(block_parts),
                               [0.6, 0.2, 0.2], atol=0.04)


def test_stratified_sampling_uses_distinct_blocks_when_possible():
    blocks = np.repeat(np.arange(5), 3)
    selected = stratified_by_block(np.arange(15), blocks, 5, np.random.default_rng(7))
    assert len(selected) == 5
    assert len(np.unique(selected)) == 5
    assert len(np.unique(blocks[selected])) == 5
