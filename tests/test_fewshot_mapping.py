import numpy as np

from galapagos_fewshot.mapping import hard_macro_labels, map_clusters, soft_macro_labels


def test_majority_mapping_and_hard_labels():
    clusters = np.array([0, 0, 0, 1, 1, 1, 2, -1])
    refs = np.array([1, 1, 0, 2, 2, 1, -1, 0])
    mapping, table = map_clusters(clusters, refs, n_clusters=3)
    np.testing.assert_array_equal(mapping, [1, 2, -1])
    np.testing.assert_array_equal(table[['ref_0', 'ref_1', 'ref_2']],
                                  [[1, 2, 0], [0, 1, 2], [0, 0, 0]])
    np.testing.assert_allclose(table['purity'], [2 / 3, 2 / 3, 0])
    np.testing.assert_array_equal(hard_macro_labels(np.array([0, 1, 2, -1]), mapping),
                                  [1, 2, -1, -1])


def test_soft_labels_normalize_mapped_memberships():
    membership = np.array([[0.2, 0.3, 0.4, 0.1], [0, 0, 0, 1]])
    result = soft_macro_labels(membership, np.array([0, 1, 0, -1]))
    np.testing.assert_allclose(result[0], [2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(result[0].sum(), 1)
    assert np.isnan(result[1]).all()
