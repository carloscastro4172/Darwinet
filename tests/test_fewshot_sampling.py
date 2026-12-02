import numpy as np
import pytest

# fewshot.py importa torch (extra "deep", etapa 3 en adelante); se omite si falta.
sample_k_per_class = pytest.importorskip('galapagos_fewshot.fewshot', reason='requiere torch (extra deep)').sample_k_per_class


def test_samples_k_unique_indices_per_class_reproducibly():
    labels = np.repeat(np.arange(3), 5)
    selected = sample_k_per_class(labels, 3, np.random.default_rng(42))
    repeated = sample_k_per_class(labels, 3, np.random.default_rng(42))
    np.testing.assert_array_equal(selected, repeated)
    assert len(np.unique(selected)) == 9
    np.testing.assert_array_equal(np.bincount(labels[selected], minlength=3), [3, 3, 3])


def test_samples_all_available_when_class_is_short():
    labels = np.array([0, 0, 0, 1, 2, 2])
    selected = sample_k_per_class(labels, 2, np.random.default_rng(1))
    assert len(np.unique(selected)) == 5
    np.testing.assert_array_equal(np.bincount(labels[selected], minlength=3), [2, 1, 2])
