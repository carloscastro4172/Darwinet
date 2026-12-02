import numpy as np
import pytest

from galapagos_fewshot.metrics import accuracy_metrics, kappa_from_confusion


def test_accuracy_metrics_hand_calculated():
    truth = [0, 0, 0, 1, 1, 1, 2, 2]
    predicted = [0, 0, 1, 0, 1, 2, 2, 2]
    result = accuracy_metrics(truth, predicted)
    assert result['n'] == 8
    assert result['confusion'] == [[2, 1, 0], [1, 1, 1], [0, 0, 2]]
    assert result['oa'] == pytest.approx(5 / 8)
    np.testing.assert_allclose(result['f1_per_class'], [2 / 3, 2 / 5, 4 / 5])
    assert result['f1_macro'] == pytest.approx(28 / 45)
    assert result['f1_macro_land'] == pytest.approx(8 / 15)
    assert result['kappa'] == pytest.approx(19 / 43)
    assert kappa_from_confusion(result['confusion']) == pytest.approx(19 / 43)


def test_kappa_perfect_and_chance_agreement():
    assert kappa_from_confusion([[3, 0], [0, 2]]) == pytest.approx(1)
    assert kappa_from_confusion([[1, 1], [1, 1]]) == pytest.approx(0)
