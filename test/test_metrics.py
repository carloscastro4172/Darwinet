"""Metrics reproduce the base report (Submission_2_Final_Report.pdf, Table 2 and eqs. 7-8)."""
import numpy as np
import pytest

from galapagos_fewshot import metrics

# Rows = reference, columns = predicted (soil/rock, vegetation, water). Report Table 2.
BASE_CM = [[999, 0, 1], [91, 908, 1], [18, 0, 982]]


def _expand(cm):
    yt, yp = [], []
    for i, row in enumerate(cm):
        for j, n in enumerate(row):
            yt += [i] * n
            yp += [j] * n
    return np.array(yt), np.array(yp)


def test_reproduces_base_report_oa_kappa():
    yt, yp = _expand(BASE_CM)
    m = metrics.accuracy_metrics(yt, yp)
    assert round(m["oa"], 4) == 0.9630
    assert round(m["kappa"], 4) == 0.9445
    assert round(metrics.kappa_from_confusion(BASE_CM), 4) == 0.9445
    # Report Table 3 F1 per class: 0.9478, 0.9518, 0.9899
    assert [round(v, 4) for v in m["f1_per_class"]] == [0.9478, 0.9518, 0.9899]


def test_failure_control_changed_cell_changes_kappa():
    bad = [row[:] for row in BASE_CM]
    bad[1][0], bad[1][1] = 191, 808   # 100 more vegetation pixels called soil
    assert round(metrics.kappa_from_confusion(bad), 4) != 0.9445


def test_land_only_ignores_water_rows():
    yt = np.array([0, 0, 1, 1, 2, 2])
    yp = np.array([0, 0, 1, 1, 0, 0])   # water wrong, land perfect
    m = metrics.accuracy_metrics(yt, yp)
    assert m["f1_macro_land"] == pytest.approx(1.0)
    assert m["f1_macro"] < 1.0
