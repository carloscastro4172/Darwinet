import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from galapagos_fewshot.plots import plot_pareto, plot_clusters, plot_cluster_counts


def test_pareto_marks_chosen_and_handles_empty_front():
    rows = [dict(noise=0.2, dbcv_rel=0.7, feasible=True, pareto=True, chosen=True),
            dict(noise=0.4, dbcv_rel=0.5, feasible=True, pareto=False, chosen=False)]
    fig = plot_pareto(rows)
    assert isinstance(fig, matplotlib.figure.Figure)
    assert np.allclose(fig.axes[0].collections[-1].get_offsets(), [[0.2, 0.7]])
    empty = plot_pareto([])
    assert isinstance(empty, matplotlib.figure.Figure)
    plt.close('all')


def test_cluster_map_and_counts():
    labels = np.array([[0, 1], [1, -1]])
    fig = plot_clusters(labels)
    assert np.array_equal(fig.axes[0].images[0].get_array(), labels)
    counts = plot_cluster_counts([{'cluster': 0, 'n': 1}, {'cluster': 1, 'n': 2}])
    assert [bar.get_height() for bar in counts.axes[0].patches] == [1, 2]
    plt.close('all')
