"""Reading the GEE export format, reference labels and the coastal zone."""
import numpy as np
from rasterio.transform import from_origin

from galapagos_fewshot import data
import make_synthetic


def _scene(frac):
    frac = np.asarray(frac, dtype=np.float32).reshape(3, 1, -1)
    n = frac.shape[2]
    return data.Scene(refl=np.zeros((6, 1, n), np.float32), n_obs=np.ones((1, n)),
                      land=np.ones((1, n), bool), frac=frac,
                      transform=from_origin(0, 0, 30, 30), crs=None)


def test_reference_purity_threshold():
    f = np.array([[0.95, 0.6, np.nan, 0.0, 0.05],
                  [0.05, 0.4, np.nan, 0.0, 0.0],
                  [0.0, 0.0, np.nan, 1.0, 0.95]])
    lab = data.reference_labels(_scene(f), purity=0.9)
    assert lab.ravel().tolist() == [0, -1, -1, 2, 2]


def test_failure_control_lower_purity_accepts_mixed_pixel():
    f = np.array([[0.6], [0.4], [0.0]])
    assert data.reference_labels(_scene(f), purity=0.5).ravel().tolist() == [0]


def test_coastal_zone():
    land = np.zeros((1, 20), bool)
    land[0, 10:] = True
    z = data.coastal_zone(land, 30, 90)
    assert z[0].tolist() == [False] * 7 + [True] * 13


def test_load_scene_roundtrip(tmp_path):
    a, _ = make_synthetic.make((60, 80), seed=3)
    make_synthetic.write(tmp_path / "s.tif", a)
    sc = data.load_scene(tmp_path / "s.tif")
    nod = a[0] == -32768
    assert np.isnan(sc.refl[0][nod]).all()
    assert np.allclose(sc.refl[:, ~nod], a[:6, ~nod] / 10000.0)
    assert np.allclose(sc.frac, a[8:11] / 100.0)
    assert (data.valid_mask(sc) == (~nod & (a[6] > 0))).all()
