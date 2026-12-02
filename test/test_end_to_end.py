"""run_stage1.py on a synthetic island (software check only, not a research result)."""
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "src"))
import make_synthetic  # noqa: E402
from galapagos_fewshot import split  # noqa: E402

FAST = ["--pop", "12", "--gens", "5", "--min-clusters", "4", "--n-discovery", "1500", "--n-train", "6000",
        "--n-val", "2000", "--epochs", "20", "--no-maps"]


def run(scene, out):
    subprocess.run([sys.executable, str(ROOT / "src" / "run_stage1.py"), "--scene", str(scene),
                    "--out", str(out)] + FAST, check=True, capture_output=True)
    return json.loads((out / "metrics.json").read_text())


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    a, _ = make_synthetic.make((240, 320), seed=1)
    make_synthetic.write(d / "ok.tif", a)
    # failure control: reference fractions scrambled in space, spectra untouched
    b = a.copy()
    rng = np.random.default_rng(0)
    perm = rng.permutation(a.shape[1] * a.shape[2])
    b[8:11] = a[8:11].reshape(3, -1)[:, perm].reshape(3, *a.shape[1:])
    make_synthetic.write(d / "scrambled.tif", b)
    # failure control: soil and vegetation swapped in the reference of the TEST blocks only.
    # A pipeline that scores against the reference must collapse here; one that scored
    # against its own teacher would not notice.
    c = a.copy()
    t = make_synthetic.from_origin(200010.0, 9920010.0, 30.0, 30.0)
    part, _ = split.partition_map(a.shape[1:], t, 1920.0, seed=0)
    test_px = part == split.TEST
    c[8, test_px], c[9, test_px] = a[9, test_px], a[8, test_px]
    make_synthetic.write(d / "swapped_test.tif", c)
    return d


def test_pipeline_runs_and_reports(scenes, tmp_path):
    m = run(scenes / "ok.tif", tmp_path / "ok")
    r = m["results"]
    assert set(r) == {"teacher_hdbscan", "mlp", "knn", "xgboost"}
    assert r["mlp"]["params"] == 2755
    assert r["mlp"]["f1_macro"] > 0.9
    assert len(m["scene"]["sha256"]) == 64 and m["code"]["sha256"]


def test_failure_control_scrambled_reference(scenes, tmp_path):
    m = run(scenes / "scrambled.tif", tmp_path / "bad")
    assert m["results"]["mlp"]["f1_macro"] < 0.6


def test_failure_control_reference_swapped_in_test_blocks(scenes, tmp_path):
    m = run(scenes / "swapped_test.tif", tmp_path / "swap")
    assert m["results"]["mlp"]["f1_macro_land"] < 0.3


def test_transfer_runs_on_shifted_island(scenes, tmp_path):
    run(scenes / "ok.tif", tmp_path / "src")
    a, _ = make_synthetic.make((240, 320), seed=2, shift=0.08)
    make_synthetic.write(tmp_path / "target.tif", a)
    subprocess.run([sys.executable, str(ROOT / "src" / "run_transfer.py"), "--source-run",
                    str(tmp_path / "src"), "--scene", str(tmp_path / "target.tif"), "--out",
                    str(tmp_path / "tr"), "--shots", "10", "--repeats", "2", "--epochs", "50"],
                   check=True, capture_output=True)
    rep = json.loads((tmp_path / "tr" / "transfer.json").read_text())
    assert set(rep["zero_shot"]) == {"teacher_hdbscan", "mlp", "knn", "xgboost"}
    import pandas as pd
    fs = pd.read_csv(tmp_path / "tr" / "fewshot_runs.csv")
    assert len(fs) == 2 * (3 + 2)          # repeats x (3 MLP modes + KNN + XGBoost)
    assert (fs.n_train == 30).all()
