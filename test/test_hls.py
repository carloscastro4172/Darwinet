"""The HLS coefficients in Python and in the GEE export script are the same numbers."""
import re

import numpy as np
import pytest

from conftest import ROOT
from galapagos_fewshot import hls

JS = ROOT / "src" / "gee" / "export_islas.js"


def js_coeffs(text):
    out = {}
    for sc in ("Sentinel-2A", "Sentinel-2B"):
        m = re.search(r"'%s':\s*\{slope:\s*\[([^\]]+)\],\s*offset:\s*\[([^\]]+)\]" % sc, text)
        if not m:
            raise ValueError(f"{sc} not found in JS")
        out[sc] = {"slope": tuple(float(v) for v in m.group(1).split(",")),
                   "offset": tuple(float(v) for v in m.group(2).split(","))}
    return out


def test_js_matches_python():
    assert js_coeffs(JS.read_text()) == hls.HLS_COEFFS


def test_failure_control_one_digit_changed():
    text = JS.read_text().replace("0.9765", "0.9756", 1)
    assert js_coeffs(text) != hls.HLS_COEFFS


def test_transcribed_values_spot_check():
    # https://hls.gsfc.nasa.gov/bandpass-adjustment/ : Red S2A 0.9765 / 0.0009, SWIR2 S2B 0.9867 / 0.0004
    assert hls.HLS_COEFFS["Sentinel-2A"]["slope"][2] == 0.9765
    assert hls.HLS_COEFFS["Sentinel-2A"]["offset"][2] == 0.0009
    assert hls.HLS_COEFFS["Sentinel-2B"]["slope"][5] == 0.9867
    assert hls.HLS_COEFFS["Sentinel-2B"]["offset"][5] == 0.0004


def test_msi_to_oli_linear():
    x = np.full((6, 2, 2), 0.2)
    y = hls.msi_to_oli(x, "Sentinel-2A")
    assert y[2, 0, 0] == pytest.approx(0.9765 * 0.2 + 0.0009)
    with pytest.raises(KeyError):
        hls.msi_to_oli(x, "Sentinel-2C")
