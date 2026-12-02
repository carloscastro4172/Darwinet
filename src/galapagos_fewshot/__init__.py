"""Few-shot land cover transfer across the Galápagos islands.

NSGA-II-HDBSCAN label discovery, distillation into a compact MLP, and
tabular baselines (KNN, XGBoost) evaluated on the same spatial partitions.
"""

BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")
CLASSES = ("soil_rock", "vegetation", "water")
NODATA = -32768

__version__ = "0.1.0"
