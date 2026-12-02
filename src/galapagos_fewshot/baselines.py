"""Tabular rivals trained on the same pixels and the same HDBSCAN-derived labels."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def make_knn(k=5):
    # Scaled, unlike the GEE smileKNN of the base report (see serie_mensual_galapagos.js note 3).
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


class EncodedXGB:
    """XGBClassifier that accepts any subset of the class ids (XGBoost needs 0..k-1)."""

    def __init__(self, **kw):
        self.model = XGBClassifier(**kw)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.model.fit(X, np.searchsorted(self.classes_, y))
        return self

    def predict(self, X):
        return self.classes_[np.asarray(self.model.predict(X)).astype(int)]

    def get_booster(self):
        return self.model.get_booster()


def make_xgb(seed=0, n_estimators=300, max_depth=6, learning_rate=0.1):
    return EncodedXGB(n_estimators=n_estimators, max_depth=max_depth,
                      learning_rate=learning_rate, tree_method="hist",
                      random_state=seed, n_jobs=-1)


def complexity_knn(pipe):
    """Stored numbers: every training sample's features (KNN has no weights)."""
    knn = pipe[-1]
    return int(knn.n_samples_fit_ * knn.n_features_in_)


def complexity_xgb(model):
    """Total tree nodes (split + leaf) across the ensemble."""
    return int(model.get_booster().trees_to_dataframe().shape[0])
