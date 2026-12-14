"""Fold-local calibration of CHGNet insertion energies with a host-only fallback."""
import numpy as np
from pymatgen.core import Composition
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_lib import comp_features, oxi_features, struct_features, TMSET


def host_features(df, docs):
    """Descriptors available even if the discharged structure is missing."""
    loading = []
    for doc in docs:
        row = []
        for side in ("charge", "discharge"):
            comp = Composition(doc["formula_" + side])
            tm = sum(n for el, n in comp.items() if el.symbol in TMSET)
            row.append(comp["Na"] / tm if tm else np.nan)
        loading.append([*row, row[1] - row[0]])
    return np.column_stack((comp_features(df)[0], oxi_features(docs)[0],
                            struct_features(docs)[0], loading))


def host_model(X, y):
    trees = ExtraTreesRegressor(n_estimators=128, random_state=0, n_jobs=1)
    boost = GradientBoostingRegressor(n_estimators=200, learning_rate=0.04,
                                      max_depth=3, subsample=0.8, random_state=0)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=30))
    return make_pipeline(SimpleImputer(strategy="median"),
                         VotingRegressor([("trees", trees), ("boost", boost), ("ridge", ridge)])
                         ).fit(X, y)


class InsertionModel:
    """Use a fixed metal reference or estimate a constant from the training fold.

    First column is minus the predicted insertion energy. NaN selects fallback.
    """

    def __init__(self, reference=None):
        self.reference = reference

    def fit(self, X, y):
        paired = np.isfinite(X[:, 0])
        if self.reference is None and not paired.any():
            raise ValueError("Calibration requires at least one valid endpoint pair")
        self.offset_ = (np.median(y[paired] - X[paired, 0])
                        if self.reference is None else self.reference)
        self.fallback_ = host_model(X[:, 1:], y)
        return self

    def predict(self, X):
        p = X[:, 0] + self.offset_
        missing = ~np.isfinite(X[:, 0])
        if missing.any():
            p[missing] = self.fallback_.predict(X[missing, 1:])
        return p


def calibrated_model(X, y):
    return InsertionModel().fit(X, y)
