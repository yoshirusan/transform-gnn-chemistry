"""Exp 002: baseline feature sets under evaluate.py.
A = composition (ref), B = +oxidation states, C = +structure (host), D = both.
Same GBM as 001.  Rule-4 test per set vs 001."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, oxi_features, struct_features
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

df, docs = load_electrodes()
A, An = cached("A_comp", lambda: comp_features(df))
B, Bn = cached("B_oxi", lambda: oxi_features(docs))
C, Cn = cached("C_struct", lambda: struct_features(docs))
import numpy as np
SETS = {
    "002a_comp":        A,
    "002b_comp_oxi":    np.hstack([A, B]),
    "002c_comp_struct": np.hstack([A, C]),
    "002d_comp_oxi_struct": np.hstack([A, B, C]),
}

def make_model(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                   learning_rate=0.05, subsample=0.8,
                                                   random_state=0)).fit(Xtr, ytr)

for name, X in SETS.items():
    run_experiment(name, X, make_model, df=df, model_tag="GBM",
                   notes="feature-set ladder vs 001_comp_gbm")