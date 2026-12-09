"""Exp 003: rich structure features (set R: BVS, Ewald, Na-site env, discharge
diffs) added to the exp-002 ladders.  Same GBM as 001/002.  Rule-4 vs best."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, oxi_features, struct_features, rich_features
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
B, _ = cached("B_oxi", lambda: oxi_features(docs))
C, _ = cached("C_struct", lambda: struct_features(docs))
R, Rn = cached("R_rich", lambda: rich_features(docs, df))

SETS = {
    "003a_comp_rich":         np.hstack([A, R]),
    "003b_comp_oxi_rich":     np.hstack([A, B, R]),
    "003c_comp_struct_rich":  np.hstack([A, C, R]),
    "003d_comp_oxi_struct_rich": np.hstack([A, B, C, R]),
}

def make_model(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                   learning_rate=0.05, subsample=0.8,
                                                   random_state=0)).fit(Xtr, ytr)

for name, X in SETS.items():
    run_experiment(name, X, make_model, df=df, model_tag="GBM",
                   notes="rich structure set R vs 002 ladder")
