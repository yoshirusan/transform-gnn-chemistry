"""Exp 007: add CHGNet charge->discharge energy physics (set V) to the best
LightGBM feature sets.  dE_per_Na is an independent GNN voltage surrogate
(corr -0.45 with the DFT label), not the label itself."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, oxi_features, struct_features, rich_features, chgnet_energy_features
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
B, _ = cached("B_oxi", lambda: oxi_features(docs))
C, _ = cached("C_struct", lambda: struct_features(docs))
R, _ = cached("R_rich", lambda: rich_features(docs, df))
V, _ = cached("V_phys", lambda: chgnet_energy_features(docs))


def lgbm(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03,
                                           num_leaves=15, min_child_samples=10,
                                           subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.7, reg_lambda=1.0,
                                           random_state=0, verbose=-1)).fit(Xtr, ytr)


for name, X in [
    ("007a_abcrv_lgbm", np.hstack([A, B, C, R, V])),
    ("007b_arv_lgbm",   np.hstack([A, R, V])),
]:
    run_experiment(name, X, lgbm, df=df, model_tag="LGBM",
                   notes="add CHGNet dE-per-Na physics set V")
