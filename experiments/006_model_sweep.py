"""Exp 006: model-class sweep on the winning rich feature set.  Tree ensembles
(LightGBM / ExtraTrees / RandomForest) can capture interactions a single GBM
misses.  All preprocessing fit in-fold."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, oxi_features, struct_features, rich_features
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
import lightgbm as lgb

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
B, _ = cached("B_oxi", lambda: oxi_features(docs))
C, _ = cached("C_struct", lambda: struct_features(docs))
R, _ = cached("R_rich", lambda: rich_features(docs, df))

AR = np.hstack([A, R])
ABCR = np.hstack([A, B, C, R])


def lgbm(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03,
                                           num_leaves=15, min_child_samples=10,
                                           subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.7, reg_lambda=1.0,
                                           random_state=0, verbose=-1)).fit(Xtr, ytr)


def et(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesRegressor(n_estimators=700, max_features=0.3,
                                             min_samples_leaf=2, n_jobs=-1,
                                             random_state=0)).fit(Xtr, ytr)


def rf(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=700, max_features=0.3,
                                               min_samples_leaf=2, n_jobs=-1,
                                               random_state=0)).fit(Xtr, ytr)


for name, X, mk, tag in [
    ("006a_ar_lgbm",    AR,   lgbm, "LGBM"),
    ("006b_ar_et",      AR,   et,   "ExtraTrees"),
    ("006c_ar_rf",      AR,   rf,   "RandomForest"),
    ("006d_abcr_lgbm",  ABCR, lgbm, "LGBM"),
]:
    run_experiment(name, X, mk, df=df, model_tag=tag,
                   notes="model-class sweep on rich feature set")
