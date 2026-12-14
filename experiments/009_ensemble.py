"""Exp 009: variance-reduction ensemble on the best feature set (A+B+C+R+V).
VotingRegressor fits each base learner on the full in-fold training data and
averages predictions (no internal CV), so no extra leakage."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, oxi_features, struct_features, rich_features, chgnet_energy_features
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
import lightgbm as lgb

def make_model(Xtr, ytr):
    lgbm = make_pipeline(SimpleImputer(strategy="median"),
                         lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03,
                                           num_leaves=15, min_child_samples=10,
                                           subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.7, reg_lambda=1.0,
                                           random_state=0, verbose=-1, n_jobs=1))
    gbm = make_pipeline(SimpleImputer(strategy="median"),
                        GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                                  learning_rate=0.03, subsample=0.8,
                                                  random_state=0))
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          Ridge(alpha=3.0))
    return VotingRegressor([("lgb", lgbm), ("gbm", gbm), ("ridge", ridge)]).fit(Xtr, ytr)


if __name__ == "__main__":
    df, docs = load_electrodes()
    A, _ = cached("A_comp", lambda: comp_features(df))
    B, _ = cached("B_oxi", lambda: oxi_features(docs))
    C, _ = cached("C_struct", lambda: struct_features(docs))
    R, _ = cached("R_rich", lambda: rich_features(docs, df))
    V, _ = cached("V_phys", lambda: chgnet_energy_features(docs))
    X = np.hstack([A, B, C, R, V])
    run_experiment("009_abcrv_vote", X, make_model, df=df, model_tag="Vote(LGBM,GBM,Ridge)",
                   notes="equal-weight ensemble on best features")
