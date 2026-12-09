"""Exp 004: frozen pretrained CHGNet embeddings (set G) with in-fold PCA.
Leakage-safe: imputer/scaler/PCA are all fit inside each CV fold via the
pipeline.  Compares Ridge (PCA) and GBM on the embedding features."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, gnn_features
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
G, _ = cached("GNN_charge", lambda: gnn_features(docs, "charge"))

XAG = np.hstack([A, G])
XG = G


def ridge_model(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(n_components=40, random_state=0),
                         Ridge(alpha=1.0)).fit(Xtr, ytr)


def gbm_model(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                                   learning_rate=0.03, subsample=0.8,
                                                   random_state=0)).fit(Xtr, ytr)


for name, X, mk, tag in [
    ("004a_comp_gnn_ridge", XAG, ridge_model, "PCA40+Ridge"),
    ("004b_comp_gnn_gbm",   XAG, gbm_model,   "GBM"),
    ("004c_gnn_ridge",      XG,  ridge_model, "PCA40+Ridge"),
    ("004d_gnn_gbm",        XG,  gbm_model,   "GBM"),
]:
    run_experiment(name, X, mk, df=df, model_tag=tag,
                   notes="CHGNet frozen embeddings + in-fold PCA")
