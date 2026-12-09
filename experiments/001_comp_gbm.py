"""Exp 001: reproduce the composition-only baseline under evaluate.py.
GBM (300 trees, depth 3, lr 0.05, subsample 0.8) on framework composition
features, 10x5 grouped CV (chemsys) + LOFO.  Reference: MAE ~0.52 V."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

df, docs = load_electrodes()
X, names = cached("A_comp", lambda: comp_features(df))

def make_model(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                   learning_rate=0.05, subsample=0.8,
                                                   random_state=0)).fit(Xtr, ytr)

run_experiment("001_comp_gbm", X, make_model, df=df, model_tag="GBM",
               notes="baseline reproduction: composition-only GBM on dev 80%")