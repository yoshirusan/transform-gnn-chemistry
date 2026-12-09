"""Exp 005: transfer readout on frozen CHGNet embeddings via a nonlinear MLP
head (per-fold, sklearn MLPRegressor).  Full end-to-end fine-tune is infeasible
on CPU at the 20-min/experiment cap (~11 s fwd+bwd per 120 structs -> ~35 min
per 5-fold repeat), so this tests the best cheap transfer proxy."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from evaluate import run_experiment, load_electrodes
from features_lib import cached, comp_features, gnn_features
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
G, _ = cached("GNN_charge", lambda: gnn_features(docs, "charge"))


def mlp_model(Xtr, ytr):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0,
                                      learning_rate_init=3e-3, max_iter=800,
                                      early_stopping=True, n_iter_no_change=30,
                                      random_state=0)).fit(Xtr, ytr)


for name, X in [("005a_gnn_mlp", G), ("005b_comp_gnn_mlp", np.hstack([A, G]))]:
    run_experiment(name, X, mlp_model, df=df, model_tag="MLP64-32",
                   notes="frozen CHGNet embeddings + nonlinear head (transfer proxy)")
