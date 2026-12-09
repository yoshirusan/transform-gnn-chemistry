"""Exp 010: light Optuna tuning of the LGBM component on A+B+C+R+V.
Search is scored with a fast 3-repeat CV; the winner is then run through the
full 10-repeat protocol via run_experiment.  Kept small to avoid dev overfitting
(n=186, grouped by chemsys)."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import optuna
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
from evaluate import (load_electrodes, locked_split, cv_predict, run_experiment, TARGET)
from features_lib import cached, comp_features, oxi_features, struct_features, rich_features, chgnet_energy_features

optuna.logging.set_verbosity(optuna.logging.WARNING)

df, docs = load_electrodes()
A, _ = cached("A_comp", lambda: comp_features(df))
B, _ = cached("B_oxi", lambda: oxi_features(docs))
C, _ = cached("C_struct", lambda: struct_features(docs))
R, _ = cached("R_rich", lambda: rich_features(docs, df))
V, _ = cached("V_phys", lambda: chgnet_energy_features(docs))
Xall = np.hstack([A, B, C, R, V])

lock = locked_split(df)
dev = df[~lock].reset_index(drop=True)
X = Xall[~lock]
y = dev[TARGET].values.astype(float)
groups = np.asarray(dev.chemsys.values)


def build(p):
    return make_pipeline(SimpleImputer(strategy="median"),
                         lgb.LGBMRegressor(**p, random_state=0, verbose=-1))


def objective(trial):
    p = dict(
        n_estimators=trial.suggest_int("n_estimators", 300, 900, step=100),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
        num_leaves=trial.suggest_int("num_leaves", 7, 31),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 25),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.0, 5.0),
    )
    maes, _, _ = cv_predict(lambda Xt, yt: build(p).fit(Xt, yt), X, y, groups, n_repeats=3)
    return float(maes.mean())


study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=25)
bp = study.best_params
print("best 3-repeat CV MAE:", round(study.best_value, 4))
print("best params:", bp)


def make_model(Xtr, ytr):
    return build(bp).fit(Xtr, ytr)


run_experiment("010_abcrv_lgbm_tuned", Xall, make_model, df=df, model_tag="LGBM(optuna)",
               notes="optuna-tuned LGBM on A+B+C+R+V (25 trials, 3-repeat CV)")
