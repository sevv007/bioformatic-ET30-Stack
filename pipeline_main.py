
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Tkinter yerine dosyaya yaz, ekranda gösterme — import'tan ÖNCE gelmelidir
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    StackingRegressor, BaggingRegressor, ExtraTreesRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer,
)
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================
# ADIM 0 — VERİ YÜKLE & TEMİZLE
# ============================================================
print("\n" + "="*60)
print("ADIM 0 — Veri Yükleme & Temizleme")
print("="*60)

df = pd.read_csv("extra_data_ready.csv")
df = df.fillna(df.median(numeric_only=True))
df = df.drop(["ID", "SMILES"], axis=1)
print("Dataset shape:", df.shape)

X_raw = df.drop("Sigma", axis=1)
y     = df["Sigma"]

Q1, Q3 = y.quantile(0.01), y.quantile(0.99)
mask   = (y >= Q1) & (y <= Q3)
X_raw  = X_raw[mask].reset_index(drop=True)
y      = y[mask].reset_index(drop=True)
print(f"Temizleme sonrası: {len(y)} örnek")

pt            = PowerTransformer(method="yeo-johnson", standardize=False)
y_transformed = pt.fit_transform(y.values.reshape(-1, 1)).ravel()

cv5 = KFold(n_splits=5, shuffle=True, random_state=42)

def inv(arr):
    return pt.inverse_transform(np.array(arr).reshape(-1, 1)).ravel()

# ============================================================
# ADIM 1 — BASELINE: Raw + RF
# ============================================================
print("\n" + "="*60)
print("ADIM 1 — Baseline: Raw + RF")
print("="*60)

X_tr0, X_te0, y_tr0, y_te0 = train_test_split(
    X_raw, y_transformed, test_size=0.2, random_state=42)

rf_base = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_base.fit(X_tr0, y_tr0)
y_pred_base   = inv(rf_base.predict(X_te0))
y_te0_orig    = inv(y_te0)
baseline_r2   = r2_score(y_te0_orig, y_pred_base)
baseline_cv   = cross_val_score(rf_base, X_raw, y_transformed, cv=cv5, scoring="r2")
baseline_rmse = float(np.sqrt(mean_squared_error(y_te0_orig, y_pred_base)))
baseline_mae  = float(mean_absolute_error(y_te0_orig, y_pred_base))
print(f"Raw + RF  | Test R²: {baseline_r2:.4f} | CV Mean: {baseline_cv.mean():.4f}")

# ============================================================
# ADIM 2 — FEATURE SET SEÇİMİ
# ============================================================
print("\n" + "="*60)
print("ADIM 2 — Feature Set Comprarison (F.S-1 / F.S-2 / F.S-3)")
print("="*60)

rf_imp  = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf_imp.fit(X_raw, y_transformed)
feat_imp = pd.Series(rf_imp.feature_importances_, index=X_raw.columns)\
             .sort_values(ascending=False)

feature_sets = {
    "F.S-1 (top100)": feat_imp.head(100).index,
    "F.S-2 (top150)": feat_imp.head(150).index,
    "F.S-3 (top200)": feat_imp.head(200).index,
}

fs_scores = {}
best_fs_name, best_fs_score, best_X = None, -np.inf, None

for fs_name, cols in feature_sets.items():
    X_fs  = X_raw[cols]
    corr  = X_fs.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop  = [c for c in upper.columns if any(upper[c] > 0.97)]
    X_fs  = X_fs.drop(columns=drop)
    rf_fs = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    cv    = cross_val_score(rf_fs, X_fs, y_transformed, cv=cv5, scoring="r2")
    fs_scores[fs_name] = {"CV Mean": cv.mean(), "n_features": X_fs.shape[1]}
    print(f"  {fs_name}: {X_fs.shape[1]} feature | CV R²: {cv.mean():.4f}")
    if cv.mean() > best_fs_score:
        best_fs_score = cv.mean()
        best_fs_name  = fs_name
        best_X        = X_fs.copy()

print(f"\nThe best feature set: {best_fs_name} ({best_X.shape[1]} feature)")

X_train, X_test, y_train, y_test = train_test_split(
    best_X, y_transformed, test_size=0.2, random_state=42)
y_test_orig = inv(y_test)

all_results     = {}
all_predictions = {}

# ============================================================
# ADIM 3 — SCALER KARŞILAŞTIRMASI
# ============================================================
print("\n" + "="*60)
print("ADIM 3 — Scaler Karşılaştırması (KNN üzerinde)")
print("="*60)

scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler":   MinMaxScaler(),
    "RobustScaler":   RobustScaler(),
}

best_scaler_name, best_scaler_score, best_scaler = None, -np.inf, None
for sc_name, sc in scalers.items():
    pipe = Pipeline([("scaler", sc), ("knn", KNeighborsRegressor(n_neighbors=7))])
    cv   = cross_val_score(pipe, best_X, y_transformed, cv=cv5, scoring="r2")
    print(f"  KNN + {sc_name}: CV R²: {cv.mean():.4f}")
    if cv.mean() > best_scaler_score:
        best_scaler_score = cv.mean()
        best_scaler_name  = sc_name
        best_scaler       = sc

print(f"The best scaler: {best_scaler_name}")

knn_pipe = Pipeline([("scaler", best_scaler),
                     ("knn", KNeighborsRegressor(n_neighbors=7))])
knn_pipe.fit(X_train, y_train)
y_pred_knn = inv(knn_pipe.predict(X_test))
knn_cv     = cross_val_score(knn_pipe, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"KNN ({best_scaler_name}) | Test R²: {r2_score(y_test_orig, y_pred_knn):.4f} | CV: {knn_cv.mean():.4f}")
all_results["KNN"]     = {"Test R2": r2_score(y_test_orig, y_pred_knn),
                          "CV Mean": knn_cv.mean(), "CV Std": knn_cv.std()}
all_predictions["KNN"] = y_pred_knn

# ============================================================
# ADIM 4 — BOOSTING MODELLERİ + Optuna
# ============================================================
print("\n" + "="*60)
print("ADIM 4 — ET / XGBoost / GradientBoosting / CatBoost + Optuna")
print("="*60)

# --- Extra Trees ---
et_model = ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1)
et_model.fit(X_train, y_train)
y_pred_et = inv(et_model.predict(X_test))
et_cv     = cross_val_score(et_model, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"Extra Trees    | Test R²: {r2_score(y_test_orig, y_pred_et):.4f} | CV: {et_cv.mean():.4f}")
all_results["Extra Trees"]     = {"Test R2": r2_score(y_test_orig, y_pred_et),
                                   "CV Mean": et_cv.mean(), "CV Std": et_cv.std()}
all_predictions["Extra Trees"] = y_pred_et

# --- LightGBM + Optuna ---
def lgb_obj(trial):
    p = {
        "n_estimators":      trial.suggest_int("n_estimators", 500, 1000),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
        "num_leaves":        trial.suggest_int("num_leaves", 63, 255),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }
    return cross_val_score(
        LGBMRegressor(**p, random_state=42, verbose=-1, n_jobs=-1),
        best_X, y_transformed, cv=cv5, scoring="r2").mean()

lgb_study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=42))
lgb_study.optimize(lgb_obj, n_trials=10, show_progress_bar=False) # Reduced from 20
best_lgb = LGBMRegressor(**lgb_study.best_params, random_state=42, verbose=-1, n_jobs=-1)
best_lgb.fit(X_train, y_train)
y_pred_lgb = inv(best_lgb.predict(X_test))
lgb_cv     = cross_val_score(best_lgb, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"LightGBM       | Test R²: {r2_score(y_test_orig, y_pred_lgb):.4f} | CV: {lgb_cv.mean():.4f}")
all_results["LightGBM"]     = {"Test R2": r2_score(y_test_orig, y_pred_lgb),
                                "CV Mean": lgb_cv.mean(), "CV Std": lgb_cv.std()}
all_predictions["LightGBM"] = y_pred_lgb

# --- XGBoost + Optuna ---
def xgb_obj(trial):
    p = {
        "n_estimators":     trial.suggest_int("n_estimators", 400, 1000),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
        "max_depth":        trial.suggest_int("max_depth", 3, 7),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
        "gamma":            trial.suggest_float("gamma", 0.0, 0.5),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
    }
    return cross_val_score(
        XGBRegressor(**p, random_state=42, verbosity=0, n_jobs=-1),
        best_X, y_transformed, cv=cv5, scoring="r2").mean()

xgb_study = optuna.create_study(direction="maximize",
                                  sampler=optuna.samplers.TPESampler(seed=42))
xgb_study.optimize(xgb_obj, n_trials=10, show_progress_bar=False) # Reduced from 20
best_xgb = XGBRegressor(**xgb_study.best_params, random_state=42, verbosity=0, n_jobs=-1)
best_xgb.fit(X_train, y_train)
y_pred_xgb = inv(best_xgb.predict(X_test))
xgb_cv     = cross_val_score(best_xgb, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"XGBoost        | Test R²: {r2_score(y_test_orig, y_pred_xgb):.4f} | CV: {xgb_cv.mean():.4f}")
all_results["XGBoost"]     = {"Test R2": r2_score(y_test_orig, y_pred_xgb),
                               "CV Mean": xgb_cv.mean(), "CV Std": xgb_cv.std()}
all_predictions["XGBoost"] = y_pred_xgb

# --- GradientBoosting ---
gb_model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.02,
                                      max_depth=5, subsample=0.8, random_state=42)
gb_model.fit(X_train, y_train)
y_pred_gb = inv(gb_model.predict(X_test))
gb_cv     = cross_val_score(gb_model, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"GradBoost      | Test R²: {r2_score(y_test_orig, y_pred_gb):.4f} | CV: {gb_cv.mean():.4f}")
all_results["GradientBoosting"]     = {"Test R2": r2_score(y_test_orig, y_pred_gb),
                                        "CV Mean": gb_cv.mean(), "CV Std": gb_cv.std()}
all_predictions["GradientBoosting"] = y_pred_gb

# --- CatBoost + Optuna ---
def cb_obj(trial):
    p = {
        "iterations":        trial.suggest_int("iterations", 300, 1000),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "depth":             trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg":       trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
    }
    return cross_val_score(
        CatBoostRegressor(**p, random_state=42, verbose=0),
        best_X, y_transformed, cv=cv5, scoring="r2").mean()

cb_study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
cb_study.optimize(cb_obj, n_trials=5, show_progress_bar=False) # Reduced from 15
best_cb = CatBoostRegressor(**cb_study.best_params, random_state=42, verbose=0)
best_cb.fit(X_train, y_train)
y_pred_cb = inv(best_cb.predict(X_test))
cb_cv     = cross_val_score(best_cb, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"CatBoost       | Test R²: {r2_score(y_test_orig, y_pred_cb):.4f} | CV: {cb_cv.mean():.4f}")
all_results["CatBoost"]     = {"Test R2": r2_score(y_test_orig, y_pred_cb),
                                "CV Mean": cb_cv.mean(), "CV Std": cb_cv.std()}
all_predictions["CatBoost"] = y_pred_cb

# --- Bagging ---
bag_model = BaggingRegressor(
    estimator=RandomForestRegressor(n_estimators=50, random_state=42),
    n_estimators=10, random_state=42, n_jobs=-1)
bag_model.fit(X_train, y_train)
y_pred_bag = inv(bag_model.predict(X_test))
bag_cv     = cross_val_score(bag_model, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"Bagging        | Test R²: {r2_score(y_test_orig, y_pred_bag):.4f} | CV: {bag_cv.mean():.4f}")
all_results["Bagging"]     = {"Test R2": r2_score(y_test_orig, y_pred_bag),
                               "CV Mean": bag_cv.mean(), "CV Std": bag_cv.std()}
all_predictions["Bagging"] = y_pred_bag

# --- RuleFit is removed from this pipeline to avoid environment conflicts.
# It will be handled in pipeline_explain.py.
rulefit_available = False

# ============================================================
# ADIM 5 — ENSEMBLE (Stacking + Weighted)
# ============================================================
print("\n" + "="*60)
print("ADIM 5 — Ensemble: Stacking + Weighted")
print("="*60)

estimators_stack = [
    ("lgb", LGBMRegressor(**lgb_study.best_params, random_state=42, verbose=-1, n_jobs=-1)),
    ("xgb", XGBRegressor(**xgb_study.best_params,  random_state=42, verbosity=0, n_jobs=-1)),
    ("cb",  CatBoostRegressor(**cb_study.best_params, random_state=42, verbose=0)),
    ("et",  ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ("gb",  GradientBoostingRegressor(n_estimators=300, learning_rate=0.02,
                                       max_depth=5, subsample=0.8, random_state=42)),
]
# rulefit removed from stacking here

stacking_model = StackingRegressor(
    estimators=estimators_stack, final_estimator=Ridge(), cv=5, passthrough=False)
stacking_model.fit(X_train, y_train)
y_pred_stack = inv(stacking_model.predict(X_test))
stack_cv     = cross_val_score(stacking_model, best_X, y_transformed, cv=cv5, scoring="r2")
print(f"Stacking       | Test R²: {r2_score(y_test_orig, y_pred_stack):.4f} | CV: {stack_cv.mean():.4f}")
all_results["Stacking"]     = {"Test R2": r2_score(y_test_orig, y_pred_stack),
                                "CV Mean": stack_cv.mean(), "CV Std": stack_cv.std()}
all_predictions["Stacking"] = y_pred_stack

wmodel_list = [(best_lgb, lgb_cv.mean()), (best_xgb, xgb_cv.mean()),
               (best_cb, cb_cv.mean()), (et_model, et_cv.mean()), (gb_model, gb_cv.mean())]
cv_w    = np.array([max(s, 0) for _, s in wmodel_list])
weights = cv_w / cv_w.sum()
y_pred_w = sum(w * inv(m.predict(X_test)) for (m, _), w in zip(wmodel_list, weights))
w_r2     = r2_score(y_test_orig, y_pred_w)
w_cv     = float(np.average([s for _, s in wmodel_list], weights=weights))
print(f"Weighted Ens.  | Test R²: {w_r2:.4f} | Tahmini CV: {w_cv:.4f}")
all_results["Weighted Ensemble"]     = {"Test R2": w_r2, "CV Mean": w_cv, "CV Std": 0.0}
all_predictions["Weighted Ensemble"] = y_pred_w

# ============================================================
# ADIM 6 — MLP / ANN (Optuna, 30 mimari)
# ============================================================
print("\n" + "="*60)
print("ADIM 6 — MLP / ANN (Optuna, 30 mimari)")
print("="*60)

scaler_mlp  = StandardScaler()
X_train_sc  = scaler_mlp.fit_transform(X_train)
X_test_sc   = scaler_mlp.transform(X_test)
best_X_sc   = scaler_mlp.transform(best_X)

def mlp_obj(trial):
    n_layers = trial.suggest_int("n_layers", 1, 4)
    hidden   = tuple(trial.suggest_int(f"units_l{i}", 64, 512, step=64)
                     for i in range(n_layers))
    params = dict(
        hidden_layer_sizes=hidden,
        activation=trial.suggest_categorical("activation", ["relu", "tanh"]),
        alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
        learning_rate_init=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        max_iter=500, random_state=42, early_stopping=True, n_iter_no_change=20,
    )
    r2s = []
    for tr_idx, va_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(best_X_sc):
        m = MLPRegressor(**params)
        m.fit(best_X_sc[tr_idx], y_transformed[tr_idx])
        r2s.append(r2_score(inv(y_transformed[va_idx]), inv(m.predict(best_X_sc[va_idx]))))
    return float(np.mean(r2s))

mlp_study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=42))
mlp_study.optimize(mlp_obj, n_trials=10, show_progress_bar=True) # Reduced from 30

bp          = mlp_study.best_params.copy()
n_layers    = bp.pop("n_layers")
units       = tuple(bp.pop(f"units_l{i}") for i in range(n_layers))
lr_val      = bp.pop("lr")

best_mlp = MLPRegressor(
    hidden_layer_sizes=units, activation=bp["activation"], alpha=bp["alpha"],
    learning_rate_init=lr_val, max_iter=500, random_state=42,
    early_stopping=True, n_iter_no_change=20)
best_mlp.fit(X_train_sc, y_train)
y_pred_mlp = inv(best_mlp.predict(X_test_sc))

mlp_cv_scores = []
for tr_idx, va_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(best_X_sc):
    m_tmp = MLPRegressor(
        hidden_layer_sizes=units, activation=bp["activation"], alpha=bp["alpha"],
        learning_rate_init=lr_val, max_iter=500, random_state=42,
        early_stopping=True, n_iter_no_change=20)
    m_tmp.fit(best_X_sc[tr_idx], y_transformed[tr_idx])
    mlp_cv_scores.append(
        r2_score(inv(y_transformed[va_idx]), inv(m_tmp.predict(best_X_sc[va_idx]))))

mlp_cv_mean = float(np.mean(mlp_cv_scores))
mlp_cv_std  = float(np.std(mlp_cv_scores))
mlp_r2      = r2_score(y_test_orig, y_pred_mlp)
print(f"MLP/ANN        | Test R²: {mlp_r2:.4f} | CV: {mlp_cv_mean:.4f} ± {mlp_cv_std:.4f}")
print(f"  Mimari: {units} | activation: {bp['activation']} | alpha: {bp['alpha']:.5f}")
all_results["MLP/ANN"]     = {"Test R2": mlp_r2, "CV Mean": mlp_cv_mean, "CV Std": mlp_cv_std}
all_predictions["MLP/ANN"] = y_pred_mlp

# ============================================================
# ADIM 7 — AutoGluon (multi_stacking)
# ============================================================
print("\n" + "="*60)
print("ADIM 7 — AutoGluon (multi_stacking)")
print("="*60)

autogluon_available = False
try:
    from autogluon.tabular import TabularPredictor

    ag_label   = "Sigma_transformed"
    train_ag   = X_train.copy()
    train_ag[ag_label] = y_train
    test_ag    = X_test.copy()

    predictor_ag = TabularPredictor(
        label=ag_label, eval_metric="r2",
        path="AutogluonModels/run_base", verbosity=1,
    ).fit(
        train_data=train_ag, presets="medium_quality",
        time_limit=300,
    )

    y_pred_ag  = inv(predictor_ag.predict(test_ag).values)
    ag_r2      = r2_score(y_test_orig, y_pred_ag)
    lb         = predictor_ag.leaderboard(test_ag.assign(**{ag_label: y_test}), silent=True)
    ag_cv_proxy = float(lb["score_val"].max())
    print(f"AutoGluon      | Test R²: {ag_r2:.4f} | Val R² proxy: {ag_cv_proxy:.4f}")
    all_results["AutoGluon"]     = {"Test R2": ag_r2, "CV Mean": ag_cv_proxy, "CV Std": 0.0}
    all_predictions["AutoGluon"] = y_pred_ag

    # Stacking + AutoGluon
    train_ag2  = X_train.copy()
    train_ag2["stacking_pred"] = stacking_model.predict(X_train)
    train_ag2[ag_label]        = y_train
    test_ag2   = X_test.copy()
    test_ag2["stacking_pred"]  = stacking_model.predict(X_test)

    predictor_ag2 = TabularPredictor(
        label=ag_label, eval_metric="r2",
        path="AutogluonModels/run_hybrid", verbosity=1,
    ).fit(
        train_data=train_ag2, presets="medium_quality",
        time_limit=300,
    )

    y_pred_ag2   = inv(predictor_ag2.predict(test_ag2).values)
    ag2_r2       = r2_score(y_test_orig, y_pred_ag2)
    lb2          = predictor_ag2.leaderboard(test_ag2.assign(**{ag_label: y_test}), silent=True)
    ag2_cv_proxy = float(lb2["score_val"].max())
    print(f"Stacking+AG    | Test R²: {ag2_r2:.4f} | Val R² proxy: {ag2_cv_proxy:.4f}")
    all_results["Stacking+AutoGluon"]     = {"Test R2": ag2_r2, "CV Mean": ag2_cv_proxy, "CV Std": 0.0}
    all_predictions["Stacking+AutoGluon"] = y_pred_ag2

    autogluon_available = True

except ImportError:
    print("⚠  AutoGluon yok → pip install autogluon")

# ============================================================
# ADIM 8 — AutoKeras (30 trial)
# ============================================================
print("\n" + "="*60)
print("ADIM 8 — AutoKeras (30 trial)")
print("="*60)

autokeras_available = False
try:
    import os
    os.environ["TF_USE_LEGACY_KERAS"] = "1"  # Keras 3 yerine tf-keras (Keras 2) kullan
    import tensorflow as tf
    import autokeras as ak

    scaler_ak  = StandardScaler()
    X_train_ak = scaler_ak.fit_transform(X_train).astype("float32")
    X_test_ak  = scaler_ak.transform(X_test).astype("float32")
    X_full_ak  = scaler_ak.transform(best_X).astype("float32")

    reg_ak = ak.StructuredDataRegressor(
        overwrite=True, max_trials=30, seed=42,
        directory="autokeras_run", project_name="sigma_reg")
    reg_ak.fit(X_train_ak, y_train.reshape(-1, 1).astype("float32"),
           validation_split=0.15, epochs=100, verbose=1)

    y_pred_ak  = inv(reg_ak.predict(X_test_ak).ravel())
    ak_r2      = r2_score(y_test_orig, y_pred_ak)

    best_keras = reg_ak.export_model()
    ak_cv_scores = []
    for tr_idx, va_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(X_full_ak):
        m_k = tf.keras.models.clone_model(best_keras)
        m_k.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        m_k.set_weights(best_keras.get_weights())
        m_k.fit(X_full_ak[tr_idx], y_transformed[tr_idx].reshape(-1, 1).astype("float32"),
                epochs=50, batch_size=32, verbose=0, validation_split=0.1,
                callbacks=[tf.keras.callbacks.EarlyStopping(
                    patience=10, restore_best_weights=True)])
        ak_cv_scores.append(r2_score(inv(y_transformed[va_idx]),
                                     inv(m_k.predict(X_full_ak[va_idx], verbose=0).ravel())))

    ak_cv_mean = float(np.mean(ak_cv_scores))
    ak_cv_std  = float(np.std(ak_cv_scores))
    print(f"AutoKeras      | Test R²: {ak_r2:.4f} | CV: {ak_cv_mean:.4f} ± {ak_cv_std:.4f}")
    all_results["AutoKeras"]     = {"Test R2": ak_r2, "CV Mean": ak_cv_mean, "CV Std": ak_cv_std}
    all_predictions["AutoKeras"] = y_pred_ak

    # Stacking + AutoKeras (rekabetçiyse)
    if ak_r2 >= all_results["Stacking"]["Test R2"] - 0.02:
        print("AutoKeras rekabetçi → Stacking+AutoKeras deneniyor...")
        X_train_ak2 = np.hstack([X_train_ak,
                                  stacking_model.predict(X_train).reshape(-1, 1)]).astype("float32")
        X_test_ak2  = np.hstack([X_test_ak,
                                  stacking_model.predict(X_test).reshape(-1, 1)]).astype("float32")
        reg_ak2 = ak.StructuredDataRegressor(
            overwrite=True, max_trials=30, seed=42,
            directory="autokeras_run2", project_name="sigma_reg_hybrid")
        reg_ak2.fit(X_train_ak2, y_train.reshape(-1, 1).astype("float32"),
                    validation_split=0.15, epochs=100, verbose=1)
        y_pred_ak2 = inv(reg_ak2.predict(X_test_ak2).ravel())
        ak2_r2     = r2_score(y_test_orig, y_pred_ak2)
        print(f"Stacking+AK    | Test R²: {ak2_r2:.4f}")
        all_results["Stacking+AutoKeras"]     = {"Test R2": ak2_r2,
                                                  "CV Mean": ak_cv_mean, "CV Std": ak_cv_std}
        all_predictions["Stacking+AutoKeras"] = y_pred_ak2
    else:
        print(f"AutoKeras (R²={ak_r2:.4f}) rekabetçi değil → Stacking+AutoKeras atlandı.")

    autokeras_available = True

except ImportError:
    print("⚠  AutoKeras yok → pip install autokeras tensorflow")
except Exception as e:
    print(f"⚠  AutoKeras hatası (Muhtemelen Keras 3 uyumsuzluğu) nedeniyle adım atlanıyor.\n    HATA: {e}")
    autokeras_available = False

# ============================================================
# ADIM 9 — KAPSAMLI SONUÇ TABLOSU & ŞAMPİYON TESPİTİ
# ============================================================
print("\n" + "="*60)
print("ADIM 9 — Comprehensive Results Table & Champion Detection")
print("="*60)

rows = []
for name, y_pred in all_predictions.items():
    rows.append({
        "Model":   name,
        "R²":      round(r2_score(y_test_orig, y_pred), 4),
        "RMSE":    round(float(np.sqrt(mean_squared_error(y_test_orig, y_pred))), 4),
        "MAE":     round(float(mean_absolute_error(y_test_orig, y_pred)), 4),
        "CV Mean": round(all_results[name]["CV Mean"], 4),
        "CV Std":  round(all_results[name]["CV Std"],  4),
    })

metrics_df        = pd.DataFrame(rows).set_index("Model")
metrics_df_sorted = metrics_df.sort_values("R²", ascending=False)
print(metrics_df_sorted.to_string())
metrics_df_sorted.to_csv("model_metrics_final.csv")

champion_name = metrics_df_sorted["R²"].idxmax()
champion_r2   = metrics_df_sorted.loc[champion_name, "R²"]
champion_rmse = metrics_df_sorted.loc[champion_name, "RMSE"]
champion_mae  = metrics_df_sorted.loc[champion_name, "MAE"]
champion_cv   = metrics_df_sorted.loc[champion_name, "CV Mean"]

print("\n" + "★"*55)
print(f"  CHAMPION MODEL : {champion_name}")
print(f"  Test R²        : {champion_r2:.4f}")
print(f"  RMSE           : {champion_rmse:.4f}")
print(f"  MAE            : {champion_mae:.4f}")
print(f"  CV Mean R²     : {champion_cv:.4f}")
print("★"*55)

# ============================================================
# EXPORT DATA FOR EXPLANATION PIPELINE
# ============================================================
print("\n" + "="*60)
print("EXPORTING DATA FOR EXPLANATION PIPELINE")
print("="*60)

bundle = {
    "data": {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_test_orig": y_test_orig,
        "best_X": best_X,
        "y_transformed": y_transformed,
        "feature_names": list(best_X.columns),
    },
    "models": {
        "best_xgb": best_xgb,
        "best_lgb": best_lgb,
        "best_cb": best_cb,
        "et_model": et_model,
        "gb_model": gb_model,
        "stacking_model": stacking_model,
    },
    "results": {
        "all_results": all_results,
        "all_predictions": all_predictions,
        "metrics_df_sorted": metrics_df_sorted,
        "champion_name": champion_name,
    },
    "tools": {
        "yeo_johnson": pt,
    }
}

joblib.dump(bundle, "model_bundle.joblib")
print("Data bundle saved → model_bundle.joblib")
print("You can now run 'pipeline_explain.py' in the 'imodels' environment.")