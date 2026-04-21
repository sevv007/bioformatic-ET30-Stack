import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import StackingRegressor

# ============================================================
# LOAD DATA FROM MAIN PIPELINE
# ============================================================
print("\n" + "="*60)
print("LOADING DATA FROM MAIN PIPELINE")
print("="*60)

try:
    bundle = joblib.load("model_bundle.joblib")
except FileNotFoundError:
    print("Error: 'model_bundle.joblib' not found. Please run 'pipeline_main.py' first.")
    exit()

# Extract data
X_train = bundle["data"]["X_train"]
X_test = bundle["data"]["X_test"]
y_train = bundle["data"]["y_train"]
y_test = bundle["data"]["y_test"]
y_test_orig = bundle["data"]["y_test_orig"]
best_X = bundle["data"]["best_X"]
y_transformed = bundle["data"]["y_transformed"]
feature_names = bundle["data"]["feature_names"]

# Extract models
best_xgb = bundle["models"]["best_xgb"]
best_lgb = bundle["models"]["best_lgb"]
best_cb = bundle["models"]["best_cb"]
et_model = bundle["models"]["et_model"]
gb_model = bundle["models"]["gb_model"]
stacking_model = bundle["models"]["stacking_model"]

# Extract results
all_results = bundle["results"]["all_results"]
all_predictions = bundle["results"]["all_predictions"]
metrics_df_sorted = bundle["results"]["metrics_df_sorted"]
champion_name = bundle["results"]["champion_name"]

# Extract tools
pt = bundle["tools"]["yeo_johnson"]

def inv(arr):
    return pt.inverse_transform(np.array(arr).reshape(-1, 1)).ravel()

cv5 = KFold(n_splits=5, shuffle=True, random_state=42)

print("Data successfully loaded.")

# ============================================================
# ADIM 4 (EXTENDED) — RuleFit
# ============================================================
print("\n" + "="*60)
print("ADIM 4 (EXTENDED) — RuleFit Analysis")
print("="*60)

rulefit_available = False
try:
    from imodels import RuleFitRegressor
    print("Training RuleFit model...")
    rulefit_model = RuleFitRegressor(max_rules=30, random_state=42)
    rulefit_model.fit(X_train, y_train)
    y_pred_rf = inv(rulefit_model.predict(X_test))
    
    rulefit_cv = cross_val_score(rulefit_model, best_X, y_transformed, cv=cv5, scoring="r2")
    print(f"RuleFit        | Test R²: {r2_score(y_test_orig, y_pred_rf):.4f} | CV: {rulefit_cv.mean():.4f}")
    
    all_results["RuleFit"] = {
        "Test R2": r2_score(y_test_orig, y_pred_rf), 
        "CV Mean": rulefit_cv.mean(), 
        "CV Std": rulefit_cv.std()
    }
    all_predictions["RuleFit"] = y_pred_rf
    rulefit_available = True
    
    # Update metrics dataframe
    new_row = pd.DataFrame([{
        "Model": "RuleFit",
        "R²": round(r2_score(y_test_orig, y_pred_rf), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_test_orig, y_pred_rf))), 4),
        "MAE": round(float(mean_absolute_error(y_test_orig, y_pred_rf)), 4),
        "CV Mean": round(rulefit_cv.mean(), 4),
        "CV Std": round(rulefit_cv.std(), 4)
    }]).set_index("Model")
    
    metrics_df_sorted = pd.concat([metrics_df_sorted, new_row]).sort_values("R²", ascending=False)
    champion_name = metrics_df_sorted["R²"].idxmax()
    
except ImportError:
    print("⚠  RuleFit (imodels) not installed in this environment.")

# ============================================================
# ADIM 10 — VIF ANALİZİ
# ============================================================
print("\n" + "="*60)
print("ADIM 10 — VIF Analysis (Multicollinearity)")
print("="*60)

from statsmodels.stats.outliers_influence import variance_inflation_factor

X_vif = best_X.copy().astype(float)
X_vif = X_vif.dropna(axis=1)
X_vif = X_vif.loc[:, (X_vif != X_vif.iloc[0]).any()]

vif_data = []
for i, col in enumerate(X_vif.columns):
    try:
        vif_data.append({"Feature": col,
                          "VIF": round(float(variance_inflation_factor(X_vif.values, i)), 2)})
    except Exception:
        vif_data.append({"Feature": col, "VIF": np.nan})

vif_df = pd.DataFrame(vif_data).dropna().sort_values("VIF", ascending=False)
vif_df["Severity"] = pd.cut(vif_df["VIF"], bins=[0, 5, 10, np.inf],
                              labels=["Low (<5)", "Moderate (5-10)", "High (>10)"])
print(f"VIF < 5 : {(vif_df['VIF'] < 5).sum()} | "
      f"VIF 5–10: {((vif_df['VIF']>=5)&(vif_df['VIF']<=10)).sum()} | "
      f"VIF > 10: {(vif_df['VIF'] > 10).sum()}")
vif_df.to_csv("vif_results.csv", index=False)

top_vif    = vif_df.head(30).sort_values("VIF")
colors_vif = ["#d62728" if v > 10 else "#ff7f0e" if v > 5 else "#2ca02c"
               for v in top_vif["VIF"]]
fig_vif, ax_vif = plt.subplots(figsize=(10, 9))
bars = ax_vif.barh(top_vif["Feature"], top_vif["VIF"], color=colors_vif)
ax_vif.axvline(x=5,  color="#ff7f0e", linestyle="--", linewidth=1.5, label="VIF=5")
ax_vif.axvline(x=10, color="#d62728", linestyle="--", linewidth=1.5, label="VIF=10")
for bar, val in zip(bars, top_vif["VIF"]):
    ax_vif.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                f"{val:.1f}", va="center", fontsize=8)
ax_vif.set_xlabel("VIF", fontsize=12)
ax_vif.set_title("VIF Analysis — Top 30 Feature", fontsize=13, fontweight="bold")
ax_vif.legend(fontsize=10)
ax_vif.grid(axis="x", linestyle="--", alpha=0.4)
ax_vif.set_facecolor("#f9f9f9")
plt.tight_layout()
plt.savefig("vif_top30.png", dpi=150)
plt.close()

# ============================================================
# ADIM 11 — SHAP ANALİZİ
# ============================================================
print("\n" + "="*60)
print("ADIM 11 — SHAP Analizi")
print("="*60)

shap_available = False
try:
    import shap

    shap_model_name, shap_model = None, None
    for cname, cmodel in [("XGBoost", best_xgb), ("LightGBM", best_lgb),
                           ("CatBoost", best_cb), ("Extra Trees", et_model)]:
        try:
            shap.TreeExplainer(cmodel)
            shap_model_name, shap_model = cname, cmodel
            break
        except Exception:
            continue

    if shap_model:
        print(f"SHAP modeli: {shap_model_name}")
        explainer   = shap.TreeExplainer(shap_model)
        shap_values = explainer.shap_values(X_test)

        # Summary beeswarm
        fig_sh1 = plt.figure(figsize=(10, 9))
        shap.summary_plot(shap_values, X_test, max_display=25, show=False, plot_type="dot")
        plt.title(f"SHAP Summary — {shap_model_name} (Top 25)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig("shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Global bar
        fig_sh2 = plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test, max_display=20, show=False, plot_type="bar")
        plt.title(f"SHAP Global Importance — {shap_model_name} (Top 20)",
                  fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig("shap_bar_global.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Dependence — Top 3 feature
        shap_abs_mean = np.abs(shap_values).mean(axis=0)
        top3_features = X_test.columns[np.argsort(shap_abs_mean)[::-1][:3]].tolist()
        fig_dep, axes_dep = plt.subplots(1, 3, figsize=(16, 5))
        for ax_d, feat in zip(axes_dep, top3_features):
            shap.dependence_plot(feat, shap_values, X_test, ax=ax_d, show=False)
            ax_d.set_title(f"Dependence: {feat}", fontsize=9, fontweight="bold")
        plt.suptitle(f"SHAP Dependence — {shap_model_name}", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("shap_dependence_top3.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Lokal waterfall — en iyi / en kötü 1
        y_pred_shap = inv(shap_model.predict(X_test))
        residuals   = np.abs(y_test_orig - y_pred_shap)
        for label, idx_list in [("best",  np.argsort(residuals)[:1]),
                                 ("worst", np.argsort(residuals)[::-1][:1])]:
            idx = idx_list[0]
            fig_loc, ax_l = plt.subplots(figsize=(7, 5))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[idx],
                    base_values=explainer.expected_value,
                    data=X_test.iloc[idx],
                    feature_names=list(X_test.columns),
                ), max_display=10, show=False)
            ax_l.set_title(
                f"Example {idx} |Actual: {y_test_orig[idx]:.3f} "
                f"| Tahmin: {y_pred_shap[idx]:.3f}", fontsize=8)
            fig_loc.suptitle(f"SHAP Lokal — {'Best' if label=='best' else 'Worst'}",
                              fontsize=12, fontweight="bold")
            plt.tight_layout()
            plt.savefig(f"shap_local_{label}.png", dpi=150, bbox_inches="tight")
            plt.close()

        pd.DataFrame(shap_values, columns=X_test.columns).to_csv("shap_values.csv", index=False)
        shap_importance_df = pd.DataFrame({
            "Feature": X_test.columns, "SHAP_mean_abs": shap_abs_mean
        }).sort_values("SHAP_mean_abs", ascending=False)
        shap_importance_df.to_csv("shap_feature_importance.csv", index=False)
        shap_available = True
    else:
        print("No compatible model found for SHAP analysis.")

except ImportError:
    print("⚠  SHAP yok → pip install shap")

# ============================================================
# ADIM 12 — LIME ANALİZİ
# ============================================================
print("\n" + "="*60)
print("ADIM 12 — LIME Analysis (2 Local Examples)")
print("="*60)

lime_available = False
try:
    import lime
    import lime.lime_tabular

    if shap_available:
        def predict_fn_lime(X_array):
            return inv(shap_model.predict(pd.DataFrame(X_array, columns=best_X.columns)))

        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train.values, feature_names=list(X_train.columns),
            mode="regression", random_state=42, discretize_continuous=True)

        y_pred_lime = predict_fn_lime(X_test.values)
        residuals_l = np.abs(y_test_orig - y_pred_lime)
        
        lime_indices = list(dict.fromkeys(
            list(np.argsort(residuals_l)[:1]) +    
            list(np.argsort(residuals_l)[::-1][:1]) 
        ))[:2]

        fig_lime, axes_lime = plt.subplots(1, len(lime_indices), figsize=(12, 6))
        if len(lime_indices) == 1:
            axes_lime = [axes_lime]

        lime_rows = []
        for ax_li, sidx in zip(axes_lime, lime_indices):
            exp      = lime_explainer.explain_instance(
                X_test.iloc[sidx].values, predict_fn_lime, num_features=10, num_samples=1000)
            fv       = exp.as_list()
            feats    = [x[0] for x in fv]
            weights  = [x[1] for x in fv]
            colors_l = ["#d62728" if w < 0 else "#2ca02c" for w in weights]
            ax_li.barh(range(len(feats)), weights, color=colors_l, alpha=0.85)
            ax_li.set_yticks(range(len(feats)))
            ax_li.set_yticklabels(feats, fontsize=7.5)
            ax_li.axvline(0, color="gray", linewidth=0.8)
            ax_li.set_title(
                f"Example {sidx}\nActual={y_test_orig[sidx]:.3f}\n"
                f"Predicted={y_pred_lime[sidx]:.3f}", fontsize=9, fontweight="bold")
            ax_li.grid(axis="x", linestyle="--", alpha=0.3)
            lime_rows.append({"sample_idx": sidx,
                               "actual": round(float(y_test_orig[sidx]), 4),
                               "predicted": round(float(y_pred_lime[sidx]), 4),
                               "top_feature": feats[0],
                               "top_weight": round(float(weights[0]), 5)})

        fig_lime.suptitle("LIME Local Explanations\n"
                           "(Green = Sigma increasing, Red = Sigma decreasing)",
                           fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("lime_local_explanations.png", dpi=150, bbox_inches="tight")
        plt.close()
        pd.DataFrame(lime_rows).to_csv("lime_summary.csv", index=False)
        lime_available = True
    else:
        print("SHAP model not available for LIME.")

except ImportError:
    print("⚠  LIME yok → pip install lime")

# ============================================================
# ADIM 13 — SHAP × VIF BİRLEŞİK ANALİZ
# ============================================================
if shap_available:
    print("\n" + "="*60)
    print("ADIM 13 — SHAP × VIF Birleşik Analiz")
    print("="*60)

    merged = shap_importance_df.merge(vif_df[["Feature", "VIF"]], on="Feature", how="inner")
    fig_sv, ax_sv = plt.subplots(figsize=(9, 7))
    sc = ax_sv.scatter(merged["VIF"], merged["SHAP_mean_abs"],
                       c=merged["SHAP_mean_abs"], cmap="RdYlGn_r",
                       s=60, alpha=0.75, edgecolors="none")
    for _, row in merged.nlargest(15, "SHAP_mean_abs").iterrows():
        ax_sv.annotate(row["Feature"][:20], (row["VIF"], row["SHAP_mean_abs"]),
                       textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax_sv.axvline(5,  color="#ff7f0e", linestyle="--", linewidth=1.2, alpha=0.7, label="VIF=5")
    ax_sv.axvline(10, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.7, label="VIF=10")
    ax_sv.set_xlabel("VIF", fontsize=12)
    ax_sv.set_ylabel("SHAP Average |Impact|", fontsize=12)
    ax_sv.set_title("SHAP × VIF — Top Left = High Impact & Independent Features",
                    fontsize=13, fontweight="bold")
    ax_sv.legend(fontsize=10)
    plt.colorbar(sc, ax=ax_sv, label="SHAP |Etki|")
    ax_sv.grid(True, linestyle="--", alpha=0.3)
    ax_sv.set_facecolor("#f9f9f9")
    plt.tight_layout()
    plt.savefig("shap_vif_combined.png", dpi=150)
    plt.close()

    reliable = merged[
        (merged["SHAP_mean_abs"] >= merged["SHAP_mean_abs"].quantile(0.75)) &
        (merged["VIF"] < 10)
    ].sort_values("SHAP_mean_abs", ascending=False)
    reliable.to_csv("reliable_features.csv", index=False)
    print(f"Güvenilir feature (SHAP top%25 & VIF<10): {len(reliable)}")

# ============================================================
# ADIM 14 — FINAL FIGURES
# ============================================================
print("\n" + "="*60)
print("ADIM 14 — Final Figures")
print("="*60)

MODEL_COLORS = {
    "KNN": "#aec7e8", "Bagging": "#c5b0d5", "RuleFit": "#bcbd22",
    "Extra Trees": "#1f77b4", "GradientBoosting": "#1f77b4",
    "LightGBM": "#ff7f0e", "XGBoost": "#ff7f0e", "CatBoost": "#e377c2",
    "MLP/ANN": "#9467bd", "AutoKeras": "#c5b0d5",
    "Weighted Ensemble": "#8c564b", "Stacking": "#d62728",
    "AutoGluon": "#2ca02c", "Stacking+AutoGluon": "#17becf",
    "Stacking+AutoKeras": "#8c6d31",
}

def mcolors(df):
    return [MODEL_COLORS.get(m, "#c7c7c7") for m in df.index]

h = max(7, len(metrics_df_sorted) * 0.5)

for metric, ascending, xlabel, fname in [
    ("R²",   True,  "R² (High = Better)",    "fig_r2_comparison.png"),
    ("RMSE", False, "RMSE (Low = Better)",    "fig_rmse_comparison.png"),
    ("MAE",  False, "MAE (Low = Better)",     "fig_mae_comparison.png"),
]:
    df_m  = metrics_df_sorted.sort_values(metric, ascending=ascending)
    fig_m, ax_m = plt.subplots(figsize=(11, h))
    bars_m = ax_m.barh(df_m.index, df_m[metric], color=mcolors(df_m))
    for bar, val in zip(bars_m, df_m[metric]):
        ax_m.text(bar.get_width() + abs(df_m[metric].max()) * 0.005,
                  bar.get_y() + bar.get_height() / 2,
                  f"{val:.4f}", va="center", fontsize=9)
    
    if metric == "R²":
        ax_m.axvline(0.85, color="orange", linestyle="--", linewidth=1.5, label="Target 1: 0.85")
        ax_m.axvline(0.88, color="red",    linestyle="--", linewidth=1.5, label="Target 2: 0.88")
        ax_m.set_xlim(0, 1.06)
        ax_m.legend(fontsize=10, loc="lower right")
    ax_m.set_xlabel(xlabel, fontsize=12)
    ax_m.set_title(f"Model Comparison — {metric}", fontsize=13, fontweight="bold")
    ax_m.grid(axis="x", linestyle="--", alpha=0.4)
    ax_m.set_facecolor("#f9f9f9")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  {fname} saved.")

print("\nExplanation pipeline complete.")
print(f"Champion after RuleFit integration: {champion_name}")
