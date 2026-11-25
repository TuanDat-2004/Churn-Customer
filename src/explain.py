"""Giải thích mô hình bằng SHAP (Giai đoạn 6).

Dùng các mô hình cuối (models/final_*.joblib, bộ đặc trưng trong models/final_features.json,
sinh bởi src.final_model; trước đó là g5b_* với 26 đặc trưng) và giải thích
trên tập test 2020-06-22. Đầu ra:
  reports/tables/g6_shap_importance.csv   mean|SHAP| của từng mô hình (log-odds)
  reports/tables/g6_feature_corr.csv      tương quan Spearman của đặc trưng với Recency
  reports/figures/g6_shap_summary_xgb.png beeswarm XGBoost
  reports/figures/g6_shap_bar.png         so sánh độ quan trọng giữa 3 mô hình
  reports/figures/g6_dep_recency.png      phụ thuộc của XGBoost vào Recency

Chạy:  python -m src.explain
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import data_prep
from src.robustness import build_monthly
from src.modeling import FIGURES, MODELS, TABLES

SEED = 0
N_SAMPLE = 2000


def shap_values(model, kind: str, X: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
    if kind == "lr":
        scaler, clf = model.named_steps["scaler"], model.named_steps["clf"]
        Z = pd.DataFrame(scaler.transform(X), columns=X.columns)
        Zb = pd.DataFrame(scaler.transform(background), columns=X.columns)
        return shap.LinearExplainer(clf, Zb).shap_values(Z)
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(sv, list):          # sklearn cũ: [lớp 0, lớp 1]
        sv = sv[1]
    elif sv.ndim == 3:                # sklearn mới: (n, f, lớp)
        sv = sv[:, :, 1]
    return sv


def main() -> None:
    ALL_FEATURES = json.loads((MODELS / "final_features.json").read_text(encoding="utf-8"))["features"]
    df = build_monthly()
    test = data_prep.load_snapshot("2020-06-22", n=50_000, seed=SEED)   # mẫu ngẫu nhiên từ tập test
    X = test[ALL_FEATURES].sample(min(N_SAMPLE, len(test)), random_state=SEED).reset_index(drop=True)
    bg = df[df["snapshot_date"] < "2020-03-23"][ALL_FEATURES].sample(500, random_state=SEED)

    lr = joblib.load(MODELS / "final_logistic_regression.joblib")
    rf = joblib.load(MODELS / "final_random_forest.joblib")[0]
    xgb = joblib.load(MODELS / "final_xgboost.joblib")[0]
    sv = {
        "Logistic Regression": shap_values(lr, "lr", X, bg),
        "Random Forest": shap_values(rf, "tree", X, bg),
        "XGBoost": shap_values(xgb, "tree", X, bg),
    }

    imp = pd.DataFrame({n: np.abs(v).mean(axis=0) for n, v in sv.items()}, index=ALL_FEATURES)
    imp["Mean_of_models"] = imp.mean(axis=1)
    imp = imp.sort_values("Mean_of_models", ascending=False).round(4)
    imp.index.name = "Feature"
    imp.to_csv(TABLES / "g6_shap_importance.csv")
    print("mean|SHAP| (log-odds):\n", imp.to_string())

    # đặc trưng mới có thông tin ngoài Recency không? -> tương quan Spearman với Recency
    corr = (test[ALL_FEATURES].corr(method="spearman")["Recency"].drop("Recency")
            .rename("Spearman_with_Recency").round(3).sort_values(key=abs, ascending=False))
    corr.to_csv(TABLES / "g6_feature_corr.csv")
    print("\nTương quan Spearman với Recency:\n", corr.to_string())

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(sv["XGBoost"], X, show=False, max_display=15)
    plt.title("SHAP - XGBoost (tập test 2020-06-22)")
    plt.tight_layout()
    plt.savefig(FIGURES / "g6_shap_summary_xgb.png", dpi=150)
    plt.close()

    top = imp.head(12)[["Logistic Regression", "Random Forest", "XGBoost"]].iloc[::-1]
    ax = top.plot.barh(figsize=(8, 6))
    ax.set(xlabel="mean |SHAP| (log-odds)", title="Độ quan trọng đặc trưng theo SHAP")
    plt.tight_layout()
    plt.savefig(FIGURES / "g6_shap_bar.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    j = ALL_FEATURES.index("Recency")
    plt.scatter(X["Recency"], sv["XGBoost"][:, j], s=6, alpha=0.5)
    plt.axhline(0, c="grey", lw=0.8)
    plt.xlabel("Recency (ngày)")
    plt.ylabel("SHAP (log-odds)")
    plt.title("Ảnh hưởng của Recency đến rủi ro churn (XGBoost)")
    plt.tight_layout()
    plt.savefig(FIGURES / "g6_dep_recency.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
