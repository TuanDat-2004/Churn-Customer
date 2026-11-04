"""Huấn luyện & đánh giá mô hình (Giai đoạn 5).

Quy trình: chọn siêu tham số trên tập val (PR-AUC), huấn luyện lại trên train với
tham số tốt nhất, đánh giá MỘT lần trên test. Baseline: Dummy và luật RFM.

Chạy:  python -m src.modeling
Đầu ra: reports/tables/g5_*.csv, reports/figures/g5_*.png, models/g5_*.joblib
(không ghi đè models/churn_model.joblib của dashboard vì dashboard dùng 7 đặc trưng).\nDữ liệu: H&M, 1,36 triệu khách; train/val lấy mẫu ngẫu nhiên, test dùng toàn bộ khách.
"""
from __future__ import annotations

import itertools
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import data_prep
from src.features import FEATURE_COLUMNS
from src.splits import load_split

ROOT = data_prep.PROCESSED_DIR.parents[1]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
SEED = 42
TOP_K = (0.1, 0.2, 0.3)
N_TRAIN = 100_000   # số khách lấy mẫu cho tập train
N_VAL = 100_000     # số khách lấy mẫu cho tập val


# ---------------------------------------------------------------- metrics
def recall_lift_at_k(y, score, k: float) -> tuple[float, float]:
    n = max(int(round(len(y) * k)), 1)
    top = np.argsort(-np.asarray(score), kind="stable")[:n]
    hits = np.asarray(y)[top].sum()
    recall = hits / y.sum()
    lift = (hits / n) / y.mean()
    return float(recall), float(lift)


def evaluate(y, score) -> dict:
    out = {"PR_AUC": average_precision_score(y, score), "ROC_AUC": roc_auc_score(y, score),
           "Base_rate": float(np.mean(y))}
    for k in TOP_K:
        r, l = recall_lift_at_k(y, score, k)
        out[f"Recall@{int(k * 100)}%"] = r
        out[f"Lift@{int(k * 100)}%"] = l
    return out


# ---------------------------------------------------------------- models
def rfm_rule_score(df: pd.DataFrame) -> np.ndarray:
    """Điểm churn theo luật RFM: Recency cao, Frequency/Monetary thấp => rủi ro cao."""
    r = df["Recency"].rank(pct=True)
    f = 1 - df["Frequency"].rank(pct=True)
    m = 1 - df["Monetary"].rank(pct=True)
    return ((r + f + m) / 3).to_numpy()


def candidates() -> dict:
    """{tên mô hình: (hàm tạo, lưới siêu tham số)}."""
    return {
        "Logistic Regression": (
            lambda **p: Pipeline([("scaler", StandardScaler()),
                                  ("clf", LogisticRegression(max_iter=2000, random_state=SEED, **p))]),
            {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            lambda **p: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **p),
            {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20]},
        ),
        "XGBoost": (
            lambda **p: XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=SEED,
                                      n_jobs=-1, **p),
            {"max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0]},
        ),
    }


def tune(make, grid, Xtr, ytr, Xva, yva):
    keys = list(grid)
    params, rows = [], []
    for vals in itertools.product(*grid.values()):
        p = dict(zip(keys, vals))
        s = make(**p).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        params.append(p)
        rows.append({**{k: str(v) for k, v in p.items()}, "val_PR_AUC": average_precision_score(yva, s)})
    res = pd.DataFrame(rows)
    best = params[int(res["val_PR_AUC"].idxmax())]
    return best, res.sort_values("val_PR_AUC", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- main
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    tr = load_split("train", n=N_TRAIN, seed=SEED)   # huấn luyện / chọn tham số trên mẫu để tiết kiệm RAM
    va = load_split("val", n=N_VAL, seed=SEED)
    te = load_split("test")                          # đánh giá trên TOÀN BỘ khách của ngày chốt test
    Xtr, ytr = tr[FEATURE_COLUMNS], tr["churn"]
    Xva, yva = va[FEATURE_COLUMNS], va["churn"]
    Xte, yte = te[FEATURE_COLUMNS], te["churn"]

    results, test_scores, best_params = {}, {}, {}

    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    test_scores["Dummy (prior)"] = dummy.predict_proba(Xte)[:, 1]
    test_scores["Luật RFM"] = rfm_rule_score(te)

    for name, (make, grid) in candidates().items():
        best, res = tune(make, grid, Xtr, ytr, Xva, yva)
        best_params[name] = {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                             for k, v in best.items()}
        res.to_csv(TABLES / f"g5_tuning_{name.lower().replace(' ', '_')}.csv", index=False)
        model = make(**best).fit(Xtr, ytr)
        test_scores[name] = model.predict_proba(Xte)[:, 1]
        joblib.dump(model, MODELS / f"g5_{name.lower().replace(' ', '_')}.joblib")
        print(f"{name}: best={best_params[name]}  val PR-AUC={res.loc[0, 'val_PR_AUC']:.4f}")

    for name, s in test_scores.items():
        results[name] = evaluate(yte.to_numpy(), s)
    table = pd.DataFrame(results).T.round(4)
    table.index.name = "Model"
    table.to_csv(TABLES / "g5_test_metrics.csv")
    (TABLES / "g5_best_params.json").write_text(json.dumps(best_params, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
    print("\nKết quả trên TEST:\n", table.to_string())

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, s in test_scores.items():
        p, r, _ = precision_recall_curve(yte, s)
        ax.plot(r, p, label=f"{name} (AP={results[name]['PR_AUC']:.3f})")
    ax.axhline(yte.mean(), ls=":", c="grey")
    ax.set(xlabel="Recall", ylabel="Precision", title="Đường Precision-Recall trên tập test")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "g5_pr_curves.png", dpi=150)


if __name__ == "__main__":
    main()
