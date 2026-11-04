"""Huấn luyện cải tiến (Giai đoạn 5b).

So với src/modeling.py (Giai đoạn 5) có 4 cải tiến:
  1. Nhiều ngày chốt (mỗi tháng một snapshot) -> nhiều dòng huấn luyện hơn.
  2. Đặc trưng mới: xu hướng 30 ngày, số ngày hoạt động 90 ngày, mùa vụ (tháng của ngày chốt).
  3. Huấn luyện lại cuối cùng trên cả dữ liệu val + các snapshot gần test hơn (giảm lệch phân phối).
  4. Trung bình nhiều seed, ensemble, và khoảng tin cậy bootstrap cho tập test.

Chống rò rỉ thời gian (nhãn của snapshot sau cùng không vượt qua ngày chốt của tập kế tiếp):
  train  : 2010-03-09 .. 2010-10-09 (nhãn kết thúc <= 2011-01-07)
  val    : 2011-01-09 .. 2011-03-09 (nhãn kết thúc <= 2011-06-07)
  refit+ : 2011-04-09 .. 2011-06-09 (nhãn kết thúc <= 2011-09-07, trước ngày chốt test)
  test   : 2011-09-09 (giữ nguyên như Giai đoạn 4)

Chạy:  python -m src.modeling_v2
"""
from __future__ import annotations

import itertools
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
from xgboost import XGBClassifier

from src import data_prep
from src.features import FEATURE_COLUMNS, compute_customer_features
from src.modeling import FIGURES, MODELS, TABLES, evaluate, rfm_rule_score
from src.splits import SPLITS, load_split

SEEDS = (0, 1, 2, 3, 4)
SNAPSHOT_GROUPS = {
    "train": pd.date_range("2010-03-09", "2010-10-09", freq=pd.DateOffset(months=1)),
    "val": pd.date_range("2011-01-09", "2011-03-09", freq=pd.DateOffset(months=1)),
    "extra": pd.date_range("2011-04-09", "2011-06-09", freq=pd.DateOffset(months=1)),
}
EXTRA_FEATURES = ["Freq_Trend", "Monetary_Trend", "ActiveDays_90d", "Month_sin", "Month_cos"]
ALL_FEATURES = FEATURE_COLUMNS + EXTRA_FEATURES
CACHE = data_prep.PROCESSED_DIR / "features_multi.csv"


def extra_features(before: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    t = before.rename(columns={"Customer ID": "CustomerID"}).copy()
    t["Revenue"] = t["Quantity"] * t["Price"]
    prev = t[(t["InvoiceDate"] >= snapshot - pd.Timedelta(days=60))
             & (t["InvoiceDate"] < snapshot - pd.Timedelta(days=30))].groupby("CustomerID")
    last = t[t["InvoiceDate"] >= snapshot - pd.Timedelta(days=30)].groupby("CustomerID")
    r90 = t[t["InvoiceDate"] >= snapshot - pd.Timedelta(days=90)]
    idx = pd.Index(sorted(t["CustomerID"].unique()), name="CustomerID")
    f = pd.DataFrame(index=idx)
    f["Freq_Trend"] = (last["Invoice"].nunique().reindex(idx).fillna(0)
                       - prev["Invoice"].nunique().reindex(idx).fillna(0))
    f["Monetary_Trend"] = (last["Revenue"].sum().reindex(idx).fillna(0)
                           - prev["Revenue"].sum().reindex(idx).fillna(0))
    f["ActiveDays_90d"] = (r90.assign(D=r90["InvoiceDate"].dt.normalize())
                           .groupby("CustomerID")["D"].nunique().reindex(idx).fillna(0))
    f["Month_sin"] = np.sin(2 * np.pi * snapshot.month / 12)
    f["Month_cos"] = np.cos(2 * np.pi * snapshot.month / 12)
    return f.reset_index()


def build_multi() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE)
    purchases, cancelled, _ = data_prep.clean_transactions(data_prep.load_raw())
    parts = []
    for group, snaps in list(SNAPSHOT_GROUPS.items()) + [("test", [SPLITS["test"]])]:
        for snap in snaps:
            labels, before, canc = data_prep.build_snapshot(purchases, cancelled, snap)
            feats = compute_customer_features(before, canc, labels, snap)
            feats = feats.merge(extra_features(before, snap), on="CustomerID", how="left")
            feats.insert(1, "snapshot_date", snap.strftime("%Y-%m-%d"))
            feats.insert(2, "group", group)
            parts.append(feats)
            print(f"{group} {snap.date()}: {len(feats)} khách, churn={feats['churn'].mean():.3f}")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(CACHE, index=False)
    return df


# ---------------------------------------------------------------- models
def make_models(seed: int):
    return {
        "Logistic Regression": lambda **p: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=seed, **p))]),
        "Random Forest": lambda **p: RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1, **p),
        "XGBoost": lambda **p: XGBClassifier(
            n_estimators=300, eval_metric="logloss", random_state=seed, n_jobs=-1, **p),
    }


GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1], "class_weight": [None, "balanced"]},
    "Random Forest": {"max_depth": [4, 6, 10], "min_samples_leaf": [5, 20, 50]},
    "XGBoost": {"max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1],
                "subsample": [0.8], "min_child_weight": [1, 10]},
}


def tune(name, Xtr, ytr, Xva, yva):
    make = make_models(0)[name]
    keys = list(GRIDS[name])
    params, rows = [], []
    for vals in itertools.product(*GRIDS[name].values()):
        p = dict(zip(keys, vals))
        s = make(**p).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
        params.append(p)
        rows.append({**{k: str(v) for k, v in p.items()}, "val_PR_AUC": average_precision_score(yva, s)})
    res = pd.DataFrame(rows)
    best = params[int(res["val_PR_AUC"].idxmax())]
    return best, res.sort_values("val_PR_AUC", ascending=False).reset_index(drop=True)


def fit_predict_seeds(name, params, X, y, Xnew):
    """Trung bình xác suất qua nhiều seed (LR không phụ thuộc seed nên chỉ chạy một lần)."""
    seeds = (0,) if name == "Logistic Regression" else SEEDS
    models = [make_models(s)[name](**params).fit(X, y) for s in seeds]
    return np.mean([m.predict_proba(Xnew)[:, 1] for m in models], axis=0), models


def bootstrap_ci(y, s, n=300, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(average_precision_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = build_multi()
    tr, va, ex = (df[df["group"] == g] for g in ("train", "val", "extra"))
    te = df[df["group"] == "test"]
    print(f"train={len(tr)}, val={len(va)}, extra={len(ex)}, test={len(te)}")
    yte = te["churn"].to_numpy()

    scores, best_params = {}, {}
    scores["Luật RFM"] = rfm_rule_score(te)
    refit = pd.concat([tr, va, ex])

    for name in GRIDS:
        best, res = tune(name, tr[ALL_FEATURES], tr["churn"], va[ALL_FEATURES], va["churn"])
        best_params[name] = {k: v for k, v in best.items()}
        res.to_csv(TABLES / f"g5b_tuning_{name.lower().replace(' ', '_')}.csv", index=False)
        s, models = fit_predict_seeds(name, best, refit[ALL_FEATURES], refit["churn"], te[ALL_FEATURES])
        scores[name] = s
        joblib.dump(models[0] if name == "Logistic Regression" else models,
                    MODELS / f"g5b_{name.lower().replace(' ', '_')}.joblib")
        print(f"{name}: best={best}  val PR-AUC={res.loc[0, 'val_PR_AUC']:.4f}")

    # ensemble: trung bình thứ hạng của 3 mô hình
    ens = np.mean([rankdata(scores[n]) / len(yte) for n in GRIDS], axis=0)
    scores["Ensemble (LR+RF+XGB)"] = ens

    rows = {}
    for name, s in scores.items():
        m = evaluate(yte, s)
        lo, hi = bootstrap_ci(yte, s)
        m["PR_AUC_CI95_low"], m["PR_AUC_CI95_high"] = lo, hi
        rows[name] = m
    table = pd.DataFrame(rows).T.round(4)
    table.index.name = "Model"
    table.to_csv(TABLES / "g5b_test_metrics.csv")
    (TABLES / "g5b_best_params.json").write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\nKết quả trên TEST (cải tiến):\n", table.to_string())


if __name__ == "__main__":
    main()
