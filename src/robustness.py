"""Kiểm tra độ chặt chẽ của kết quả (Giai đoạn 5c).

Hai phần, đều dùng SIÊU THAM SỐ CỐ ĐỊNH lấy từ g5b_best_params.json (đã chọn trên val trước đó),
không chỉnh lại theo tập test:

A. Ablation trên test 2011-09-09: thêm lần lượt từng cải tiến để biết cái nào có tác dụng.
     V0  1 ngày chốt (2010-09-09), 21 đặc trưng            (~ Giai đoạn 5)
     V1  + nhiều ngày chốt (2010-03 .. 2010-10)
     V2  + đặc trưng mới (xu hướng, số ngày hoạt động, mùa vụ)
     V3  + refit thêm các snapshot gần test (<= 2011-06-09)
   Kèm CI bootstrap CÓ GHÉP CẶP cho chênh lệch giữa V(k) và V(k-1).

B. Đánh giá nhiều ngày chốt test (rolling-origin): T = 2011-06-09, 07-09, 08-09, 09-09.
   Với mỗi T chỉ huấn luyện trên snapshot có nhãn kết thúc <= T, so với luật RFM,
   kèm CI bootstrap ghép cặp cho (mô hình - RFM). T >= 2011-06-09 để cửa sổ nhãn của tập val
   (dùng chọn tham số, kết thúc 2011-06-07) không chồng lên tập test.

Chạy:  python -m src.robustness
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src import data_prep
from src.features import FEATURE_COLUMNS, compute_customer_features
from src.modeling import TABLES, rfm_rule_score
from src.modeling_v2 import ALL_FEATURES, GRIDS, extra_features, make_models

SEEDS = (0, 1, 2)
MONTHLY = pd.date_range("2010-03-09", "2011-09-09", freq=pd.DateOffset(months=1))
CACHE = data_prep.PROCESSED_DIR / "features_monthly.csv"
WINDOW = pd.Timedelta(days=data_prep.CHURN_WINDOW_DAYS)
MODELS = list(GRIDS)


def build_monthly() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE)
    purchases, cancelled, _ = data_prep.clean_transactions(data_prep.load_raw())
    parts = []
    for snap in MONTHLY:
        labels, before, canc = data_prep.build_snapshot(purchases, cancelled, snap)
        feats = compute_customer_features(before, canc, labels, snap)
        feats = feats.merge(extra_features(before, snap), on="CustomerID", how="left")
        feats.insert(1, "snapshot_date", snap.strftime("%Y-%m-%d"))
        parts.append(feats)
        print(f"{snap.date()}: {len(feats)} khách, churn={feats['churn'].mean():.3f}")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(CACHE, index=False)
    return df


def load_params() -> dict:
    raw = json.loads((TABLES / "g5b_best_params.json").read_text(encoding="utf-8"))
    return raw


def score_all(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], params: dict) -> dict:
    """Điểm rủi ro của từng mô hình + ensemble (trung bình thứ hạng) + luật RFM trên tập test."""
    out = {"Luật RFM": rfm_rule_score(test)}
    for name in MODELS:
        seeds = (0,) if name == "Logistic Regression" else SEEDS
        preds = []
        for s in seeds:
            m = make_models(s)[name](**params[name]).fit(train[feats], train["churn"])
            preds.append(m.predict_proba(test[feats])[:, 1])
        out[name] = np.mean(preds, axis=0)
    out["Ensemble"] = np.mean([rankdata(out[n]) / len(test) for n in MODELS], axis=0)
    return out


def paired_bootstrap(y, s_a, s_b, n=500, seed=0):
    """CI 95% của AP(a) - AP(b) khi resample cùng chỉ số khách hàng."""
    rng = np.random.default_rng(seed)
    y, s_a, s_b = map(np.asarray, (y, s_a, s_b))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(average_precision_score(y[i], s_a[i]) - average_precision_score(y[i], s_b[i]))
    d = np.array(d)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def snaps(df, lo, hi):
    d = pd.to_datetime(df["snapshot_date"])
    return df[(d >= pd.Timestamp(lo)) & (d <= pd.Timestamp(hi))]


def part_a(df, params) -> None:
    test = snaps(df, "2011-09-09", "2011-09-09")
    y = test["churn"].to_numpy()
    F21, F26 = FEATURE_COLUMNS, ALL_FEATURES
    variants = {
        "V0 một ngày chốt, 21 đặc trưng": (snaps(df, "2010-09-09", "2010-09-09"), F21),
        "V1 + nhiều ngày chốt": (snaps(df, "2010-03-09", "2010-10-09"), F21),
        "V2 + đặc trưng mới": (snaps(df, "2010-03-09", "2010-10-09"), F26),
        "V3 + refit gần test": (snaps(df, "2010-03-09", "2011-06-09"), F26),
    }
    rows, ens_scores = [], {}
    for vname, (train, feats) in variants.items():
        sc = score_all(train, test, feats, params)
        ens_scores[vname] = sc["Ensemble"]
        row = {"Variant": vname, "n_train": len(train)}
        for m in MODELS + ["Ensemble", "Luật RFM"]:
            row[m] = round(average_precision_score(y, sc[m]), 4)
        rows.append(row)
        print(row)
    table = pd.DataFrame(rows)
    names = list(variants)
    for k in range(1, len(names)):
        lo, hi, p = paired_bootstrap(y, ens_scores[names[k]], ens_scores[names[k - 1]])
        table.loc[k, "dEnsemble_vs_prev"] = round(average_precision_score(y, ens_scores[names[k]])
                                                   - average_precision_score(y, ens_scores[names[k - 1]]), 4)
        table.loc[k, "CI95_low"], table.loc[k, "CI95_high"] = round(lo, 4), round(hi, 4)
        table.loc[k, "P(delta>0)"] = round(p, 3)
    table.to_csv(TABLES / "g5c_ablation.csv", index=False)
    print("\n[A] Ablation (PR-AUC trên test 2011-09-09):\n", table.to_string(index=False))


def part_b(df, params) -> None:
    rows, deltas = [], {m: [] for m in MODELS + ["Ensemble"]}
    tests = pd.to_datetime(["2011-06-09", "2011-07-09", "2011-08-09", "2011-09-09"])
    for T in tests:
        d = pd.to_datetime(df["snapshot_date"])
        train = df[d + WINDOW <= T]
        test = df[d == T]
        y = test["churn"].to_numpy()
        sc = score_all(train, test, ALL_FEATURES, params)
        row = {"Test snapshot": T.date(), "n_train": len(train), "n_test": len(test),
               "Base_rate": round(y.mean(), 3)}
        for m in ["Luật RFM"] + MODELS + ["Ensemble"]:
            row[m] = round(average_precision_score(y, sc[m]), 4)
        for m in MODELS + ["Ensemble"]:
            lo, hi, p = paired_bootstrap(y, sc[m], sc["Luật RFM"])
            row[f"d_{m}_vs_RFM_CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
            deltas[m].append(row[m] - row["Luật RFM"])
        rows.append(row)
        print(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "g5c_rolling.csv", index=False)
    summary = pd.DataFrame({
        "mean_PR_AUC": {m: round(table[m].mean(), 4) for m in ["Luật RFM"] + MODELS + ["Ensemble"]},
        "mean_delta_vs_RFM": {m: round(float(np.mean(v)), 4) for m, v in deltas.items()},
        "n_snapshots_better_than_RFM": {m: f"{int((np.array(v) > 0).sum())}/{len(v)}"
                                        for m, v in deltas.items()},
    })
    summary.to_csv(TABLES / "g5c_rolling_summary.csv")
    print("\n[B] Rolling-origin (PR-AUC theo từng ngày chốt test):\n", table.to_string(index=False))
    print("\nTổng hợp:\n", summary.to_string())


def main() -> None:
    df = build_monthly()
    params = load_params()
    part_a(df, params)
    part_b(df, params)


if __name__ == "__main__":
    main()
