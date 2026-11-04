"""Chọn bộ đặc trưng cuối cùng và huấn luyện mô hình cuối (Giai đoạn 6b).

Sau Giai đoạn 5c/6: Month_sin/cos chỉ là mã định danh ngày chốt, hai đặc trưng xu hướng không
đóng góp, nhiều đặc trưng trùng thông tin với Recency. Ở đây so sánh các bộ đặc trưng gọn hơn.

Nguyên tắc chọn (tránh nhìn test): chỉ dùng PR-AUC của ensemble trên TẬP VAL (snapshot 2011-01..03)
sau khi chỉnh lại siêu tham số trên val cho TỪNG bộ đặc trưng. Sau khi chọn mới báo cáo kết quả
rolling-origin trên 4 ngày chốt test (kết quả của mọi bộ đều được in ra để minh bạch).

Chạy:  python -m src.final_model
Đầu ra: reports/tables/g6b_*.csv|json, models/final_{logistic_regression,random_forest,xgboost}.joblib,
        models/final_features.json
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src import data_prep
from src.features import FEATURE_COLUMNS
from src.modeling import MODELS as MODELS_DIR, TABLES
from src.modeling_v2 import GRIDS, SEEDS, make_models, tune
from src.robustness import WINDOW, paired_bootstrap, score_all, snaps

NAMES = list(GRIDS)
LOG_COLS = {"Frequency_log", "Monetary_log", "Tenure_log", "AvgInterPurchase_log"}

FEATURE_SETS = {
    "F26 hiện tại (21 + trend + mùa vụ + ActiveDays)": FEATURE_COLUMNS
    + ["Freq_Trend", "Monetary_Trend", "ActiveDays_90d", "Month_sin", "Month_cos"],
    "F21 gốc (Giai đoạn 3)": FEATURE_COLUMNS,
    "F22 = F21 + ActiveDays_90d": FEATURE_COLUMNS + ["ActiveDays_90d"],
    "F18 = F22 bỏ cột log trùng lặp": [c for c in FEATURE_COLUMNS if c not in LOG_COLS]
    + ["ActiveDays_90d"],
}


def val_ensemble_ap(train, val, feats, params) -> float:
    s = score_all(train, val, feats, params)
    return float(average_precision_score(val["churn"], s["Ensemble"]))


def main() -> None:
    df = pd.read_csv(data_prep.PROCESSED_DIR / "features_monthly.csv")
    train = snaps(df, "2010-03-09", "2010-10-09")
    val = snaps(df, "2011-01-09", "2011-03-09")

    # 1) Chỉnh tham số trên val + chấm điểm val cho từng bộ đặc trưng
    best, rows = {}, []
    for fs, feats in FEATURE_SETS.items():
        best[fs] = {}
        for n in NAMES:
            b, _ = tune(n, train[feats], train["churn"], val[feats], val["churn"])
            best[fs][n] = b
        ap = val_ensemble_ap(train, val, feats, best[fs])
        rows.append({"Feature set": fs, "n_features": len(feats), "val_PR_AUC_ensemble": round(ap, 4)})
        print(rows[-1])
    sel = pd.DataFrame(rows)
    sel.to_csv(TABLES / "g6b_feature_set_selection.csv", index=False)
    chosen = sel.sort_values("val_PR_AUC_ensemble", ascending=False).iloc[0]["Feature set"]
    print("\nChọn theo VAL:", chosen)

    # 2) Rolling-origin trên 4 ngày chốt test cho mọi bộ đặc trưng
    tests = pd.to_datetime(["2011-06-09", "2011-07-09", "2011-08-09", "2011-09-09"])
    d_all = pd.to_datetime(df["snapshot_date"])
    out_rows, deltas = [], {}
    for fs, feats in FEATURE_SETS.items():
        ap_ens, ap_rfm, ci = [], [], []
        for T in tests:
            tr, te = df[d_all + WINDOW <= T], df[d_all == T]
            sc = score_all(tr, te, feats, best[fs])
            y = te["churn"].to_numpy()
            ap_ens.append(average_precision_score(y, sc["Ensemble"]))
            ap_rfm.append(average_precision_score(y, sc["Luật RFM"]))
            lo, hi, _ = paired_bootstrap(y, sc["Ensemble"], sc["Luật RFM"])
            ci.append(f"[{lo:+.3f},{hi:+.3f}]")
        out_rows.append({
            "Feature set": fs, "chosen_by_val": fs == chosen,
            **{f"Ens_{t.date()}": round(a, 4) for t, a in zip(tests, ap_ens)},
            "Ens_mean": round(float(np.mean(ap_ens)), 4),
            "RFM_mean": round(float(np.mean(ap_rfm)), 4),
            "mean_delta_vs_RFM": round(float(np.mean(ap_ens) - np.mean(ap_rfm)), 4),
            "better_than_RFM": f"{sum(a > b for a, b in zip(ap_ens, ap_rfm))}/{len(tests)}",
            "CI95_vs_RFM_per_snapshot": " ".join(ci),
        })
    res = pd.DataFrame(out_rows)
    res.to_csv(TABLES / "g6b_rolling_by_feature_set.csv", index=False)
    print("\nRolling-origin trên test:\n", res.drop(columns="CI95_vs_RFM_per_snapshot").to_string(index=False))
    print("\nCI ensemble - RFM theo từng ngày chốt:")
    for r in out_rows:
        print(" ", r["Feature set"], r["CI95_vs_RFM_per_snapshot"])

    # 3) Huấn luyện mô hình cuối trên toàn bộ dữ liệu có nhãn kết thúc trước 2011-09-09
    feats, params = FEATURE_SETS[chosen], best[chosen]
    refit = snaps(df, "2010-03-09", "2011-06-09")
    for n in NAMES:
        seeds = (0,) if n == "Logistic Regression" else SEEDS
        models = [make_models(s)[n](**params[n]).fit(refit[feats], refit["churn"]) for s in seeds]
        joblib.dump(models[0] if n == "Logistic Regression" else models,
                    MODELS_DIR / f"final_{n.lower().replace(' ', '_')}.joblib")
    (MODELS_DIR / "final_features.json").write_text(
        json.dumps({"feature_set": chosen, "features": feats}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (TABLES / "g6b_final_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Đã lưu mô hình cuối với", len(feats), "đặc trưng.")


if __name__ == "__main__":
    main()
