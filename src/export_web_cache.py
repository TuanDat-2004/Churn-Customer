"""Đồng bộ dữ liệu cache cho Website ML Playground.

Chạy mỗi khi bạn cập nhật dữ liệu hoặc huấn luyện lại mô hình:
    python -m src.export_web_cache

Đầu ra (trong reports/tables/):
  - comparison_roc.json    : tọa độ đường cong ROC của 5 mô hình + Luật RFM
  - web_sample_data.npz    : mẫu chuẩn 25.000 Train / 25.000 Test cho Huấn luyện trực tiếp
  - web_data_overview.json : mẫu dữ liệu thô/sạch, độ nhạy churn, 26 đặc trưng, Calibration, Error Analysis
"""
from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.tree import export_text

from src.features import BASE_FEATURES, DEMO_FEATURES, FEATURE_COLUMNS, LOG_FEATURES, NEW_FEATURES
from src.splits import load_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "reports" / "tables"
MODELS = ROOT / "models"

COLORS = {
    "Luật RFM": "#71717a",
    "Logistic Regression": "#3b82f6",
    "Decision Tree": "#f59e0b",
    "Random Forest": "#22c55e",
    "XGBoost": "#ef4444",
    "KNN": "#a855f7",
}
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "KNN"]

FEAT_DESC = {
    "Recency": "Số ngày từ lần mua gần nhất đến ngày chốt",
    "Frequency": "Tổng số đơn hàng (ngày có mua) trước ngày chốt",
    "Monetary": "Tổng giá trị chi tiêu (đơn vị chuẩn hóa H&M)",
    "ProductDiversity": "Số loại sản phẩm (product_type_no) khác nhau đã mua",
    "OnlineRatio": "Tỷ lệ sản phẩm mua qua kênh Online (sales_channel_id=2)",
    "AOV": "Giá trị đơn hàng trung bình (Monetary / Frequency)",
    "AvgBasketSize": "Số lượng sản phẩm trung bình mỗi đơn hàng",
    "MonthlySpendStd": "Độ lệch chuẩn chi tiêu theo chu kỳ 30 ngày",
    "Frequency_30d": "Số đơn hàng trong 30 ngày gần nhất",
    "Frequency_90d": "Số đơn hàng trong 90 ngày gần nhất",
    "Monetary_30d": "Tổng chi tiêu trong 30 ngày gần nhất",
    "Monetary_90d": "Tổng chi tiêu trong 90 ngày gần nhất",
    "Ratio_Freq_90d": "Tỷ trọng đơn hàng 90 ngày gần nhất / tổng lịch sử",
    "Ratio_Monetary_90d": "Tỷ trọng chi tiêu 90 ngày gần nhất / tổng lịch sử",
    "Tenure": "Tuổi đời khách hàng (ngày từ lần mua đầu đến ngày chốt)",
    "IsOneTimeBuyer": "Cờ khách hàng chỉ mới mua đúng 1 lần (0 hoặc 1)",
    "AvgInterPurchaseDays": "Khoảng cách trung bình giữa các lần mua hàng (ngày)",
    "RecencyToIntervalRatio": "Tỷ lệ Recency / AvgInterPurchaseDays (độ trễ bất thường)",
    "Freq_Trend": "Chênh lệch tần suất 30 ngày gần nhất so với 30 ngày trước đó",
    "Monetary_Trend": "Chênh lệch chi tiêu 30 ngày gần nhất so với 30 ngày trước đó",
    "Age": "Độ tuổi khách hàng (điền thiếu bằng trung vị 32)",
    "ClubStatus": "Trạng thái hội viên H&M Club (2=Active, 1=Pre-create, 0=Left, -1=Missing)",
    "Frequency_log": "Biến đổi log1p(Frequency)",
    "Monetary_log": "Biến đổi log1p(Monetary)",
    "Tenure_log": "Biến đổi log1p(Tenure)",
    "AvgInterPurchase_log": "Biến đổi log1p(AvgInterPurchaseDays)",
}


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)

    # 1. Mẫu dữ liệu train/test gọn cho Live Training trên web
    tr = load_split("train", n=25_000, seed=42)
    te = load_split("test", n=50_000, seed=42)
    X_tr, y_tr = tr[FEATURE_COLUMNS].to_numpy(dtype=np.float32), tr["churn"].to_numpy(dtype=np.int8)
    X_te, y_te = te[FEATURE_COLUMNS].to_numpy(dtype=np.float32), te["churn"].to_numpy(dtype=np.int8)
    np.savez_compressed(TABLES / "web_sample_data.npz", X_tr=X_tr, y_tr=y_tr, X_te=X_te[:25_000], y_te=y_te[:25_000])

    # 2. Cache ROC Curves
    curves = []
    r = te["Recency"].rank(pct=True)
    f = 1 - te["Frequency"].rank(pct=True)
    m = 1 - te["Monetary"].rank(pct=True)
    rfm = ((r + f + m) / 3).to_numpy()
    fpr, tpr, _ = roc_curve(y_te, rfm)
    step = max(len(fpr) // 120, 1)
    curves.append({
        "name": "Luật RFM", "color": COLORS["Luật RFM"], "auc": round(float(roc_auc_score(y_te, rfm)), 4),
        "fpr": np.round(fpr[::step], 4).tolist(), "tpr": np.round(tpr[::step], 4).tolist(),
    })
    for name in MODEL_NAMES:
        slug = name.lower().replace(" ", "_")
        mdl = joblib.load(MODELS / f"best_{slug}.joblib")
        prob = mdl.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, prob)
        step = max(len(fpr) // 120, 1)
        curves.append({
            "name": name, "color": COLORS[name], "auc": round(float(roc_auc_score(y_te, prob)), 4),
            "fpr": np.round(fpr[::step], 4).tolist(), "tpr": np.round(tpr[::step], 4).tolist(),
        })
    (TABLES / "comparison_roc.json").write_text(json.dumps({"curves": curves}, ensure_ascii=False), encoding="utf-8")

    # 3. Mẫu dữ liệu thô vs sạch
    tx_raw = pd.read_csv(RAW / "transactions_train.csv", nrows=5)
    tx_raw["customer_id"] = tx_raw["customer_id"].str[:10] + "..."
    cu_raw = pd.read_csv(RAW / "customers.csv", nrows=5).fillna("NaN")
    cu_raw["customer_id"] = cu_raw["customer_id"].str[:10] + "..."
    cu_raw["postal_code"] = cu_raw["postal_code"].str[:10] + "..."
    ar_raw = pd.read_csv(RAW / "articles.csv", nrows=5)[
        ["article_id", "product_code", "prod_name", "product_type_no", "product_type_name", "product_group_name", "index_group_name"]
    ].fillna("NaN")

    hm_ord = pd.read_parquet(PROCESSED / "hm_orders.parquet").head(5)
    hm_ord["date"] = (pd.Timestamp("2018-09-20") + pd.to_timedelta(hm_ord["day"], unit="D")).dt.strftime("%Y-%m-%d")
    hm_ord["spend"] = hm_ord["spend"].round(3)
    hm_cus = pd.read_parquet(PROCESSED / "hm_customers.parquet").head(5).fillna("NaN")
    hm_typ = pd.read_parquet(PROCESSED / "hm_types.parquet").head(5)
    hm_typ["first_date"] = (pd.Timestamp("2018-09-20") + pd.to_timedelta(hm_typ["first_day"], unit="D")).dt.strftime("%Y-%m-%d")

    # 4. Độ nhạy ngưỡng churn (30, 60, 90, 120, 180 ngày)
    orders = pd.read_parquet(PROCESSED / "hm_orders.parquet")
    snap_day = (pd.Timestamp("2020-03-22") - pd.Timestamp("2018-09-20")).days
    active_cids = orders[orders["day"] < snap_day]["cid"].unique()
    after = orders[orders["day"] >= snap_day]
    gaps = orders.sort_values(["cid", "day"]).groupby("cid")["day"].diff().dropna().to_numpy()
    sens = []
    for w in [30, 60, 90, 120, 180]:
        bought = set(after[after["day"] < snap_day + w]["cid"].unique())
        churn_rate = float(1.0 - sum(1 for c in active_cids if c in bought) / len(active_cids))
        cov = float((gaps <= w).mean())
        sens.append({
            "window": w,
            "churn_rate": round(churn_rate * 100, 1),
            "active_rate": round((1 - churn_rate) * 100, 1),
            "repeat_coverage": round(cov * 100, 1),
            "is_selected": w == 90,
        })

    # 5. Bảng thống kê & danh mục 26 đặc trưng
    cleaning = pd.read_csv(TABLES / "g2_cleaning_report.csv").to_dict(orient="records")
    snaps = pd.read_csv(TABLES / "g2_churn_by_snapshot.csv").to_dict(orient="records")
    splits_tbl = pd.read_csv(TABLES / "g4_split_summary.csv").to_dict(orient="records")
    feat_means_map = pd.read_csv(TABLES / "g3_feature_means_by_churn.csv", index_col=0).to_dict(orient="index")

    features_catalog = []
    for feat in FEATURE_COLUMNS:
        grp = (
            "RFM & Hành vi gốc" if feat in BASE_FEATURES
            else "Xu hướng & Cửa sổ" if feat in NEW_FEATURES
            else "Nhân khẩu học" if feat in DEMO_FEATURES
            else "Biến đổi Log1p"
        )
        m_row = feat_means_map.get(feat, {})
        features_catalog.append({
            "name": feat,
            "group": grp,
            "desc": FEAT_DESC.get(feat, ""),
            "mean_active": round(float(m_row.get("Không churn (0)", 0)), 3),
            "mean_churn": round(float(m_row.get("Churn (1)", 0)), 3),
        })

    # 6. Calibration, Brier Score, Error Analysis & DT Rules
    X_sub, y_sub = X_te[:25_000], y_te[:25_000]
    cal_curves, brier_scores = [], []
    for name in MODEL_NAMES:
        slug = name.lower().replace(" ", "_")
        mdl = joblib.load(MODELS / f"best_{slug}.joblib")
        prob = mdl.predict_proba(X_sub)[:, 1]
        bs = round(float(brier_score_loss(y_sub, prob)), 4)
        frac_pos, mean_pred = calibration_curve(y_sub, prob, n_bins=10, strategy="quantile")
        cal_curves.append({
            "name": name, "color": COLORS[name], "brier": bs,
            "x": np.round(mean_pred, 4).tolist(), "y": np.round(frac_pos, 4).tolist(),
        })
        brier_scores.append({"Model": name, "Brier_Score": bs})

    xgb_mdl = joblib.load(MODELS / "best_xgboost.joblib")
    xgb_pred = (xgb_mdl.predict_proba(X_sub)[:, 1] >= 0.5).astype(int)
    df_err = pd.DataFrame(X_sub, columns=FEATURE_COLUMNS)[["Recency", "Frequency", "Monetary", "Tenure", "ProductDiversity", "Age"]]
    df_err["Group"] = np.select(
        [(y_sub == 1) & (xgb_pred == 1), (y_sub == 0) & (xgb_pred == 0), (y_sub == 0) & (xgb_pred == 1), (y_sub == 1) & (xgb_pred == 0)],
        ["TP (Đúng Churn)", "TN (Đúng Active)", "FP (Báo động giả)", "FN (Bỏ sót Churn)"],
        default="Other",
    )
    err_rows = df_err.groupby("Group")[["Recency", "Frequency", "Monetary", "Tenure", "ProductDiversity", "Age"]].mean().round(2).reset_index().to_dict(orient="records")

    dt_mdl = joblib.load(MODELS / "best_decision_tree.joblib")
    dt_rules = export_text(dt_mdl, feature_names=FEATURE_COLUMNS, max_depth=3)

    out = {
        "raw_samples": {
            "transactions": tx_raw.to_dict(orient="records"),
            "customers": cu_raw.to_dict(orient="records"),
            "articles": ar_raw.to_dict(orient="records"),
        },
        "clean_samples": {
            "hm_orders": hm_ord.to_dict(orient="records"),
            "hm_customers": hm_cus.to_dict(orient="records"),
            "hm_types": hm_typ.to_dict(orient="records"),
        },
        "cleaning_report": cleaning,
        "sensitivity": sens,
        "snapshots": snaps,
        "splits": splits_tbl,
        "features_catalog": features_catalog,
        "calibration": {"curves": cal_curves, "brier": sorted(brier_scores, key=lambda x: x["Brier_Score"])},
        "error_analysis": err_rows,
        "dt_rules": dt_rules,
    }
    (TABLES / "web_data_overview.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("Đồng bộ cache web thành công: web_sample_data.npz, comparison_roc.json, web_data_overview.json")


if __name__ == "__main__":
    main()
