"""Tính đặc trưng khách hàng cho một ngày chốt (Giai đoạn 3).

Dùng chung cho mọi ngày chốt A/B/C của Giai đoạn 4. Mọi đặc trưng chỉ dùng giao dịch
có InvoiceDate < snapshot (được kiểm tra bằng assert) nên không rò rỉ dữ liệu.
"""
import numpy as np
import pandas as pd

RECENT_WINDOWS = (30, 90)  # số ngày ngay trước ngày chốt

BASE_FEATURES = [
    "Recency", "Frequency", "Monetary", "ProductDiversity", "CancelRate", "AOV", "MonthlySpendStd",
]
NEW_FEATURES = [
    "Frequency_30d", "Frequency_90d", "Monetary_30d", "Monetary_90d",
    "Ratio_Freq_90d", "Ratio_Monetary_90d",
    "Tenure", "IsOneTimeBuyer", "AvgInterPurchaseDays", "RecencyToIntervalRatio",
]
LOG_FEATURES = ["Frequency_log", "Monetary_log", "Tenure_log", "AvgInterPurchase_log"]
FEATURE_COLUMNS = BASE_FEATURES + NEW_FEATURES + LOG_FEATURES


def compute_customer_features(trans: pd.DataFrame, cancelled: pd.DataFrame,
                              labels: pd.DataFrame, snapshot) -> pd.DataFrame:
    """Trả về bảng [CustomerID, churn] + FEATURE_COLUMNS, mỗi dòng một khách có nhãn.

    trans / cancelled : giao dịch mua / hóa đơn hủy TRƯỚC ngày chốt, cột "Customer ID"
    labels            : cột CustomerID, churn (từ build_snapshot)
    """
    snapshot = pd.Timestamp(snapshot)
    t = trans.rename(columns={"Customer ID": "CustomerID"}).copy()
    c = cancelled.rename(columns={"Customer ID": "CustomerID"})
    assert t["InvoiceDate"].max() < snapshot, "Rò rỉ dữ liệu: giao dịch sau ngày chốt"
    assert c["InvoiceDate"].max() < snapshot, "Rò rỉ dữ liệu: hóa đơn hủy sau ngày chốt"
    t["Revenue"] = t["Quantity"] * t["Price"]
    g = t.groupby("CustomerID")

    f = pd.DataFrame(index=pd.Index(sorted(t["CustomerID"].unique()), name="CustomerID"))
    f["Recency"] = (snapshot - g["InvoiceDate"].max()).dt.days
    f["Frequency"] = g["Invoice"].nunique()
    f["Monetary"] = g["Revenue"].sum()
    f["ProductDiversity"] = g["StockCode"].nunique()
    f["AOV"] = f["Monetary"] / f["Frequency"]

    cancelled_n = c.groupby("CustomerID")["Invoice"].nunique().reindex(f.index).fillna(0)
    f["CancelRate"] = cancelled_n / (f["Frequency"] + cancelled_n)

    monthly = t.assign(YM=t["InvoiceDate"].dt.to_period("M")).groupby(["CustomerID", "YM"])["Revenue"].sum()
    f["MonthlySpendStd"] = monthly.groupby("CustomerID").std().reindex(f.index).fillna(0)

    # --- cửa sổ gần ngày chốt
    for w in RECENT_WINDOWS:
        recent = t[t["InvoiceDate"] >= snapshot - pd.Timedelta(days=w)].groupby("CustomerID")
        f[f"Frequency_{w}d"] = recent["Invoice"].nunique().reindex(f.index).fillna(0)
        f[f"Monetary_{w}d"] = recent["Revenue"].sum().reindex(f.index).fillna(0)
    f["Ratio_Freq_90d"] = f["Frequency_90d"] / f["Frequency"]
    f["Ratio_Monetary_90d"] = (f["Monetary_90d"] / f["Monetary"]).clip(0, 1)

    # --- vòng đời & nhịp mua (tính theo ngày mua, nhiều hóa đơn cùng ngày coi là 1 lần)
    f["Tenure"] = (snapshot - g["InvoiceDate"].min()).dt.days
    days = t.assign(D=t["InvoiceDate"].dt.normalize()).drop_duplicates(["CustomerID", "D"])
    n_days = days.groupby("CustomerID")["D"].nunique().reindex(f.index)
    f["IsOneTimeBuyer"] = (n_days == 1).astype(int)
    span = (days.groupby("CustomerID")["D"].max() - days.groupby("CustomerID")["D"].min()).dt.days
    avg_gap = (span / (n_days - 1)).reindex(f.index)
    # Khách mua 1 ngày chưa có khoảng cách thật: dùng cận dưới đã biết = số ngày từ lần mua đầu đến ngày chốt
    f["AvgInterPurchaseDays"] = avg_gap.fillna(f["Tenure"])
    f["RecencyToIntervalRatio"] = f["Recency"] / f["AvgInterPurchaseDays"].clip(lower=1)

    f["Frequency_log"] = np.log1p(f["Frequency"])
    f["Monetary_log"] = np.log1p(f["Monetary"].clip(lower=0))
    f["Tenure_log"] = np.log1p(f["Tenure"])
    f["AvgInterPurchase_log"] = np.log1p(f["AvgInterPurchaseDays"])

    out = labels[["CustomerID", "churn"]].merge(f.reset_index(), on="CustomerID", how="left")
    assert out[FEATURE_COLUMNS].notna().all().all(), "Còn giá trị thiếu trong đặc trưng"
    return out[["CustomerID", "churn"] + FEATURE_COLUMNS]
