"""Tính đặc trưng khách hàng H&M cho một ngày chốt (Giai đoạn 3).

Dùng chung cho mọi ngày chốt. Mọi đặc trưng chỉ dùng đơn hàng có day < snapshot (kiểm tra bằng assert)
nên không rò rỉ dữ liệu. "Đơn hàng" = (khách, ngày mua); H&M không có hóa đơn hủy và không có Quantity,
nên CancelRate của bản Online Retail II được thay bằng OnlineRatio, và thêm Age / ClubStatus.
"""
import numpy as np
import pandas as pd

RECENT_WINDOWS = (30, 90)  # số ngày ngay trước ngày chốt

BASE_FEATURES = [
    "Recency", "Frequency", "Monetary", "ProductDiversity", "OnlineRatio", "AOV", "AvgBasketSize",
    "MonthlySpendStd",
]
NEW_FEATURES = [
    "Frequency_30d", "Frequency_90d", "Monetary_30d", "Monetary_90d",
    "Ratio_Freq_90d", "Ratio_Monetary_90d",
    "Tenure", "IsOneTimeBuyer", "AvgInterPurchaseDays", "RecencyToIntervalRatio",
    "Freq_Trend", "Monetary_Trend",
]
DEMO_FEATURES = ["Age", "ClubStatus"]
LOG_FEATURES = ["Frequency_log", "Monetary_log", "Tenure_log", "AvgInterPurchase_log"]
FEATURE_COLUMNS = BASE_FEATURES + NEW_FEATURES + DEMO_FEATURES + LOG_FEATURES


def compute_customer_features(orders: pd.DataFrame, types: pd.DataFrame, customers: pd.DataFrame,
                              snap_day: int) -> pd.DataFrame:
    """Trả về bảng [cid] + FEATURE_COLUMNS, mỗi dòng một khách có mua trước ngày chốt.

    orders    : cột cid, day, items, spend, online (đã lọc day < snap_day)
    types     : cột cid, ptype, first_day (đã lọc first_day < snap_day)
    customers : cột cid (= vị trí dòng), age, club
    snap_day  : ngày chốt tính bằng số ngày từ 2018-09-20
    """
    assert orders["day"].max() < snap_day, "Rò rỉ dữ liệu: giao dịch sau ngày chốt"
    assert types["first_day"].max() < snap_day, "Rò rỉ dữ liệu: loại sản phẩm sau ngày chốt"
    g = orders.groupby("cid")
    a = g.agg(last=("day", "max"), first=("day", "min"), n=("day", "size"), money=("spend", "sum"),
              items=("items", "sum"), online=("online", "sum"))
    f = pd.DataFrame(index=a.index)
    f["Recency"] = snap_day - a["last"]
    f["Frequency"] = a["n"]
    f["Monetary"] = a["money"]
    f["ProductDiversity"] = types.groupby("cid").size().reindex(a.index).fillna(0)
    f["OnlineRatio"] = a["online"] / a["items"]
    f["AOV"] = a["money"] / a["n"]
    f["AvgBasketSize"] = a["items"] / a["n"]

    # độ biến động chi tiêu theo "tháng" 30 ngày tính ngược từ ngày chốt (chỉ các kỳ có mua)
    m = (snap_day - 1 - orders["day"].to_numpy()) // 30
    per = orders.assign(m=m).groupby(["cid", "m"])["spend"].sum()
    f["MonthlySpendStd"] = per.groupby("cid").std().reindex(a.index).fillna(0)

    # cửa sổ gần ngày chốt
    for w in RECENT_WINDOWS:
        r = orders[orders["day"] >= snap_day - w].groupby("cid")
        f[f"Frequency_{w}d"] = r.size().reindex(a.index).fillna(0)
        f[f"Monetary_{w}d"] = r["spend"].sum().reindex(a.index).fillna(0)
    f["Ratio_Freq_90d"] = f["Frequency_90d"] / f["Frequency"]
    f["Ratio_Monetary_90d"] = (f["Monetary_90d"] / f["Monetary"]).clip(0, 1)

    # xu hướng: 30 ngày gần nhất so với 30 ngày trước đó
    prev = orders[(orders["day"] >= snap_day - 60) & (orders["day"] < snap_day - 30)].groupby("cid")
    f["Freq_Trend"] = f["Frequency_30d"] - prev.size().reindex(a.index).fillna(0)
    f["Monetary_Trend"] = f["Monetary_30d"] - prev["spend"].sum().reindex(a.index).fillna(0)

    # vòng đời & nhịp mua
    f["Tenure"] = snap_day - a["first"]
    f["IsOneTimeBuyer"] = (a["n"] == 1).astype(int)
    avg_gap = (a["last"] - a["first"]) / (a["n"] - 1).where(a["n"] > 1)
    # Khách mua 1 ngày chưa có khoảng cách thật: dùng cận dưới đã biết = Tenure
    f["AvgInterPurchaseDays"] = avg_gap.fillna(f["Tenure"])
    f["RecencyToIntervalRatio"] = f["Recency"] / f["AvgInterPurchaseDays"].clip(lower=1)

    # nhân khẩu học (thiếu tuổi -> trung vị; trạng thái thiếu giữ mã -1)
    age = customers["age"].to_numpy()
    f["Age"] = np.where(np.isnan(age[f.index]), np.nanmedian(age), age[f.index])
    f["ClubStatus"] = customers["club"].to_numpy()[f.index]

    f["Frequency_log"] = np.log1p(f["Frequency"])
    f["Monetary_log"] = np.log1p(f["Monetary"].clip(lower=0))
    f["Tenure_log"] = np.log1p(f["Tenure"])
    f["AvgInterPurchase_log"] = np.log1p(f["AvgInterPurchaseDays"])

    out = f[FEATURE_COLUMNS].astype("float32")
    assert out.notna().all().all(), "Còn giá trị thiếu trong đặc trưng"
    out.insert(0, "cid", out.index.astype("int32"))
    return out.reset_index(drop=True)
