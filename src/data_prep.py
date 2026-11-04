"""Nạp dữ liệu H&M, gán nhãn churn và dựng bảng đặc trưng theo ngày chốt (Giai đoạn 1-3).

Dữ liệu thô (CSV 3,5 GB) đã được src/hm_convert.py chuyển thành parquet. Ngày được lưu dạng số nguyên
"số ngày kể từ 2018-09-20" (EPOCH) để tiết kiệm RAM; dùng day_of / date_of để đổi qua lại.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import hm_convert
from src.features import FEATURE_COLUMNS, compute_customer_features

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

EPOCH = hm_convert.EPOCH                       # 2018-09-20, ngày giao dịch đầu tiên
DATA_END = pd.Timestamp("2020-09-22")          # ngày giao dịch cuối cùng
CHURN_WINDOW_DAYS = 90                         # ngưỡng churn (căn cứ EDA: ~85% khoảng cách mua lại <= 90 ngày)
SNAPSHOT_DATE = pd.Timestamp("2020-06-22")     # ngày chốt tập test (cửa sổ nhãn kết thúc 2020-09-19)


def day_of(date) -> int:
    return (pd.Timestamp(date) - EPOCH).days


def date_of(day: int) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(days=int(day))


_CACHE: dict = {}


def load_data():
    """Trả về (orders, types, customers); đọc một lần rồi giữ trong bộ nhớ."""
    if not _CACHE:
        _CACHE["orders"] = hm_convert.load_orders()
        _CACHE["types"] = hm_convert.load_types()
        _CACHE["customers"] = hm_convert.load_customers()
    return _CACHE["orders"], _CACHE["types"], _CACHE["customers"]


def snapshot_path(snapshot) -> Path:
    return PROCESSED_DIR / f"features_{pd.Timestamp(snapshot).strftime('%Y%m%d')}.parquet"


def build_snapshot(snapshot, window_days: int = CHURN_WINDOW_DAYS, use_cache: bool = True) -> pd.DataFrame:
    """Bảng [cid, churn] + FEATURE_COLUMNS cho một ngày chốt (toàn bộ khách có mua trước ngày chốt).

    Quy ước:
      - Quá khứ  : day <  snapshot  (dùng để tính đặc trưng)
      - Tương lai: snapshot <= day < snapshot + window_days (chỉ dùng để gán nhãn)
      - churn = 1 nếu khách KHÔNG có đơn nào trong cửa sổ tương lai
    """
    snapshot = pd.Timestamp(snapshot)
    path = snapshot_path(snapshot)
    if use_cache and path.exists():
        return pd.read_parquet(path)
    s = day_of(snapshot)
    if snapshot + pd.Timedelta(days=window_days - 1) > DATA_END:
        raise ValueError("Dữ liệu không đủ phủ cửa sổ quan sát sau ngày chốt.")
    orders, types, customers = load_data()
    before = orders[orders["day"] < s]
    future = orders[(orders["day"] >= s) & (orders["day"] < s + window_days)]
    feats = compute_customer_features(before, types[types["first_day"] < s], customers, s)
    active = np.unique(future["cid"].to_numpy())
    feats.insert(1, "churn", (~feats["cid"].isin(active)).astype("int8"))
    assert feats["cid"].is_unique
    feats.to_parquet(path, index=False)
    return feats


def load_snapshot(snapshot, n: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Đọc bảng đặc trưng đã lưu; n = lấy mẫu ngẫu nhiên n khách (None = toàn bộ)."""
    df = build_snapshot(snapshot)
    if n is not None and n < len(df):
        df = df.sample(n, random_state=seed)
    df = df.reset_index(drop=True)
    df.insert(2, "snapshot_date", pd.Timestamp(snapshot).strftime("%Y-%m-%d"))
    return df
