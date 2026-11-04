"""Chia tập theo thời gian (Giai đoạn 4).

Mỗi tập là một ngày chốt (snapshot) riêng, có nhãn churn trong 90 ngày kế tiếp:
  A (train) : 2010-09-09  -> cửa sổ nhãn kết thúc 2010-12-08
  B (val)   : 2011-03-09  -> cửa sổ nhãn kết thúc 2011-06-07
  C (test)  : 2011-09-09  -> cửa sổ nhãn kết thúc 2011-12-08

Các ngày chốt cách nhau >= 90 ngày nên cửa sổ nhãn của tập trước luôn kết thúc
trước ngày chốt của tập sau: không có khách hàng/giao dịch nào bị dùng làm nhãn
của tập này rồi lại làm đặc trưng "tương lai" của tập kia theo chiều ngược.
"""
import pandas as pd

from src import data_prep
from src.features import FEATURE_COLUMNS, compute_customer_features

SPLITS = {
    "train": pd.Timestamp("2010-09-09"),
    "val": pd.Timestamp("2011-03-09"),
    "test": pd.Timestamp("2011-09-09"),
}


def build_split_features(purchases: pd.DataFrame, cancelled: pd.DataFrame) -> dict:
    """Trả về {tên tập: bảng [CustomerID, snapshot_date, churn] + FEATURE_COLUMNS}."""
    out = {}
    for name, snap in SPLITS.items():
        labels, before, canc_before = data_prep.build_snapshot(purchases, cancelled, snap)
        feats = compute_customer_features(before, canc_before, labels, snap)
        feats.insert(1, "snapshot_date", snap.strftime("%Y-%m-%d"))
        out[name] = feats
    return out


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(data_prep.PROCESSED_DIR / f"features_{name}.csv")


def check_no_leakage():
    """Kiểm tra thứ tự thời gian giữa các tập."""
    snaps = list(SPLITS.values())
    window = pd.Timedelta(days=data_prep.CHURN_WINDOW_DAYS)
    for a, b in zip(snaps, snaps[1:]):
        assert a + window <= b, "Cửa sổ nhãn của tập trước chồng lấn ngày chốt của tập sau"
    return True
