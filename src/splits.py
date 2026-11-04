"""Chia tập theo thời gian (Giai đoạn 4).

Mỗi tập là một ngày chốt (snapshot) riêng, có nhãn churn trong 90 ngày kế tiếp:
  train : 2019-06-22  -> cửa sổ nhãn kết thúc 2019-09-19
  val   : 2019-12-22  -> cửa sổ nhãn kết thúc 2020-03-20
  test  : 2020-06-22  -> cửa sổ nhãn kết thúc 2020-09-19

Các ngày chốt cách nhau >= 90 ngày nên cửa sổ nhãn của tập trước luôn kết thúc trước ngày chốt của tập sau.
"""
import pandas as pd

from src import data_prep

SPLITS = {
    "train": pd.Timestamp("2019-06-22"),
    "val": pd.Timestamp("2019-12-22"),
    "test": pd.Timestamp("2020-06-22"),
}


def load_split(name: str, n: int | None = None, seed: int = 0) -> pd.DataFrame:
    return data_prep.load_snapshot(SPLITS[name], n=n, seed=seed)


def check_no_leakage():
    """Kiểm tra thứ tự thời gian giữa các tập."""
    snaps = list(SPLITS.values())
    window = pd.Timedelta(days=data_prep.CHURN_WINDOW_DAYS)
    for a, b in zip(snaps, snaps[1:]):
        assert a + window <= b, "Cửa sổ nhãn của tập trước chồng lấn ngày chốt của tập sau"
    assert snaps[-1] + window - pd.Timedelta(days=1) <= data_prep.DATA_END
    return True
