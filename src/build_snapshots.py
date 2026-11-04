"""Dựng bảng đặc trưng + nhãn cho mọi ngày chốt hằng tháng (22 mỗi tháng) và lưu parquet.

Chạy:  python -m src.build_snapshots
Gồm 3 ngày chốt chia tập (train/val/test, xem splits.py) và các ngày chốt hằng tháng dùng cho huấn luyện
nhiều ngày chốt / kiểm định rolling-origin (Giai đoạn 5b-5c).
"""
import time

import pandas as pd

from src import data_prep

MONTHLY = pd.date_range("2019-03-22", "2020-06-22", freq=pd.DateOffset(months=1))


def main():
    for snap in MONTHLY:
        t0 = time.time()
        df = data_prep.build_snapshot(snap, use_cache=False)
        print(f"{snap.date()}: {len(df):,} khách, churn={df['churn'].mean():.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

