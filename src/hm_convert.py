"""Chuyển dữ liệu thô H&M (CSV, 3,5 GB) sang parquet gọn nhẹ (Giai đoạn 1 – H&M).

Chạy một lần:  python -m src.hm_convert
Đầu ra (trong data/processed/):
  hm_transactions.parquet : cid (int32), day (int16, số ngày từ 2018-09-20), article (int32), price (float32), channel (int8)
  hm_customers.parquet    : cid (int32), age (float32), club (int8), news (int8)
Mã khách hàng 64 ký tự được đổi thành số nguyên cid (thứ tự dòng trong customers.csv) để tiết kiệm RAM.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
EPOCH = pd.Timestamp("2018-09-20")

CLUB = {"ACTIVE": 0, "PRE-CREATE": 1, "LEFT CLUB": 2}
NEWS = {"NONE": 0, "Regularly": 1, "Monthly": 2}


def convert(chunksize: int = 2_000_000):
    OUT.mkdir(parents=True, exist_ok=True)
    cust = pd.read_csv(RAW / "customers.csv", usecols=["customer_id", "club_member_status",
                                                       "fashion_news_frequency", "age"])
    ids = pd.Index(cust["customer_id"])
    assert ids.is_unique
    c = pd.DataFrame({
        "cid": np.arange(len(cust), dtype="int32"),
        "age": cust["age"].astype("float32"),
        "club": cust["club_member_status"].map(CLUB).fillna(-1).astype("int8"),
        "news": cust["fashion_news_frequency"].map(NEWS).fillna(-1).astype("int8"),
    })
    c.to_parquet(OUT / "hm_customers.parquet", index=False)

    parts = []
    reader = pd.read_csv(RAW / "transactions_train.csv", chunksize=chunksize,
                         dtype={"article_id": "int32", "sales_channel_id": "int8", "price": "float32"})
    for i, ch in enumerate(reader):
        cid = ids.get_indexer(ch["customer_id"]).astype("int32")
        assert (cid >= 0).all(), "Có giao dịch của khách không có trong customers.csv"
        day = (pd.to_datetime(ch["t_dat"]) - EPOCH).dt.days.astype("int16")
        parts.append(pd.DataFrame({
            "cid": cid, "day": day.to_numpy(), "article": ch["article_id"].to_numpy(),
            "price": ch["price"].to_numpy(), "channel": ch["sales_channel_id"].to_numpy(),
        }))
        print(f"chunk {i}: {sum(len(p) for p in parts):,} dòng", flush=True)
    t = pd.concat(parts, ignore_index=True)
    t = t.sort_values(["cid", "day"], kind="stable").reset_index(drop=True)
    t.to_parquet(OUT / "hm_transactions.parquet", index=False)
    print("Xong:", len(t), "giao dịch;", t["cid"].nunique(), "khách có mua;", len(c), "khách tổng")


def make_orders():
    """Gộp giao dịch thành "đơn hàng" = (khách, ngày) và bảng khách–loại sản phẩm lần đầu mua.

    hm_orders.parquet : cid, day, items (số món), spend (tổng giá), online (số món mua online)
    hm_types.parquet  : cid, ptype (product_type_no), first_day (ngày đầu mua loại này)
    Một khách mua nhiều món trong cùng ngày = 1 lần mua (như quy ước "ngày mua" ở Online Retail II).
    """
    t = load_transactions()          # đã sắp theo (cid, day)
    cid, day = t["cid"].to_numpy(), t["day"].to_numpy()
    new = np.empty(len(t), dtype=bool)
    new[0] = True
    new[1:] = (cid[1:] != cid[:-1]) | (day[1:] != day[:-1])
    starts = np.flatnonzero(new)
    orders = pd.DataFrame({
        "cid": cid[starts], "day": day[starts],
        "items": np.diff(np.append(starts, len(t))).astype("int16"),
        "spend": np.add.reduceat(t["price"].to_numpy(), starts).astype("float32"),
        "online": np.add.reduceat((t["channel"].to_numpy() == 2).astype("int16"), starts).astype("int16"),
    })
    orders.to_parquet(OUT / "hm_orders.parquet", index=False)
    print("orders:", len(orders))

    art = pd.read_csv(RAW / "articles.csv", usecols=["article_id", "product_type_no"])
    pt = art["product_type_no"].to_numpy()[pd.Index(art["article_id"]).get_indexer(t["article"])]
    types = pd.DataFrame({"cid": cid, "ptype": pt.astype("int16"), "first_day": day})
    del t
    types = types.drop_duplicates(["cid", "ptype"], keep="first").reset_index(drop=True)  # giữ ngày sớm nhất
    types.to_parquet(OUT / "hm_types.parquet", index=False)
    print("types:", len(types))


def load_orders() -> pd.DataFrame:
    return pd.read_parquet(OUT / "hm_orders.parquet")


def load_types() -> pd.DataFrame:
    return pd.read_parquet(OUT / "hm_types.parquet")


def load_transactions() -> pd.DataFrame:
    return pd.read_parquet(OUT / "hm_transactions.parquet")


def load_customers() -> pd.DataFrame:
    return pd.read_parquet(OUT / "hm_customers.parquet")


if __name__ == "__main__":
    import sys
    if "--orders-only" not in sys.argv:
        convert()
    make_orders()

