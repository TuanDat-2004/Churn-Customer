"""Làm sạch dữ liệu và gán nhãn churn (Giai đoạn 1-2).

Toàn bộ logic dùng chung cho notebook 01_eda, 02_labeling và (sau này) các
ngày chốt A/B/C của Giai đoạn 4, để mọi bước đều tái lập được bằng code.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
RAW_CACHE = ROOT / "data" / "raw" / "_raw_cache.pkl"  # cache để khỏi đọc Excel mỗi lần
PROCESSED_DIR = ROOT / "data" / "processed"

CHURN_WINDOW_DAYS = 90                      # ngưỡng churn đã chốt ở Giai đoạn 1
SNAPSHOT_DATE = pd.Timestamp("2011-09-09")  # ngày chốt tập test (dữ liệu kết thúc 2011-12-09)

# Mã StockCode không phải sản phẩm thực (phí vận chuyển, điều chỉnh kế toán, hàng test...)
NON_PRODUCT_CODES = {
    "POST", "M", "C2", "D", "ADJUST", "ADJUST2", "BANK CHARGES",
    "PADS", "DOT", "CRUK", "TEST001", "TEST002",
}


def load_raw(use_cache: bool = True) -> pd.DataFrame:
    """Đọc 2 sheet của online_retail_II.xlsx và gộp lại (không lọc gì)."""
    if use_cache and RAW_CACHE.exists():
        return pd.read_pickle(RAW_CACHE)
    sheets = ["Year 2009-2010", "Year 2010-2011"]
    df = pd.concat(
        [
            pd.read_excel(
                RAW_XLSX, sheet_name=s,
                dtype={"Customer ID": str, "Invoice": str, "StockCode": str},
            )
            for s in sheets
        ],
        ignore_index=True,
    )
    df.to_pickle(RAW_CACHE)
    return df


def clean_transactions(df_raw: pd.DataFrame):
    """Làm sạch dữ liệu thô.

    Trả về (purchases, cancelled, report):
      purchases : giao dịch mua hợp lệ (không hủy, có Customer ID, Quantity>0, Price>0,
                  là sản phẩm thực, không trùng lặp hoàn toàn)
      cancelled : dòng hóa đơn hủy (Invoice bắt đầu bằng "C") của khách có ID, là sản phẩm thực
      report    : DataFrame thống kê số dòng loại ở từng bước
    """
    steps = [("1. Dữ liệu gốc", len(df_raw))]

    df = df_raw.dropna(subset=["Customer ID"]).copy()
    steps.append(("2. Loại dòng thiếu Customer ID", len(df)))

    df["Customer ID"] = df["Customer ID"].astype(float).astype(int)
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df = df.drop_duplicates()
    steps.append(("3. Loại dòng trùng lặp hoàn toàn", len(df)))

    is_cancel = df["Invoice"].str.upper().str.startswith("C")
    cancelled = df[is_cancel]
    purchases = df[~is_cancel]
    steps.append(("4. Tách hóa đơn hủy (giữ riêng)", len(purchases)))

    purchases = purchases[(purchases["Quantity"] > 0) & (purchases["Price"] > 0)]
    steps.append(("5. Loại Quantity ≤ 0 hoặc Price ≤ 0", len(purchases)))

    purchases = purchases[~purchases["StockCode"].str.upper().isin(NON_PRODUCT_CODES)]
    steps.append(("6. Loại dòng không phải sản phẩm", len(purchases)))

    cancelled = cancelled[~cancelled["StockCode"].str.upper().isin(NON_PRODUCT_CODES)]

    # 7. Ghép cặp dòng mua với dòng hủy khớp hoàn toàn (cùng Customer ID, StockCode, Quantity).
    #    Không xóa ngay: chỉ ghi ngày hủy vào cột CancelledAt. Việc loại dòng mua đó được
    #    thực hiện theo từng ngày chốt trong build_snapshot, để không dùng thông tin tương lai.
    cancel_dates = _find_matched_cancellations(purchases, cancelled)
    purchases = purchases.copy()
    purchases["CancelledAt"] = pd.to_datetime(purchases.index.map(cancel_dates))
    steps.append(("7. Đánh dấu dòng mua bị hủy toàn bộ (loại theo ngày chốt)", len(purchases)))

    report = pd.DataFrame(steps, columns=["Bước", "Số dòng còn lại"])
    report["Số dòng bị loại / tách"] = (-report["Số dòng còn lại"].diff()).fillna(0).astype(int)
    return (
        purchases.reset_index(drop=True),
        cancelled.reset_index(drop=True),
        report,
    )


def _find_matched_cancellations(purchases: pd.DataFrame, cancelled: pd.DataFrame) -> dict:
    """Ghép mỗi dòng hủy với dòng mua gần nhất trước nó (khớp Customer ID, StockCode, Quantity).

    Trả về {index dòng mua: ngày hủy}. Mỗi dòng mua chỉ được ghép với tối đa một dòng hủy.
    """
    p = purchases.reset_index(names="_orig_idx").sort_values("InvoiceDate")
    c = cancelled.copy()
    c["AbsQuantity"] = -c["Quantity"]

    grouped_p = p.groupby(["Customer ID", "StockCode", "Quantity"])
    grouped_c = c.groupby(["Customer ID", "StockCode", "AbsQuantity"])
    common_keys = set(grouped_p.groups.keys()).intersection(set(grouped_c.groups.keys()))

    matched_p = {}
    for key in common_keys:
        p_indices = grouped_p.groups[key]
        c_indices = grouped_c.groups[key]
        sub_p = p.loc[p_indices, ["_orig_idx", "InvoiceDate"]]
        sub_c = c.loc[c_indices, ["InvoiceDate"]].sort_values("InvoiceDate")
        for c_date in sub_c["InvoiceDate"]:
            cands = sub_p[(sub_p["InvoiceDate"] <= c_date) & (~sub_p["_orig_idx"].isin(matched_p))]
            if not cands.empty:
                matched_p[cands.iloc[-1]["_orig_idx"]] = c_date
    return matched_p



def build_snapshot(purchases: pd.DataFrame, cancelled: pd.DataFrame,
                   snapshot: pd.Timestamp = SNAPSHOT_DATE,
                   window_days: int = CHURN_WINDOW_DAYS):
    """Tách dữ liệu quanh một ngày chốt và gán nhãn churn.

    Quy ước:
      - Quá khứ  : InvoiceDate <  snapshot  (dùng để tính đặc trưng)
      - Tương lai: snapshot <= InvoiceDate < snapshot + window_days (chỉ dùng để gán nhãn)
      - Khách hàng được gán nhãn: có >= 1 giao dịch mua hợp lệ trước ngày chốt
      - churn = 1 nếu KHÔNG có giao dịch mua nào trong cửa sổ tương lai
    Trả về (labels, trans_before, cancelled_before).
    """
    snapshot = pd.Timestamp(snapshot)
    window_end = snapshot + pd.Timedelta(days=window_days)
    if purchases["InvoiceDate"].max() < window_end - pd.Timedelta(days=1):
        raise ValueError("Dữ liệu không đủ phủ cửa sổ quan sát sau ngày chốt.")

    # Dòng mua đã bị hủy toàn bộ: loại khỏi quá khứ nếu bị hủy TRƯỚC ngày chốt (biết được tại thời
    # điểm chốt); loại khỏi cửa sổ tương lai nếu bị hủy trước khi cửa sổ kết thúc.
    ca = purchases["CancelledAt"] if "CancelledAt" in purchases else pd.Series(pd.NaT, index=purchases.index)
    before = purchases[(purchases["InvoiceDate"] < snapshot) & ~(ca < snapshot)].drop(columns="CancelledAt", errors="ignore")
    future = purchases[(purchases["InvoiceDate"] >= snapshot) & (purchases["InvoiceDate"] < window_end)
                       & ~(ca < window_end)]
    cancelled_before = cancelled[cancelled["InvoiceDate"] < snapshot]

    customers = pd.Series(sorted(before["Customer ID"].unique()), name="CustomerID")
    active_future = set(future["Customer ID"].unique())
    labels = pd.DataFrame({"CustomerID": customers})
    labels["snapshot_date"] = snapshot.strftime("%Y-%m-%d")
    labels["churn"] = (~labels["CustomerID"].isin(active_future)).astype(int)

    # Kiểm tra chống rò rỉ dữ liệu
    assert before["InvoiceDate"].max() < snapshot
    assert cancelled_before["InvoiceDate"].max() < snapshot
    assert labels["CustomerID"].is_unique
    return labels, before.reset_index(drop=True), cancelled_before.reset_index(drop=True)
