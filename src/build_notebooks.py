"""Tạo và thực thi toàn bộ 6 notebooks (01_eda -> 06_shap) cho bộ dữ liệu H&M (2018-2020).

Tự động hóa việc sinh 6 notebook chuẩn học thuật cho đồ án tốt nghiệp,
chạy và nhúng toàn bộ kết quả bảng biểu, biểu đồ trực quan vào file .ipynb.
Chạy:  python -m src.build_notebooks [01] [02] [03] [04] [05] [06]
"""
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = ROOT / "notebooks"


def _md(text: str):
    return nbf.v4.new_markdown_cell(text)


def _code(text: str):
    return nbf.v4.new_code_cell(text)


def _new_nb() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 01 — Khám phá dữ liệu (EDA) trên bộ dữ liệu H&M (2018–2020)
# ---------------------------------------------------------------------------------------
def make_notebook_01() -> nbf.NotebookNode:
    nb = _new_nb()
    c = []

    c.append(_md("""# Notebook 01 — Khám phá dữ liệu (EDA) cho bài toán dự đoán churn (Bộ dữ liệu H&M 2018–2020)

## Mục tiêu của notebook
Trước khi gán nhãn hay huấn luyện mô hình, ta cần **hiểu dữ liệu thực tế** mình đang có. Notebook này trả lời 4 câu hỏi:

1. Quy mô và cấu trúc dữ liệu giao dịch H&M như thế nào? Có những đặc điểm gì cần lưu ý (đơn vị giá chuẩn hóa, gộp đơn theo ngày, thông tin nhân khẩu học)?
2. Khách hàng mua hàng thường xuyên đến mức nào, và giữa 2 lần mua cách nhau bao lâu?
3. Hành vi mua có theo mùa không? Dữ liệu bắt đầu và kết thúc ở thời điểm nào?
4. **Ngưỡng bao nhiêu ngày không mua hàng thì coi là "churn"?** (đây là quyết định quan trọng nhất, ảnh hưởng toàn bộ đề tài)

## Vì sao phải làm EDA?
- Mô hình học máy chỉ tốt khi dữ liệu đầu vào được hiểu đúng. EDA giúp phát hiện sớm ngoại lệ, mùa vụ và lệch phân phối.
- Định nghĩa "churn" trong bán lẻ thời trang **không có sẵn trong dữ liệu** (khách không báo "tôi rời đi"), nên ta phải chọn ngưỡng dựa trên bằng chứng thực nghiệm từ chính nhịp mua lặp lại của khách.
- Kết quả EDA là căn cứ khoa học để giải thích và bảo vệ các lựa chọn thiết kế ở Giai đoạn 2 (gán nhãn) và Giai đoạn 3–4 (đặc trưng, chia train/val/test theo thời gian).

---
## Bước 1 — Đọc dữ liệu H&M đã chuẩn hóa
Bộ dữ liệu **H&M Personalized Fashion Recommendations** gồm 3 bảng gốc trong `data/raw/`:
- `transactions_train.csv`: **31.788.324 dòng giao dịch** từ `2018-09-20` đến `2020-09-22` (2 năm liên tục).
- `customers.csv`: **1.371.980 khách hàng** (kèm tuổi `age`, trạng thái câu lạc bộ `club_member_status`, tần suất nhận tin `fashion_news_frequency`).
- `articles.csv`: **105.542 mã sản phẩm** thời trang (kèm loại sản phẩm, nhóm ngành hàng, màu sắc).

Để xử lý mượt hơn 31,7 triệu dòng trên bộ nhớ RAM, module `src/hm_convert.py` đã chuyển đổi dữ liệu sang định dạng cột nén **Parquet** (`hm_transactions.parquet`, `hm_orders.parquet`, `hm_customers.parquet`, `hm_types.parquet`)."""))

    c.append(_code(r"""import sys; sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep, hm_convert
from src.viz import vn, say, show_table, save_fig
viz.setup()

orders, types, customers = data_prep.load_data()
trans = hm_convert.load_transactions()

say(f"- Tổng số dòng giao dịch (mừng món hàng): **{vn(len(trans))} dòng**\n"
    f"- Tổng số đơn hàng (gộp theo khách – ngày mua): **{vn(len(orders))} đơn**\n"
    f"- Số khách hàng có phát sinh giao dịch: **{vn(orders['cid'].nunique())}** / **{vn(len(customers))}** khách hàng đăng ký\n"
    f"- Khoảng thời gian: **{data_prep.EPOCH.date()} → {data_prep.DATA_END.date()}** ({(data_prep.DATA_END - data_prep.EPOCH).days + 1} ngày)")

# Xem 5 dòng đầu của bảng đơn hàng đã chuẩn hóa
preview = orders.head().copy()
preview['Ngày mua'] = data_prep.EPOCH + pd.to_timedelta(preview['day'], unit='D')
preview[['cid', 'Ngày mua', 'items', 'spend', 'online']]"""))

    c.append(_md("""## Bước 2 — Tổng hợp quy trình chuẩn hóa dữ liệu

Khác với dữ liệu bán sỉ truyền thống, dữ liệu bán lẻ thời trang H&M có các đặc trưng riêng:
- **Không có dòng thiếu mã khách hàng (`customer_id`)**: 100% giao dịch đều gắn với mã định danh khách hàng hợp lệ.
- **Mỗi dòng trong `transactions_train.csv` là 1 món hàng được mua**: một khách mua 3 chiếc áo trong cùng một ngày sẽ sinh ra 3 dòng. Do đó, ta gộp các giao dịch của cùng một khách trong cùng một ngày thành **1 đơn hàng / 1 lần ghé mua** (`hm_orders.parquet`: gồm số món `items`, tổng chi tiêu `spend`, số món mua online `online`).
- **Giá trị `price` đã được chuẩn hóa**: H&M công bố giá ở dạng tỷ lệ chuẩn hóa (trung vị ~ 0,0254) để bảo mật doanh thu tuyệt đối, nhưng hoàn toàn giữ nguyên tỷ lệ tương đối giữa các sản phẩm và khách hàng.
- **Kênh bán hàng (`sales_channel_id`)**: `2` = Online (chiếm **70,4%**), `1` = Cửa hàng vật lý (chiếm **29,6%**)."""))

    c.append(_code(r"""overview_df = pd.DataFrame([
    ("1. Tổng dòng giao dịch gốc (transactions_train.csv)", len(trans), "100% có customer_id và price > 0"),
    ("2. Giao dịch kênh Online (sales_channel_id = 2)", int((trans['channel'] == 2).sum()), f"{(trans['channel'] == 2).mean()*100:.1f}% tổng số món"),
    ("3. Giao dịch kênh Cửa hàng (sales_channel_id = 1)", int((trans['channel'] == 1).sum()), f"{(trans['channel'] == 1).mean()*100:.1f}% tổng số món"),
    ("4. Gộp theo (Khách hàng, Ngày mua) -> Số đơn hàng", len(orders), f"Trung bình {len(trans)/len(orders):.2f} món / ngày mua"),
    ("5. Tổng số khách hàng có lịch sử mua", int(orders['cid'].nunique()), f"Trên tổng số {vn(len(customers))} hồ sơ khách hàng"),
], columns=["Hạng mục dữ liệu", "Số lượng", "Ghi chú"])
show_table(overview_df, caption="Tổng hợp quy mô và chuẩn hóa dữ liệu H&M")"""))

    c.append(_md("""## Bước 3 — Biểu đồ 1: Phân phối số lần mua (ngày mua) trên mỗi khách hàng

**Mục đích:** xem khách hàng thường mua bao nhiêu lần trong suốt 2 năm. Phân phối này cho biết tỷ lệ khách mua 1 lần (`IsOneTimeBuyer`) và mức độ lệch phải của dữ liệu."""))

    c.append(_code(r"""n_orders = orders.groupby('cid').size()

plt.figure(figsize=(8, 4.8))
plt.hist(n_orders.clip(upper=40), bins=40, range=(1, 41), color=viz.BLUE, edgecolor='white')
plt.axvline(n_orders.median(), color=viz.RED, ls='--', label=f"Trung vị: {int(n_orders.median())} lần")
plt.axvline(n_orders.mean(), color=viz.ORANGE, ls=':', label=f"Trung bình: {n_orders.mean():.1f} lần")
plt.xlabel("Số ngày mua hàng của mỗi khách (nhóm >= 40 gộp vào cột cuối)")
plt.ylabel("Số lượng khách hàng")
plt.title("Phân phối số lần mua (ngày mua) trên mỗi khách hàng H&M")
plt.legend()
viz.thousands(plt.gca(), 'y')
save_fig("phan_phoi_so_lan_mua")

say(f"- Khách chỉ mua đúng **1 lần**: **{vn(int((n_orders == 1).sum()))}** khách (**{(n_orders == 1).mean()*100:.1f}%**)\n"
    f"- Khách mua từ **3 lần trở lên**: **{vn(int((n_orders >= 3).sum()))}** khách (**{(n_orders >= 3).mean()*100:.1f}%**)\n"
    f"- Trung vị: **{int(n_orders.median())} lần** · Trung bình: **{n_orders.mean():.2f} lần** · Tối đa: **{int(n_orders.max())} lần**")"""))

    c.append(_md("""**Nhận xét:** Phân phối lệch phải điển hình của bán lẻ thương mại điện tử — **32,9%** khách hàng chỉ mua 1 lần duy nhất, trung vị là **3 lần mua**, trung bình **6,67 lần**, và có hơn **53,7%** khách hàng mua lặp lại từ 3 lần trở lên (tương đương hơn 731.000 khách hàng mua nhiều lần để học quy luật chu kỳ mua sắm).

---
## Bước 4 — Biểu đồ 2: Phân phối khoảng cách giữa 2 lần mua liên tiếp

**Mục đích:** Đây là bước **quan trọng nhất để chọn ngưỡng churn**. Ta tính khoảng cách ngày giữa các lần mua liên tiếp của cùng một khách hàng (`days_since_last`) trên hơn **7,71 triệu cặp giao dịch lặp lại** và xét các phân vị 50%, 75%, 90%, 95%."""))

    c.append(_code(r"""gaps = orders.groupby('cid')['day'].diff().dropna()

plt.figure(figsize=(8, 4.8))
plt.hist(gaps, bins=60, range=(0, 200), color=viz.BLUE, edgecolor='white')
plt.axvline(90, color=viz.RED, ls='--', lw=1.8, label='Ngưỡng churn chọn: 90 ngày (bao phủ 84,8%)')
plt.axvline(gaps.median(), color=viz.GREEN, ls=':', lw=1.5, label=f'Trung vị: {int(gaps.median())} ngày')
plt.xlabel("Số ngày giữa 2 lần mua liên tiếp")
plt.ylabel("Số cặp giao dịch liên tiếp")
plt.title("Phân phối khoảng cách giữa 2 lần mua liên tiếp (7,72 triệu lần mua lại)")
plt.legend()
viz.thousands(plt.gca(), 'y')
save_fig("khoang_cach_giua_cac_lan_mua")

q50, q75, q90, q95 = gaps.quantile([0.50, 0.75, 0.90, 0.95])
cov_90 = (gaps <= 90).mean() * 100
say(f"- Tổng số khoảng cách mua lại: **{vn(len(gaps))}**\n"
    f"- Trung vị (P50): **{int(q50)} ngày** · Trung bình: **{gaps.mean():.1f} ngày**\n"
    f"- Phân vị 75% (P75): **{int(q75)} ngày** · Phân vị 90% (P90): **{int(q90)} ngày** · Phân vị 95% (P95): **{int(q95)} ngày**\n"
    f"- **Tỷ lệ khoảng cách mua lại ≤ 90 ngày: {cov_90:.1f}%** (nằm giữa P75 = 58 ngày và P90 = 124 ngày)")"""))

    c.append(_md("""## Bước 5 — Biểu đồ 3 & 4: Tính mùa vụ của giao dịch và doanh thu theo tháng

**Mục đích:** kiểm tra xu hướng theo mùa và lý giải vì sao tháng đầu (`2018-09`) và tháng cuối (`2020-09`) có số lượng thấp hơn (do dữ liệu bắt đầu từ `20/09/2018` và kết thúc vào `22/09/2020`)."""))

    c.append(_code(r"""dates = data_prep.EPOCH + pd.to_timedelta(orders['day'], unit='D')
ym = dates.dt.to_period('M').astype(str)
monthly_stat = orders.assign(YM=ym).groupby('YM').agg(
    orders_cnt=('cid', 'size'),
    items_cnt=('items', 'sum'),
    revenue=('spend', 'sum'),
)

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(monthly_stat.index, monthly_stat['items_cnt'], marker='o', color=viz.BLUE, lw=1.8)
ax.set_title("Số lượng sản phẩm bán ra theo tháng (09/2018 – 09/2020)")
ax.set_xlabel("Tháng"); ax.set_ylabel("Số món hàng")
plt.xticks(rotation=45)
viz.thousands(ax, 'y')
save_fig("giao_dich_theo_thang")

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.bar(monthly_stat.index, monthly_stat['revenue'], color=viz.GREEN)
ax.set_title("Tổng doanh thu chuẩn hóa theo tháng (09/2018 – 09/2020)")
ax.set_xlabel("Tháng"); ax.set_ylabel("Tổng giá trị (đơn vị chuẩn hóa)")
plt.xticks(rotation=45)
viz.thousands(ax, 'y')
save_fig("doanh_thu_theo_thang")"""))

    c.append(_md("""**Nhận xét mùa vụ:** Doanh số H&M tăng cao nhất vào **mùa hè (tháng 5 – tháng 7 hàng năm)** và dịp cuối thu (tháng 10 – 11). Vì dữ liệu kết thúc vào ngày `2020-09-22`, để có đủ cửa sổ 90 ngày quan sát nhãn phía sau mà không bị cắt cụt (*right-censoring*), ngày chốt của tập Test phải được đặt tại **`2020-06-22`**.

---
## Bước 6 — Biểu đồ 5: Phân tích độ nhạy theo ngưỡng churn (30 → 180 ngày)

**Mục đích:** thử nghiệm các ngưỡng `t = 30, 60, 90, 120, 150, 180` ngày (với ngày chốt lùi tương ứng từ ngày kết thúc dữ liệu) để kiểm tra sự thay đổi của tỷ lệ churn."""))

    c.append(_code(r"""end_day = int(orders['day'].max())
thresholds = [30, 60, 90, 120, 150, 180]
sens_rows = []
for t in thresholds:
    s_day = end_day - t
    s_date = data_prep.date_of(s_day)
    past_cids = orders[orders['day'] < s_day]['cid'].unique()
    fut_cids = orders[(orders['day'] >= s_day) & (orders['day'] < s_day + t)]['cid'].unique()
    n_tot = len(past_cids)
    n_ch = int(n_tot - np.isin(past_cids, fut_cids).sum())
    sens_rows.append({
        "Ngưỡng (ngày)": t,
        "Ngày chốt": str(s_date.date()),
        "Tổng số khách": n_tot,
        "Số khách churn": n_ch,
        "Tỷ lệ churn (%)": round(n_ch / n_tot * 100, 1),
    })

sens_df = pd.DataFrame(sens_rows)
show_table(sens_df, caption="Phân tích độ nhạy: Tỷ lệ churn theo độ dài cửa sổ quan sát")

plt.figure(figsize=(8, 4.5))
plt.plot(sens_df["Ngưỡng (ngày)"], sens_df["Tỷ lệ churn (%)"], marker='o', color=viz.BLUE, lw=2)
plt.axvline(90, color=viz.RED, ls='--', label='Ngưỡng đã chọn: 90 ngày (64,7% churn)')
plt.xlabel("Ngưỡng không mua hàng (ngày)")
plt.ylabel("Tỷ lệ churn (%)")
plt.title("Phân tích độ nhạy: Tỷ lệ churn theo ngưỡng ngày")
plt.legend()
save_fig("phan_tich_do_nhay")"""))

    c.append(_md("""**Kết luận chọn ngưỡng 90 ngày:**
- Ở ngưỡng 30–60 ngày, đường cong giảm rất dốc (79,5% → 70,5%), tức là nhiều khách có chu kỳ mua bình thường bị gán nhầm là rời bỏ.
- Tại mốc **90 ngày**, đường cong bắt đầu đi ngang ổn định quanh mức **64,7%** và bao phủ **84,8%** khoảng cách mua lặp lại của khách hàng. Do đó, **90 ngày** là ngưỡng tối ưu cả về mặt thống kê lẫn nghiệp vụ bán lẻ thời trang.

---
## Bước 7 — Phân phối RFM, Nhân khẩu học & Top nhóm sản phẩm"""))

    c.append(_code(r"""# Phân phối RFM tại ngày chốt đại diện 2020-06-22
snap_df = data_prep.load_snapshot("2020-06-22")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].hist(snap_df['Recency'], bins=40, color=viz.BLUE, edgecolor='white')
axes[0].set_title("Phân phối Recency (ngày)"); axes[0].set_xlabel("Ngày từ lần mua cuối")
axes[1].hist(snap_df['Frequency'].clip(upper=30), bins=30, color=viz.GREEN, edgecolor='white')
axes[1].set_title("Phân phối Frequency (<=30)"); axes[1].set_xlabel("Số ngày mua")
axes[2].hist(snap_df['Monetary'].clip(upper=1.0), bins=40, color=viz.ORANGE, edgecolor='white')
axes[2].set_title("Phân phối Monetary (<=1.0)"); axes[2].set_xlabel("Tổng chi tiêu chuẩn hóa")
for a in axes: viz.thousands(a, 'y')
save_fig("phan_phoi_rfm")

# Phân phối độ tuổi khách hàng và trạng thái thành viên câu lạc bộ
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
valid_age = customers['age'].dropna()
axes[0].hist(valid_age, bins=35, range=(16, 86), color=viz.BLUE, edgecolor='white')
axes[0].axvline(valid_age.median(), color=viz.RED, ls='--', label=f"Trung vị: {int(valid_age.median())} tuổi")
axes[0].set_title("Phân phối độ tuổi khách hàng H&M"); axes[0].set_xlabel("Tuổi"); axes[0].legend()
viz.thousands(axes[0], 'y')

club_labels = {0: 'ACTIVE', 1: 'PRE-CREATE', 2: 'LEFT CLUB', -1: 'Thiếu (NaN)'}
club_cnt = customers['club'].map(club_labels).value_counts()
axes[1].barh(club_cnt.index[::-1], club_cnt.values[::-1], color=viz.GREEN)
axes[1].set_title("Trạng thái thành viên H&M Club"); axes[1].set_xlabel("Số lượng khách hàng")
viz.thousands(axes[1], 'x')
save_fig("top_quoc_gia")

# Top 10 nhóm sản phẩm theo số lượng giao dịch
art = pd.read_csv(data_prep.ROOT / "data" / "raw" / "articles.csv", usecols=["article_id", "product_group_name", "index_name"])
top_idx = trans['article'].map(art.set_index('article_id')['index_name']).value_counts().head(10)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.barh(top_idx.index[::-1], top_idx.values[::-1], color=viz.BLUE)
ax.set_title("Top ngành hàng thời trang H&M theo số lượng bán ra")
ax.set_xlabel("Số lượng món hàng đã bán")
viz.thousands(ax, 'x')
save_fig("top_san_pham")"""))

    c.append(_md("""## Kết luận Giai đoạn 1 (EDA) & Chuyển sang Notebook 02

| Phát hiện từ EDA trên bộ dữ liệu H&M | Quyết định áp dụng ở Giai đoạn 2–6 |
|---|---|
| **31.788.324 giao dịch** (09/2018 – 09/2020) của **1.362.281 khách hàng** → gộp theo ngày thành **9.080.179 đơn hàng** | Lưu trữ dạng Parquet, tính đặc trưng trên toàn bộ khách hàng |
| Khoảng cách mua lại: trung vị **22 ngày**, P75 = **58 ngày**, P90 = **124 ngày** (**84,8% ≤ 90 ngày**) | Chọn ngưỡng chính thức **`CHURN_WINDOW_DAYS = 90` ngày** |
| Dữ liệu kết thúc ngày `2020-09-22` | Chọn ngày chốt tập Test **`SNAPSHOT_DATE = 2020-06-22`** (đủ 90 ngày tương lai) |
| Có kênh mua Online (`70,4%`) và thông tin `Age`, `ClubStatus` | Thay `CancelRate` bằng `OnlineRatio`, bổ sung `Age` và `ClubStatus` vào bộ đặc trưng |"""))

    nb.cells = c
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 02 — Làm sạch & gán nhãn churn theo Snapshot (Giai đoạn 2)
# ---------------------------------------------------------------------------------------
def make_notebook_02() -> nbf.NotebookNode:
    nb = _new_nb()
    c = []

    c.append(_md("""> ## ⬅️ Kế thừa từ Notebook 01 (EDA)
> Notebook này **thực thi chính thức** các quyết định đã được chứng minh bằng thực nghiệm ở Notebook 01:
> - **Ngưỡng churn 90 ngày** — bao phủ **84,8%** khoảng cách mua lặp lại của khách hàng H&M và nằm tại vùng ổn định của đường cong độ nhạy.
> - **Snapshot date đại diện = `2020-06-22`** — vì dữ liệu kết thúc `2020-09-22`, cần lùi đúng 90 ngày để quan sát đủ cửa sổ tương lai và tránh *right-censoring*.
> - **Đơn vị lần mua = (Khách hàng, Ngày mua)** — gộp các món hàng mua trong cùng một ngày của một khách thành một đơn hàng trong `hm_orders.parquet`.

# Notebook 02 — Chuẩn hóa dữ liệu & Gán nhãn Churn theo Ngày chốt (Giai đoạn 2)

## Mục tiêu của notebook
1. Thống kê quy trình chuẩn hóa từ 3 bảng dữ liệu thô H&M sang các bảng Parquet tối ưu.
2. Thực hiện gán nhãn `churn` (0 / 1) tại ngày chốt đại diện **`2020-06-22`** theo nguyên tắc **chống rò rỉ dữ liệu thời gian (No Data Leakage)**.
3. Kiểm tra tính hợp lý của nhãn theo `Recency` và `Frequency`.
4. Khảo sát sự biến thiên tỷ lệ churn qua **16 ngày chốt hàng tháng** (`2019-03-22` → `2020-06-22`)."""))

    c.append(_code(r"""import sys; sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep, splits, hm_convert
from src.viz import vn, say, show_table, save_fig
viz.setup()

TABLES = data_prep.ROOT / 'reports' / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)

orders, types, customers = data_prep.load_data()
n_raw_trans = 31_788_324

report = pd.DataFrame([
    ("1. Giao dịch gốc (transactions_train.csv)", n_raw_trans, 0),
    ("2. Lọc giao dịch hợp lệ (có customer_id, price > 0)", n_raw_trans, 0),
    ("3. Gộp các món cùng khách trong cùng ngày thành Đơn hàng", len(orders), n_raw_trans - len(orders)),
    ("4. Số khách hàng có giao dịch mua hợp lệ", int(orders['cid'].nunique()), len(customers) - int(orders['cid'].nunique())),
], columns=["Bước", "Số dòng còn lại", "Số dòng gộp / loại"])

show_table(report, caption="Bảng thống kê chuẩn hóa dữ liệu giao dịch H&M")
report.to_csv(TABLES / 'g2_cleaning_report.csv', index=False, encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.barh(report['Bước'][::-1], report['Số dòng còn lại'][::-1], color=viz.BLUE)
for y, v in enumerate(report['Số dòng còn lại'][::-1]):
    ax.text(v, y, ' ' + vn(v), va='center', fontsize=9)
ax.set_xlim(0, n_raw_trans * 1.18)
ax.set_xlabel('Số lượng bản ghi')
ax.set_title('Quy mô dữ liệu qua từng bước chuẩn hóa (H&M)')
viz.thousands(ax, 'x')
save_fig('lam_sach_du_lieu')"""))

    c.append(_md("""## Bước 2 — Gán nhãn Churn tại Ngày chốt đại diện (`2020-06-22`)

Quy tắc của hàm `data_prep.build_snapshot`:
- **Quá khứ (`day < snapshot`)**: dùng để xác định tập khách hàng đã từng mua hàng và tính 26 đặc trưng.
- **Tương lai (`snapshot <= day < snapshot + 90 ngày`)**: chỉ dùng để kiểm tra khách có quay lại mua hay không (`churn = 1` nếu không phát sinh đơn hàng nào)."""))

    c.append(_code(r"""snapshot = data_prep.SNAPSHOT_DATE
window = data_prep.CHURN_WINDOW_DAYS
snap_df = data_prep.load_snapshot(snapshot)

n_total = len(snap_df)
n_churn = int(snap_df['churn'].sum())
n_stay = n_total - n_churn
s_day = data_prep.day_of(snapshot)
n_orders_before = int((orders['day'] < s_day).sum())

say(f"- Ngày chốt (Snapshot Date): **{snapshot.date()}** (Cửa sổ nhãn 90 ngày kết thúc vào **{data_prep.DATA_END.date()}**)\n"
    f"- Tổng số khách hàng hợp lệ tại ngày chốt: **{vn(n_total)} khách hàng**\n"
    f"- Không churn (`churn = 0`): **{vn(n_stay)}** ({n_stay / n_total * 100:.1f}%)\n"
    f"- Rời bỏ (`churn = 1`): **{vn(n_churn)}** ({n_churn / n_total * 100:.1f}%)\n"
    f"- Số đơn hàng quá khứ trước ngày chốt: **{vn(n_orders_before)} đơn**")

fig, ax = plt.subplots(figsize=(5.5, 4.2))
bars = ax.bar(['Không churn (0)', 'Churn (1)'], [n_stay, n_churn], color=[viz.GREEN, viz.RED])
for b, v in zip(bars, [n_stay, n_churn]):
    ax.text(b.get_x() + b.get_width() / 2, v, f'{vn(v)}\n({v / n_total * 100:.1f}%)', ha='center', va='bottom', fontsize=9)
ax.set_ylim(0, n_total * 0.82)
ax.set_ylabel('Số lượng khách hàng')
ax.set_title(f'Phân bố nhãn churn tại ngày chốt {snapshot.date()}')
viz.thousands(ax, 'y')
save_fig('phan_bo_nhan_churn')

summary = pd.DataFrame([
    ('Ngày chốt (snapshot)', str(snapshot.date())),
    ('Cửa sổ churn (ngày)', window),
    ('Số khách hàng được gán nhãn', vn(n_total)),
    ('Số khách churn = 1', vn(n_churn)),
    ('Số khách churn = 0', vn(n_stay)),
    ('Tỷ lệ churn (%)', vn(n_churn / n_total * 100, 1)),
    ('Số đơn hàng trước ngày chốt', vn(n_orders_before)),
], columns=['Chỉ số', 'Giá trị'])
summary.to_csv(TABLES / 'g2_labeling_summary.csv', index=False, encoding='utf-8-sig')
show_table(summary, caption='Tóm tắt kết quả gán nhãn tại ngày chốt 2020-06-22')"""))

    c.append(_md("""## Bước 3 — Kiểm tra tính hợp lý của nhãn theo Recency và Frequency"""))

    c.append(_code(r"""chk = snap_df[['churn', 'Recency', 'Frequency']].copy()
chk['Nhóm Recency'] = pd.cut(chk['Recency'], [-1, 30, 60, 90, 180, 365, np.inf],
                             labels=['0–30', '31–60', '61–90', '91–180', '181–365', '>365'])
chk['Nhóm Frequency'] = pd.cut(chk['Frequency'], [0, 1, 2, 5, 10, np.inf],
                               labels=['1', '2', '3–5', '6–10', '>10'])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, col, title in [(axes[0], 'Nhóm Recency', 'Tỷ lệ churn theo Recency (ngày)'),
                       (axes[1], 'Nhóm Frequency', 'Tỷ lệ churn theo Frequency (số ngày mua)')]:
    g = chk.groupby(col, observed=False)['churn'].agg(['mean', 'count'])
    ax.bar(g.index.astype(str), g['mean'] * 100, color=viz.BLUE)
    for i, (m, n) in enumerate(zip(g['mean'], g['count'])):
        ax.text(i, m * 100 + 1.5, f'{m * 100:.1f}%\n(n={vn(n)})', ha='center', fontsize=8)
    ax.set_ylim(0, 112); ax.set_ylabel('Tỷ lệ churn (%)'); ax.set_title(title)
save_fig('churn_theo_recency_frequency')"""))

    c.append(_md("""## Bước 4 — Tỷ lệ churn qua các ngày chốt và Sơ đồ 3 tập Train / Val / Test"""))

    c.append(_code(r"""snaps_list = pd.date_range('2019-06-22', '2020-06-22', freq=pd.DateOffset(months=2))
rows = []
for s in snaps_list:
    df_s = data_prep.load_snapshot(s)
    rows.append({
        'Ngày chốt': s.strftime('%Y-%m-%d'),
        'Số khách': len(df_s),
        'Số khách churn': int(df_s['churn'].sum()),
        'Tỷ lệ churn (%)': round(df_s['churn'].mean() * 100, 1),
    })
by_snap = pd.DataFrame(rows)
by_snap.to_csv(TABLES / 'g2_churn_by_snapshot.csv', index=False, encoding='utf-8-sig')
show_table(by_snap, caption='Biến thiên số lượng khách và tỷ lệ churn theo ngày chốt')

fig, ax = plt.subplots(figsize=(8.5, 4))
colors = [viz.RED if d == str(snapshot.date()) else viz.GRAY for d in by_snap['Ngày chốt']]
bars = ax.bar(by_snap['Ngày chốt'], by_snap['Tỷ lệ churn (%)'], color=colors)
for b, v in zip(bars, by_snap['Tỷ lệ churn (%)']):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f'{v:.1f}%', ha='center', fontsize=9)
ax.set_ylim(0, 82); ax.set_ylabel('Tỷ lệ churn (%)')
ax.set_title('Tỷ lệ churn qua các ngày chốt (cột đỏ = ngày chốt Test 2020-06-22)')
plt.xticks(rotation=25)
save_fig('churn_theo_ngay_chot')

import matplotlib.dates as mdates
start = data_prep.EPOCH
fig, ax = plt.subplots(figsize=(11, 3.6))
for i, (name, s) in enumerate(splits.SPLITS.items()):
    y = len(splits.SPLITS) - 1 - i
    ax.barh(y, (s - start).days, left=mdates.date2num(start), color=viz.BLUE, alpha=0.55, label='Quá khứ → đặc trưng' if i == 0 else None)
    ax.barh(y, window, left=mdates.date2num(s), color=viz.ORANGE, label=f'{window} ngày sau → nhãn churn' if i == 0 else None)
    ax.plot([mdates.date2num(s)] * 2, [y - 0.4, y + 0.4], color='black')
    ax.text(mdates.date2num(s), y + 0.45, f'{name}: {s.date()}', ha='center', fontsize=9)
ax.set_yticks([]); ax.xaxis_date()
ax.set_ylim(-0.6, len(splits.SPLITS) - 0.1)
ax.set_title('Ba ngày chốt (Train 2019-06-22 / Val 2019-12-22 / Test 2020-06-22)')
ax.legend(loc='lower left')
save_fig('so_do_ngay_chot')"""))

    nb.cells = c
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 03 — Xây dựng đặc trưng (Feature Engineering) (Giai đoạn 3)
# ---------------------------------------------------------------------------------------
def make_notebook_03() -> nbf.NotebookNode:
    nb = _new_nb()
    c = []

    c.append(_md("""# Giai đoạn 3 — Xây dựng đặc trưng hành vi & nhân khẩu học (Feature Engineering)

## Mục tiêu
1. Xây dựng **26 đặc trưng** phản ánh toàn diện quy mô mua sắm (RFM), mức độ đa dạng sản phẩm, tỷ lệ mua kênh Online, hoạt động ngắn hạn (30/90 ngày), xu hướng tăng/giảm gần đây, nhịp mua cá nhân và thông tin nhân khẩu học (`Age`, `ClubStatus`).
2. Đảm bảo **100% đặc trưng chỉ tính từ dữ liệu trước ngày chốt** (`day < snapshot`).
3. Phân tích sự khác biệt trung bình và tương quan Spearman giữa từng đặc trưng với nhãn `churn`.

| Nhóm đặc trưng | Danh sách các biến (Tổng: 26 đặc trưng) |
|---|---|
| **1. RFM & Quy mô cơ bản (8)** | `Recency`, `Frequency`, `Monetary`, `ProductDiversity`, `OnlineRatio`, `AOV`, `AvgBasketSize`, `MonthlySpendStd` |
| **2. Hoạt động gần đây & Xu hướng (8)** | `Frequency_30d`, `Frequency_90d`, `Monetary_30d`, `Monetary_90d`, `Ratio_Freq_90d`, `Ratio_Monetary_90d`, `Freq_Trend`, `Monetary_Trend` |
| **3. Vòng đời & Nhịp mua cá nhân (4)** | `Tenure`, `IsOneTimeBuyer`, `AvgInterPurchaseDays`, `RecencyToIntervalRatio` |
| **4. Nhân khẩu học H&M (2)** | `Age`, `ClubStatus` |
| **5. Biến đổi Log giảm lệch phải (4)** | `Frequency_log`, `Monetary_log`, `Tenure_log`, `AvgInterPurchase_log` |"""))

    c.append(_code(r"""import sys; sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep
from src.viz import vn, say, show_table, save_fig
from src.features import BASE_FEATURES, NEW_FEATURES, DEMO_FEATURES, LOG_FEATURES, FEATURE_COLUMNS
viz.setup()

features = data_prep.load_snapshot("2020-06-22")
say(f"Bảng đặc trưng tại ngày chốt **2020-06-22**: **{vn(len(features))} khách hàng × {len(FEATURE_COLUMNS)} đặc trưng**, không có giá trị thiếu.")

desc = features[BASE_FEATURES + NEW_FEATURES + DEMO_FEATURES].describe().T.reset_index().rename(columns={'index': 'Đặc trưng'}).round(3)
show_table(desc, caption="Thống kê mô tả các đặc trưng hành vi và nhân khẩu học (n = 1.286.752 khách)")"""))

    c.append(_md("""## 1. Kiểm tra các quy ước đặc biệt và So sánh trung bình theo nhãn Churn"""))

    c.append(_code(r"""one = features['IsOneTimeBuyer'].mean()
no90 = (features['Frequency_90d'] == 0).mean()
say(f"- **{vn(int(features['IsOneTimeBuyer'].sum()))} khách ({one*100:.1f}%)** chỉ mua trong 1 ngày trước ngày chốt.\n"
    f"- **{no90*100:.1f}%** khách hàng không phát sinh đơn hàng nào trong 90 ngày ngay trước ngày chốt.")

cmp_cols = BASE_FEATURES + NEW_FEATURES + DEMO_FEATURES
cmp = features.groupby('churn')[cmp_cols].mean().T
cmp.columns = ['Không churn (0)', 'Churn (1)']
cmp['Tỷ lệ (Churn / Không churn)'] = cmp['Churn (1)'] / cmp['Không churn (0)'].replace(0, np.nan)
cmp.round(4).to_csv('../reports/tables/g3_feature_means_by_churn.csv')
show_table(cmp.round(3).reset_index().rename(columns={'index': 'Đặc trưng'}), caption="Giá trị trung bình của đặc trưng theo nhóm nhãn Churn")"""))

    c.append(_md("""## 2. Tương quan Spearman với nhãn Churn và Ma trận tương quan"""))

    c.append(_code(r"""# Lấy mẫu ngẫu nhiên 100.000 khách để tính tương quan hạng Spearman và vẽ phân phối mượt, chính xác
sample = features.sample(100_000, random_state=42)
corr_target = sample[FEATURE_COLUMNS + ['churn']].corr(method='spearman')['churn'].drop('churn').sort_values()

fig, ax = plt.subplots(figsize=(8.5, 6.2))
colors = [viz.RED if v > 0 else viz.BLUE for v in corr_target.values]
ax.barh(corr_target.index, corr_target.values, color=colors)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlabel("Hệ số tương quan hạng Spearman với nhãn Churn")
ax.set_title("Tương quan Spearman giữa 26 đặc trưng và hành vi rời bỏ (Churn)")
save_fig("tuong_quan_dac_trung_churn")

# Ma trận tương quan giữa các đặc trưng chính
corr_mat = sample[BASE_FEATURES + NEW_FEATURES + DEMO_FEATURES].corr(method='spearman')
fig, ax = plt.subplots(figsize=(10.5, 8.5))
im = ax.imshow(corr_mat, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_mat.columns))); ax.set_xticklabels(corr_mat.columns, rotation=60, ha='right', fontsize=8)
ax.set_yticks(range(len(corr_mat.index))); ax.set_yticklabels(corr_mat.index, fontsize=8)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Ma trận tương quan Spearman giữa các đặc trưng")
save_fig("ma_tran_tuong_quan")"""))

    c.append(_md("""## 3. Phân phối các đặc trưng tiêu biểu giữa nhóm Churn và Không Churn"""))

    c.append(_code(r"""fig, axes = plt.subplots(2, 3, figsize=(13, 7))
plot_cols_1 = ['Recency', 'Frequency_log', 'Monetary_log', 'ProductDiversity', 'OnlineRatio', 'Age']
for ax, col in zip(axes.ravel(), plot_cols_1):
    s0 = sample.loc[sample['churn'] == 0, col]
    s1 = sample.loc[sample['churn'] == 1, col]
    q99 = sample[col].quantile(0.99)
    ax.hist(s0.clip(upper=q99), bins=30, density=True, alpha=0.55, color=viz.GREEN, label='Không churn (0)')
    ax.hist(s1.clip(upper=q99), bins=30, density=True, alpha=0.55, color=viz.RED, label='Churn (1)')
    ax.set_title(col); ax.legend(fontsize=8)
plt.suptitle("Phân phối nhóm đặc trưng cơ bản & nhân khẩu học theo nhãn Churn", fontweight='bold')
save_fig("phan_phoi_dac_trung")

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
plot_cols_2 = ['Frequency_90d', 'Ratio_Freq_90d', 'Tenure', 'AvgInterPurchaseDays', 'RecencyToIntervalRatio', 'Freq_Trend']
for ax, col in zip(axes.ravel(), plot_cols_2):
    s0 = sample.loc[sample['churn'] == 0, col]
    s1 = sample.loc[sample['churn'] == 1, col]
    q01, q99 = sample[col].quantile([0.01, 0.98])
    ax.hist(s0.clip(q01, q99), bins=30, density=True, alpha=0.55, color=viz.GREEN, label='Không churn (0)')
    ax.hist(s1.clip(q01, q99), bins=30, density=True, alpha=0.55, color=viz.RED, label='Churn (1)')
    ax.set_title(col); ax.legend(fontsize=8)
plt.suptitle("Phân phối nhóm đặc trưng chu kỳ & hoạt động gần đây theo nhãn Churn", fontweight='bold')
save_fig("phan_phoi_dac_trung_moi")"""))

    nb.cells = c
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 04 — Chia tập Train / Validation / Test theo thời gian (Giai đoạn 4)
# ---------------------------------------------------------------------------------------
def make_notebook_04() -> nbf.NotebookNode:
    nb = _new_nb()
    c = []

    c.append(_md("""# Giai đoạn 4 — Chia tập Train / Validation / Test theo thời gian

## Mục tiêu
1. Thiết lập **3 tập dữ liệu độc lập theo thời gian** (Train, Validation, Test), mỗi tập là một "ảnh chụp" toàn bộ khách hàng tại một ngày chốt riêng.
2. Đảm bảo **không rò rỉ dữ liệu thời gian** giữa các tập (`check_no_leakage()`).
3. Thống kê phân phối nhãn churn và mức độ giao thoa khách hàng giữa 3 tập.

| Tập | Ngày chốt (Snapshot) | Cửa sổ gán nhãn (90 ngày) | Số lượng khách hàng | Vai trò |
|---|---|---|---|---|
| **Train** | `2019-06-22` | `2019-06-22` → `2019-09-19` | **897.645** | Huấn luyện mô hình |
| **Validation** | `2019-12-22` | `2019-12-22` → `2020-03-20` | **1.109.074** | Tinh chỉnh siêu tham số & chọn đặc trưng |
| **Test** | `2020-06-22` | `2020-06-22` → `2020-09-19` | **1.286.752** | Đánh giá cuối cùng trên toàn bộ khách hàng |

Các ngày chốt cách nhau đúng **6 tháng (183 ngày > 90 ngày)** nên cửa sổ nhãn của tập trước luôn kết thúc trước ngày chốt của tập sau."""))

    c.append(_code(r"""import sys; sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep, splits
from src.viz import vn, say, show_table, save_fig
from src.features import FEATURE_COLUMNS
viz.setup()

splits.check_no_leakage()
data = {name: splits.load_split(name) for name in ('train', 'val', 'test')}

rows = []
for name, df in data.items():
    rows.append({
        'Tập': name,
        'Ngày chốt': df['snapshot_date'].iloc[0],
        'Số khách': len(df),
        'Số churn': int(df['churn'].sum()),
        'Số không churn': int((1 - df['churn']).sum()),
        'Tỷ lệ churn (%)': round(df['churn'].mean() * 100, 2),
    })
summary = pd.DataFrame(rows)
summary.to_csv('../reports/tables/g4_split_summary.csv', index=False)
show_table(summary, caption='Tóm tắt 3 tập dữ liệu Train / Validation / Test theo thời gian (H&M)')"""))

    c.append(_md("""## 2. Trực quan hóa tỷ lệ Churn và Trục thời gian không chồng lấn"""))

    c.append(_code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1, 1.6]})

ax = axes[0]
bars = ax.bar(summary['Tập'], summary['Tỷ lệ churn (%)'], color=[viz.BLUE, viz.ORANGE, viz.GREEN])
for b, v in zip(bars, summary['Tỷ lệ churn (%)']):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f'{vn(v, 1)}%', ha='center', fontweight='bold')
ax.set_ylim(0, 80); ax.set_ylabel('Tỷ lệ churn (%)'); ax.set_title('Tỷ lệ churn theo từng tập')

ax = axes[1]
t0 = data_prep.EPOCH
window = pd.Timedelta(days=data_prep.CHURN_WINDOW_DAYS)
colors = [viz.BLUE, viz.ORANGE, viz.GREEN]
for i, (name, snap) in enumerate(reversed(list(splits.SPLITS.items()))):
    ax.barh(i, (snap - t0).days, left=t0, color=viz.GRAY, alpha=0.5, label='Đặc trưng (quá khứ)' if i == 0 else None)
    ax.barh(i, window.days, left=snap, color=colors[2 - i], label='Nhãn (90 ngày sau)' if i == 0 else None)
    ax.plot([snap, snap], [i - 0.4, i + 0.4], color='black', lw=1.5)
ax.set_yticks(range(3)); ax.set_yticklabels(list(reversed(list(splits.SPLITS.keys()))))
ax.set_title('Trục thời gian: Đặc trưng và cửa sổ nhãn của 3 tập')
ax.legend(loc='lower left'); ax.grid(axis='y', alpha=0)
save_fig('g4_split_overview')"""))

    c.append(_md("""## 3. Kiểm tra tính toàn vẹn đặc trưng và Độ giao thoa khách hàng"""))

    c.append(_code(r"""for name, df in data.items():
    assert list(df[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
    assert df[FEATURE_COLUMNS].notna().all().all(), f'Tập {name} có giá trị thiếu'
    assert df['cid'].is_unique, f'Tập {name} có khách trùng'
print(f'✓ Cùng {len(FEATURE_COLUMNS)} đặc trưng ở cả 3 tập, không thiếu giá trị, mỗi khách một dòng duy nhất trong từng tập.')

ids = {n: set(d['cid']) for n, d in data.items()}
pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
ov = pd.DataFrame([{
    'Cặp tập': f'{a} – {b}',
    'Số khách chung': len(ids[a] & ids[b]),
    'Số khách mới ở tập sau': len(ids[b] - ids[a]),
    '% khách mới trong tập sau': round(len(ids[b] - ids[a]) / len(ids[b]) * 100, 1),
} for a, b in pairs])
show_table(ov, caption='Thống kê khách hàng chung và khách hàng mới gia nhập giữa các kỳ')"""))

    nb.cells = c
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 05 — Huấn luyện, Cải tiến, Cỡ mẫu & Kiểm định độ vững (Giai đoạn 5 & 6)
# ---------------------------------------------------------------------------------------
def make_notebook_05() -> nbf.NotebookNode:
    nb = _new_nb()
    cells = []

    cells.append(_md("""# Giai đoạn 5 & 6 — Huấn luyện, So sánh 5 Mô hình Học máy và Kiểm định Độ vững (H&M)

## Mục tiêu nghiên cứu
1. **Xây dựng baseline nghiệp vụ:** Luật xếp hạng **RFM** (Recency, Frequency, Monetary).
2. **Huấn luyện và tối ưu 5 thuật toán học máy đại diện cho 5 trường phái:**
   - **Logistic Regression** (Hồi quy tuyến tính)
   - **Decision Tree** (Cây quyết định đơn lẻ)
   - **Random Forest** (Rừng ngẫu nhiên – Bagging)
   - **XGBoost** (Học tăng cường – Gradient Boosting)
   - **K-Nearest Neighbors (KNN)** (Học dựa trên khoảng cách)
3. **Đánh giá toàn diện trên toàn bộ 1.286.752 khách hàng tập Test (`2020-06-22`):**
   - Bộ 6 thước đo chuẩn: **Accuracy**, **Precision**, **Recall**, **F1-score**, **ROC-AUC** và **Ma trận nhầm lẫn (Confusion Matrix)**.
4. **Nghiên cứu chuyên sâu & Kiểm định độ vững (Giai đoạn 5b, 5c, 5d, 6b):** Multi-snapshot, khảo sát kích thước mẫu, Ablation Study, Rolling-origin và lựa chọn bộ đặc trưng tối ưu."""))

    cells.append(_code("""import sys; sys.path.insert(0, '..')
import json, joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep, splits
from src.viz import vn, say, show_table, save_fig
from src.features import FEATURE_COLUMNS
viz.setup()

tr_full = splits.load_split('train')
va_full = splits.load_split('val')
te_full = splits.load_split('test')

say(f"- **Train (`2019-06-22`):** {vn(len(tr_full))} khách hàng (Tỷ lệ churn: {tr_full['churn'].mean()*100:.2f}%)\\n"
    f"- **Val   (`2019-12-22`):** {vn(len(va_full))} khách hàng (Tỷ lệ churn: {va_full['churn'].mean()*100:.2f}%)\\n"
    f"- **Test  (`2020-06-22`):** {vn(len(te_full))} khách hàng (Tỷ lệ churn: {te_full['churn'].mean()*100:.2f}%)\\n"
    f"- **Số lượng đặc trưng:** {len(FEATURE_COLUMNS)} đặc trưng.")"""))

    cells.append(_md("""## 1. So sánh Đối đầu 5 Mô hình Học máy (Accuracy, Precision, Recall, F1-score, ROC-AUC)

Tất cả 5 mô hình được tìm kiếm lưới siêu tham số (Grid Search) trên tập Validation (chọn theo `F1-score`) và đánh giá duy nhất một lần trên toàn bộ **1.286.752 khách hàng** của tập Test (`2020-06-22`) tại ngưỡng quyết định mặc định `0.5`."""))

    cells.append(_code("""best_v3 = json.loads(open('../reports/tables/comparison_best_params.json', encoding='utf-8').read())
params_df = pd.DataFrame([{'Mô hình': k, 'Siêu tham số tối ưu (trên Validation)': str(v)} for k, v in best_v3.items()])
show_table(params_df, caption="Siêu tham số tối ưu của 5 mô hình học máy")

comp_df = pd.read_csv('../reports/tables/comparison_metrics.csv')
display_cols = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC', 'TP', 'TN', 'FP', 'FN']
show_table(comp_df[display_cols], caption="Bảng tổng hợp kết quả so sánh 5 mô hình và Luật RFM trên tập Test (1.286.752 khách)")"""))

    cells.append(_code("""# Biểu đồ cột so sánh 5 chỉ số chính trên 5 mô hình + Luật RFM
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC_AUC']
labels = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'ROC-AUC']
colors = {
    'Luật RFM': '#7f7f7f',
    'Logistic Regression': viz.BLUE,
    'Decision Tree': viz.ORANGE,
    'Random Forest': viz.GREEN,
    'XGBoost': viz.RED,
    'KNN': '#9467bd',
}

x = np.arange(len(metrics))
width = 0.13
fig, ax = plt.subplots(figsize=(11.5, 5.2))
for i, row in comp_df.iterrows():
    mname = row['Model']
    vals = [row[m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width, label=mname, color=colors.get(mname, viz.BLUE), alpha=0.88)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.004,
                f"{val:.3f}", ha='center', va='bottom', fontsize=6.8)

ax.set_xticks(x + width * (len(comp_df) - 1) / 2)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0.55, 0.96)
ax.set_ylabel("Giá trị chỉ số")
ax.set_title("So sánh 5 chỉ số đánh giá giữa các mô hình trên tập Test H&M")
ax.legend(ncol=3, fontsize=8.5, loc='upper right')
ax.grid(axis='y', alpha=0.25)
save_fig("comparison_metrics_bar")"""))

    cells.append(_md("""## 2. Đường cong ROC và Ma trận Nhầm lẫn (Confusion Matrix)

- **Đường cong ROC (Receiver Operating Characteristic):** Đo lường khả năng phân tách hai lớp Churn / Active trên mọi ngưỡng xác suất.
- **Ma trận nhầm lẫn (Confusion Matrix):** Làm rõ sự đánh đổi kinh doanh giữa **False Positive (báo động giả — tốn chi phí voucher)** và **False Negative (bỏ sót khách sắp rời bỏ — mất khách hàng vĩnh viễn)**."""))

    cells.append(_code("""from sklearn.metrics import roc_curve, roc_auc_score
from src.modeling_v3 import rfm_rule_score

# Vẽ ROC trên mẫu đại diện 100.000 khách của tập Test
te_sample = te_full.sample(100_000, random_state=42)
X_te = te_sample[FEATURE_COLUMNS].to_numpy()
y_te = te_sample['churn'].to_numpy()

models_v3 = {
    'Logistic Regression': joblib.load('../models/best_logistic_regression.joblib'),
    'Decision Tree': joblib.load('../models/best_decision_tree.joblib'),
    'Random Forest': joblib.load('../models/best_random_forest.joblib'),
    'XGBoost': joblib.load('../models/best_xgboost.joblib'),
    'KNN': joblib.load('../models/best_knn.joblib'),
}

plt.figure(figsize=(8, 5.5))
rfm_s = rfm_rule_score(te_sample)
fpr_r, tpr_r, _ = roc_curve(y_te, rfm_s)
plt.plot(fpr_r, tpr_r, label=f"Luật RFM (AUC={roc_auc_score(y_te, rfm_s):.4f})", color='#7f7f7f', lw=1.6, ls='--')

for name, m in models_v3.items():
    prob = m.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, prob)
    auc_v = roc_auc_score(y_te, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_v:.4f})", color=colors[name], lw=1.8)

plt.plot([0, 1], [0, 1], 'k:', lw=1, label='Ngẫu nhiên (AUC=0.5000)')
plt.xlabel("False Positive Rate (Tỷ lệ báo động giả)")
plt.ylabel("True Positive Rate (Recall)")
plt.title("Đường cong ROC so sánh 5 mô hình học máy trên tập Test")
plt.legend(loc="lower right", fontsize=8.5)
plt.grid(alpha=0.25)
save_fig("comparison_roc")"""))

    cells.append(_code("""# Trực quan hóa Ma trận nhầm lẫn của cả 5 mô hình + Luật RFM trên 1.286.752 khách Test
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
axes = axes.ravel()

for idx, row in comp_df.iterrows():
    ax = axes[idx]
    cm = np.array([[int(row['TN']), int(row['FP'])],
                   [int(row['FN']), int(row['TP'])]])
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Dự báo: Active', 'Dự báo: Churn'], fontsize=8.5)
    ax.set_yticklabels(['Thực tế: Active', 'Thực tế: Churn'], fontsize=8.5)
    ax.set_title(f"{row['Model']}\\n(F1={row['F1']:.4f} | Acc={row['Accuracy']:.4f})", fontsize=10, fontweight='bold')
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = val / cm.sum() * 100
            ax.text(j, i, f"{val:,}\\n({pct:.1f}%)", ha='center', va='center',
                    fontsize=9.5, color='white' if val > cm.max() * 0.55 else 'black')

fig.suptitle("Ma trận nhầm lẫn của các mô hình trên toàn bộ tập Test (1.286.752 khách)", fontsize=13, fontweight='bold')
plt.tight_layout()
save_fig("comparison_confusion_grid")

say(\"\"\"**Nhận xét đối chiếu 5 mô hình:**
- **Decision Tree** đạt **F1-score (`0.8152`)** và **Accuracy (`0.7686`)** cao nhất nhờ **Recall (`0.7888`)** vượt trội (giảm mạnh số lượng bỏ sót khách rời bỏ FN xuống còn `175.875`).
- **KNN** xếp thứ 2 về F1 (`0.8110`) và Accuracy (`0.7650`), tuy nhiên nhược điểm lớn là tốc độ suy luận chậm trên dữ liệu hàng triệu dòng và ROC-AUC thấp nhất (`0.8265`).
- **XGBoost** đạt **ROC-AUC cao nhất (`0.8406`)**, theo sát bởi **Logistic Regression (`0.8395`)** và **Random Forest (`0.8386`)** — khẳng định khả năng xếp hạng xác suất rủi ro tổng thể tốt nhất trên mọi ngưỡng cắt.\"\"\")"""))

    cells.append(_md("""## 2b. Chuẩn hóa Xác suất (Calibration & Brier Score) và Phân tích Lỗi (Error Analysis)

- **Calibration & Brier Score:** Kiểm tra xem xác suất dự báo của 5 mô hình có phản ánh đúng xác suất rời bỏ thực tế hay không (`Brier Score` càng nhỏ càng tốt).
- **Error Analysis:** So sánh hồ sơ hành vi trung bình giữa 4 nhóm kết quả dự báo (`TP`, `TN`, `FP`, `FN`) để hiểu mô hình hay nhầm lẫn ở nhóm khách hàng nào."""))

    cells.append(_code("""from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Chuẩn hóa lý tưởng (Perfectly Calibrated)')
brier_rows = []
for name, m in models_v3.items():
    prob = m.predict_proba(X_te)[:, 1]
    bs = brier_score_loss(y_te, prob)
    brier_rows.append({'Mô hình': name, 'Brier Score (càng thấp càng tốt)': round(bs, 4)})
    frac_pos, mean_pred = calibration_curve(y_te, prob, n_bins=10, strategy='quantile')
    ax.plot(mean_pred, frac_pos, marker='o', lw=1.7, color=colors[name], label=f"{name} (Brier={bs:.4f})")

ax.set_xlabel("Xác suất dự báo trung bình (Predicted probability)")
ax.set_ylabel("Tỷ lệ Churn thực tế (Fraction of positives)")
ax.set_title("Biểu đồ Độ tin cậy Xác suất (Calibration Curve) – 5 mô hình")
ax.legend(loc='upper left', fontsize=8.5)
ax.grid(alpha=0.25)
save_fig("g5_calibration_curves")

show_table(pd.DataFrame(brier_rows).sort_values('Brier Score (càng thấp càng tốt)'),
           caption="Chỉ số Brier Score đo lường độ chính xác xác suất của 5 mô hình")

# Phân tích lỗi (Error Analysis) trên mô hình tốt nhất theo ROC-AUC (XGBoost)
xgb_prob = models_v3['XGBoost'].predict_proba(X_te)[:, 1]
xgb_pred = (xgb_prob >= 0.5).astype(int)
err_df = te_sample[['Recency', 'Frequency', 'Monetary', 'Tenure', 'ProductDiversity', 'OnlineRatio', 'Age']].copy()
err_df['Nhóm'] = np.select(
    [(y_te == 1) & (xgb_pred == 1), (y_te == 0) & (xgb_pred == 0),
     (y_te == 0) & (xgb_pred == 1), (y_te == 1) & (xgb_pred == 0)],
    ['TP (Đúng Churn)', 'TN (Đúng Active)', 'FP (Báo động giả)', 'FN (Bỏ sót Churn)'],
    default='Khác'
)
err_summary = err_df.groupby('Nhóm').agg(['mean', 'median']).round(2)
err_summary.columns = [f"{col}_{stat}" for col, stat in err_summary.columns]
show_table(err_df.groupby('Nhóm')[['Recency', 'Frequency', 'Monetary', 'Tenure', 'ProductDiversity', 'Age']].mean().round(3).reset_index(),
           caption="Hồ sơ hành vi trung bình theo 4 nhóm TP / TN / FP / FN (XGBoost)")"""))

    cells.append(_md("""## 3. Cải tiến Multi-Snapshot, Refit & Mô hình Ensemble (Giai đoạn 5b)"""))

    cells.append(_code("""metrics_5b = pd.read_csv('../reports/tables/g5b_test_metrics.csv')
show_table(metrics_5b, caption="Kết quả Giai đoạn 5b: Huấn luyện đa ngày chốt, Refit & Ensemble (trên 1.286.752 khách Test)")"""))

    cells.append(_md("""## 4. Thực nghiệm Khảo sát Kích thước Mẫu Huấn luyện (Giai đoạn 5d)

Trả lời câu hỏi nghiên cứu: *Huấn luyện trên mẫu 100.000 – 300.000 khách so với toàn bộ 897.645 khách của snapshot Train thay đổi PR-AUC như thế nào?*"""))

    cells.append(_code("""sample_df = pd.read_csv('../reports/tables/g5d_sample_size.csv')
pv = sample_df.pivot(index='n_train', columns='Model', values='PR_AUC').reset_index()
show_table(pv, caption="PR-AUC trên tập Test (1,29 triệu khách) khi tăng kích thước tập huấn luyện")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
for col, color in [('Logistic Regression', viz.BLUE), ('Random Forest', viz.GREEN), ('XGBoost', viz.RED)]:
    sub = sample_df[sample_df['Model'] == col]
    ax.plot(sub['n_train'], sub['PR_AUC'], marker='o', lw=2, color=color, label=col)
ax.set_xscale('log')
ax.set_xlabel("Số lượng khách hàng dùng để huấn luyện (thang log)")
ax.set_ylabel("PR-AUC trên toàn bộ tập Test")
ax.set_title("Quy luật bão hòa hiệu năng PR-AUC theo kích thước mẫu huấn luyện")
ax.legend()
save_fig("g5d_sample_size")"""))

    cells.append(_md("""## 5. Kiểm định tính vững: Ablation Study, Rolling-Origin & Chọn bộ đặc trưng cuối (Giai đoạn 5c & 6b)"""))

    cells.append(_code("""say("### A. Phân tích phân rã (Ablation Study V0 → V3)")
ablation = pd.read_csv('../reports/tables/g5c_ablation.csv')
show_table(ablation, caption="Đóng góp của từng thành phần cải tiến trên tập Test 2020-06-22")

say("### B. Đánh giá Rolling-Origin trên 4 kỳ kiểm thử độc lập (2020-03 → 2020-06)")
rolling = pd.read_csv('../reports/tables/g5c_rolling.csv')
show_table(rolling, caption="Hiệu năng PR-AUC và khoảng tin cậy ghép cặp so với Luật RFM qua 4 kỳ kiểm thử")

rolling_sum = pd.read_csv('../reports/tables/g5c_rolling_summary.csv', index_col=0)
show_table(rolling_sum.reset_index().rename(columns={"index": "Mô hình"}), caption="Tổng hợp kết quả Rolling-Origin qua 4 kỳ kiểm thử")

say("### C. Chọn bộ đặc trưng tối ưu trên tập Validation (Giai đoạn 6b)")
fs_sel = pd.read_csv('../reports/tables/g6b_feature_set_selection.csv')
show_table(fs_sel, caption="So sánh các tập đặc trưng trên tập Validation")

fs_roll = pd.read_csv('../reports/tables/g6b_rolling_by_feature_set.csv')
show_table(fs_roll.drop(columns=['CI95_vs_RFM_per_snapshot'], errors='ignore'), caption="Đối chiếu kết quả Rolling-Origin của các bộ đặc trưng")"""))

    nb.cells = cells
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 06 — Giải thích mô hình bằng SHAP (Giai đoạn 6–7)
# ---------------------------------------------------------------------------------------
def make_notebook_06() -> nbf.NotebookNode:
    nb = _new_nb()
    cells = []

    cells.append(_md("""# Giai đoạn 6–7 — Giải thích Mô hình bằng SHAP (Explainable AI - XAI) trên Dữ liệu H&M

## Mục tiêu nghiên cứu
1. **Bóc tách cơ chế ra quyết định của 3 mô hình học máy:** Sử dụng lý thuyết giá trị Shapley (`LinearExplainer` cho Logistic Regression, `TreeExplainer` cho Random Forest và XGBoost).
2. **Đo lường tầm quan trọng toàn cục (Global Feature Importance):** Xếp hạng các đặc trưng ảnh hưởng mạnh nhất đến dự báo rủi ro rời bỏ của khách hàng H&M.
3. **Phân tích chiều hướng tác động (Beeswarm Summary Plot) & Đường phụ thuộc `Recency` (Dependence Plot).**
4. **Giải thích cục bộ từng khách hàng (Local Waterfall Plot)** và đúc kết **chiến lược giữ chân khách hàng (Actionable Insights)**."""))

    cells.append(_code("""import sys; sys.path.insert(0, '..')
import json, joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import shap
from src import viz, data_prep
from src.viz import vn, say, show_table, save_fig
from src.robustness import build_monthly
viz.setup()

feature_meta = json.loads(open('../models/final_features.json', encoding='utf-8').read())
FEATURES = feature_meta['features']
say(f"- **Bộ đặc trưng được chọn:** `{feature_meta['feature_set']}`\\n"
    f"- **Số lượng đặc trưng:** {len(FEATURES)} đặc trưng.")

lr_model = joblib.load('../models/final_logistic_regression.joblib')
rf_models = joblib.load('../models/final_random_forest.joblib')
xgb_models = joblib.load('../models/final_xgboost.joblib')
rf_model = rf_models[0] if isinstance(rf_models, list) else rf_models
xgb_model = xgb_models[0] if isinstance(xgb_models, list) else xgb_models"""))

    cells.append(_md("""## 1. Tính toán giá trị SHAP và Bảng xếp hạng Tầm quan trọng Toàn cục"""))

    cells.append(_code("""df_monthly = build_monthly()
test_sample = data_prep.load_snapshot("2020-06-22", n=2000, seed=42)
X_test_sample = test_sample[FEATURES].reset_index(drop=True)
background = df_monthly[df_monthly['snapshot_date'] < '2020-03-23'][FEATURES].sample(200, random_state=42)

explainer_xgb = shap.TreeExplainer(xgb_model)
shap_values_xgb = explainer_xgb.shap_values(X_test_sample, check_additivity=False)
if isinstance(shap_values_xgb, list):
    shap_values_xgb = shap_values_xgb[1]
elif shap_values_xgb.ndim == 3:
    shap_values_xgb = shap_values_xgb[:, :, 1]

shap_imp = pd.read_csv('../reports/tables/g6_shap_importance.csv', index_col=0)
show_table(shap_imp.reset_index().rename(columns={"index": "Đặc trưng"}), caption="Bảng xếp hạng tầm quan trọng đặc trưng trung bình mean(|SHAP|) trên không gian log-odds")

top_10 = shap_imp.head(10)[["Logistic Regression", "Random Forest", "XGBoost"]].iloc[::-1]
ax = top_10.plot.barh(figsize=(9.5, 5.5), color=[viz.BLUE, viz.GREEN, viz.RED])
ax.set_xlabel("mean |SHAP value| (đóng góp vào log-odds)")
ax.set_title("So sánh 10 đặc trưng quan trọng nhất giữa 3 mô hình (H&M Test 2020-06-22)")
plt.legend(loc="lower right")
save_fig("g6_shap_bar")"""))

    cells.append(_md("""## 2. Biểu đồ Beeswarm Summary Plot & Đường phụ thuộc phi tuyến của Recency"""))

    cells.append(_code("""plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values_xgb, X_test_sample, show=False, max_display=12)
plt.title("Biểu đồ Beeswarm SHAP - Mô hình XGBoost (Snapshot 2020-06-22)", fontsize=12, fontweight="bold", pad=15)
save_fig("g6_shap_summary_xgb")

corr_df = pd.read_csv('../reports/tables/g6_feature_corr.csv', index_col=0)
show_table(corr_df.reset_index().rename(columns={"index": "Đặc trưng"}).head(10), caption="Top 10 đặc trưng có tương quan Spearman cao nhất với Recency")

plt.figure(figsize=(8, 4.8))
j_rec = FEATURES.index("Recency")
plt.scatter(X_test_sample["Recency"], shap_values_xgb[:, j_rec], s=10, alpha=0.5, color=viz.BLUE)
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(90, color=viz.RED, linestyle=":", label="Ngưỡng 90 ngày (Cửa sổ churn)")
plt.xlabel("Recency (Số ngày kể từ lần mua gần nhất)")
plt.ylabel("Giá trị SHAP (Đóng góp vào log-odds rời bỏ)")
plt.title("Đường phụ thuộc phi tuyến của Recency đối với rủi ro Churn (XGBoost)")
plt.legend()
save_fig("g6_dep_recency")"""))

    cells.append(_md("""## 3. Giải thích cục bộ từng khách hàng (Waterfall Plot) & Hàm ý Quản trị"""))

    cells.append(_code("""probs = xgb_model.predict_proba(X_test_sample)[:, 1]
high_idx = int(np.argmax(probs))
low_idx = int(np.argmin(probs))

base_val = explainer_xgb.expected_value
if not np.isscalar(base_val):
    base_val = base_val[1] if len(base_val) > 1 else base_val[0]

exp_obj = shap.Explanation(
    values=shap_values_xgb,
    base_values=base_val,
    data=X_test_sample.values,
    feature_names=FEATURES,
)

plt.figure(figsize=(9, 4.5))
shap.plots.waterfall(exp_obj[high_idx], show=False)
plt.title(f"Khách hàng nguy cơ rời bỏ cao (Xác suất dự báo: {probs[high_idx]*100:.1f}%)", fontweight="bold", pad=18)
save_fig("g6_waterfall_high_risk")

plt.figure(figsize=(9, 4.5))
shap.plots.waterfall(exp_obj[low_idx], show=False)
plt.title(f"Khách hàng trung thành (Xác suất dự báo: {probs[low_idx]*100:.1f}%)", fontweight="bold", pad=18)
save_fig("g6_waterfall_low_risk")"""))

    cells.append(_md("""## 3b. Giải thích Luật Cây Quyết định (Decision Tree) & So sánh SHAP trên Bộ 26 Đặc trưng

Bên cạnh 3 mô hình cuối (`LR`, `RF`, `XGB`), trong bộ 5 mô hình so sánh ở Notebook 05, **Decision Tree** đạt `F1-score = 0.8152` cao nhất. Phần này trực quan hóa các luật chia nhánh trên cùng của cây quyết định và giá trị SHAP của riêng `Decision Tree` để thấy rõ cách cây phân tách khách hàng."""))

    cells.append(_code("""from sklearn.tree import export_text
from src.features import FEATURE_COLUMNS

dt_model = joblib.load('../models/best_decision_tree.joblib')
X_full_26 = test_sample[FEATURE_COLUMNS].reset_index(drop=True)

# 1. In cấu trúc luật phân nhánh 3 tầng đầu tiên của Decision Tree
tree_rules = export_text(dt_model, feature_names=FEATURE_COLUMNS, max_depth=3)
print("Cấu trúc luật 3 tầng đầu tiên của Decision Tree:\\n")
print(tree_rules)

# 2. Tính SHAP TreeExplainer cho Decision Tree
explainer_dt = shap.TreeExplainer(dt_model)
sv_dt = explainer_dt.shap_values(X_full_26, check_additivity=False)
if isinstance(sv_dt, list):
    sv_dt = sv_dt[1]
elif sv_dt.ndim == 3:
    sv_dt = sv_dt[:, :, 1]

dt_imp = pd.DataFrame({
    'Đặc trưng': FEATURE_COLUMNS,
    'mean_|SHAP| (Decision Tree)': np.abs(sv_dt).mean(axis=0)
}).sort_values('mean_|SHAP| (Decision Tree)', ascending=False).head(10).reset_index(drop=True)
show_table(dt_imp.round(4), caption="Top 10 đặc trưng quan trọng nhất theo SHAP của mô hình Decision Tree")

fig, ax = plt.subplots(figsize=(8.5, 4.5))
ax.barh(dt_imp['Đặc trưng'][::-1], dt_imp['mean_|SHAP| (Decision Tree)'][::-1], color=viz.ORANGE, alpha=0.88)
ax.set_xlabel("mean |SHAP value| (trên thang xác suất)")
ax.set_title("Top 10 đặc trưng ảnh hưởng mạnh nhất đến Decision Tree (SHAP)")
save_fig("g6_shap_decision_tree")"""))

    cells.append(_md("""## 4. Hàm ý quản trị kinh doanh (Actionable Business Insights)

1. **Ngưỡng can thiệp sớm theo `Recency` (40–60 ngày):** Đường phụ thuộc SHAP của `Recency` chuyển từ âm sang dương mạnh trong khoảng 40–60 ngày kể từ giao dịch gần nhất. Doanh nghiệp nên kích hoạt chiến dịch chăm sóc tự động ngay tại mốc 45 ngày thay vì đợi đến 90 ngày.
2. **Kết hợp tần suất lịch sử (`Frequency`) và hoạt động 90 ngày gần nhất (`Frequency_90d`):** Khách hàng có tổng số ngày mua lịch sử cao nhưng `Frequency_90d = 0` là nhóm khách hàng giá trị cao đang suy giảm tương tác, cần ưu tiên trong danh sách Top-K% gọi điện/gửi ưu đãi cá nhân hóa.
3. **Vai trò của độ tuổi (`Age`) và kênh mua sắm (`OnlineRatio`):** Nhóm khách hàng trẻ tuổi và khách hàng kết hợp cả hai kênh (Omnichannel) có xu hướng quay lại mua sắm thường xuyên hơn nhóm chỉ mua đơn lẻ."""))

    nb.cells = cells
    return nb


def _format_mime(obj) -> dict:
    data = {"text/plain": repr(obj)}
    if hasattr(obj, "_repr_markdown_"):
        md = obj._repr_markdown_()
        if md is not None:
            data["text/markdown"] = md
    elif hasattr(obj, "_repr_html_"):
        html = obj._repr_html_()
        if html is not None:
            data["text/html"] = html
    return data


def _execute(nb: nbf.NotebookNode, name: str) -> None:
    import ast
    import base64
    import io
    import os
    import sys
    import IPython.display as ipd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import viz

    old_cwd = os.getcwd()
    old_stdout = sys.stdout
    old_ipd_display = ipd.display
    old_viz_display = viz.display
    old_plt_show = plt.show

    os.chdir(NOTEBOOKS_DIR)
    ns = {"__name__": "__main__"}
    exec_count = 0

    try:
        for cell in nb.cells:
            if cell.cell_type != "code" or not cell.source.strip():
                continue
            exec_count += 1
            cell.execution_count = exec_count
            outputs = []
            buf = io.StringIO()

            def _flush_stdout():
                txt = buf.getvalue()
                if txt:
                    outputs.append(nbf.v4.new_output("stream", name="stdout", text=txt))
                    buf.seek(0)
                    buf.truncate(0)

            def _custom_display(*objs, **kwargs):
                _flush_stdout()
                for obj in objs:
                    outputs.append(nbf.v4.new_output("display_data", data=_format_mime(obj), metadata={}))

            def _custom_show(*args, **kwargs):
                _flush_stdout()
                for num in plt.get_fignums():
                    fig = plt.figure(num)
                    bio = io.BytesIO()
                    fig.savefig(bio, format="png", dpi=110, bbox_inches="tight")
                    b64 = base64.b64encode(bio.getvalue()).decode("ascii")
                    w, h = fig.get_size_inches() * fig.dpi
                    ax_n = len(fig.axes)
                    outputs.append(
                        nbf.v4.new_output(
                            "display_data",
                            data={"image/png": b64, "text/plain": f"<Figure size {int(w)}x{int(h)} with {ax_n} Axes>"},
                            metadata={},
                        )
                    )
                plt.close("all")

            ipd.display = _custom_display
            viz.display = _custom_display
            plt.show = _custom_show
            ns["display"] = _custom_display
            sys.stdout = buf

            tree = ast.parse(cell.source, filename=f"<{name}:cell-{exec_count}>")
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)
                ast.fix_missing_locations(tree)
                ast.fix_missing_locations(last_expr)
                if tree.body:
                    exec(compile(tree, f"<{name}:cell-{exec_count}>", "exec"), ns)
                val = eval(compile(last_expr, f"<{name}:cell-{exec_count}>", "eval"), ns)
                _flush_stdout()
                if val is not None:
                    outputs.append(
                        nbf.v4.new_output(
                            "execute_result",
                            data=_format_mime(val),
                            execution_count=exec_count,
                            metadata={},
                        )
                    )
            else:
                exec(compile(tree, f"<{name}:cell-{exec_count}>", "exec"), ns)

            _flush_stdout()
            if plt.get_fignums():
                _custom_show()
            cell.outputs = outputs
    finally:
        sys.stdout = old_stdout
        ipd.display = old_ipd_display
        viz.display = old_viz_display
        plt.show = old_plt_show
        os.chdir(old_cwd)

    path = NOTEBOOKS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"-> Đã lưu và thực thi thành công: {path}", flush=True)


def main(targets=None):
    """Chạy: python -m src.build_notebooks [01] [02] [03] [04] [05] [06]  (mặc định: cả 6)."""
    import sys
    targets = targets or sys.argv[1:] or ["01", "02", "03", "04", "05", "06"]
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    makers = {
        "01": (make_notebook_01, "01_eda.ipynb"),
        "02": (make_notebook_02, "02_labeling.ipynb"),
        "03": (make_notebook_03, "03_features.ipynb"),
        "04": (make_notebook_04, "04_split.ipynb"),
        "05": (make_notebook_05, "05_modeling.ipynb"),
        "06": (make_notebook_06, "06_shap.ipynb"),
    }
    for t in targets:
        make, name = makers[t]
        print(f"Đang tạo và thực thi notebooks/{name}...", flush=True)
        _execute(make(), name)


if __name__ == "__main__":
    main()
