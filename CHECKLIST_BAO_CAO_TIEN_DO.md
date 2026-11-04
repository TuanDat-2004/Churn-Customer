# CHECKLIST BÁO CÁO TIẾN ĐỘ ĐỒ ÁN TỐT NGHIỆP

**Đề tài:** Nghiên cứu và so sánh hiệu quả các thuật toán học máy trong việc dự báo hành vi rời bỏ của khách hàng thương mại điện tử  
**Giảng viên hướng dẫn:** Th.S Trịnh Trọng Thành  

---

## 0. Chuẩn bị trước khi vào báo cáo
- [ ] Mở sẵn VS Code / Jupyter với 4 file Notebook theo đúng thứ tự:
  1. `notebooks/01_eda.ipynb`
  2. `notebooks/02_labeling.ipynb`
  3. `notebooks/03_features.ipynb`
  4. `notebooks/04_split.ipynb`
- [ ] Tất cả các ô code và biểu đồ trong 4 notebook đã có sẵn kết quả hiển thị (không cần chạy lại trực tiếp lúc báo cáo để tránh mất thời gian chờ).

---

## 1. Mở đầu: Lý do chọn đề tài & Bộ dữ liệu (1 phút)
- [ ] **Vì sao chọn bài toán Dự báo rời bỏ (Churn Prediction)?**
  - Chi phí tìm khách hàng mới đắt gấp **5–7 lần** giữ chân khách cũ.
  - Đặc thù thương mại điện tử là **không có hợp đồng ràng buộc (non-contractual)**: khách rời bỏ âm thầm không thông báo hủy, nên phải dùng Học máy dự báo từ lịch sử giao dịch.
- [ ] **Vì sao chọn bộ dữ liệu `Online Retail II` (UCI)?**
  - Dữ liệu giao dịch thực tế của doanh nghiệp bán lẻ trực tuyến tại Anh trong **2 năm liên tiếp (`01/12/2009 – 09/12/2011`)** với **1.067.371 dòng**.
  - Đủ độ dài thời gian để phân tích chu kỳ mua lại, tính đặc trưng RFM mở rộng và chia tập theo thời gian thực tế.

---

## 2. Giai đoạn 1 — Làm sạch & Khám phá dữ liệu (`notebooks/01_eda.ipynb`)
- [ ] **Mục 1–3 (Quy trình làm sạch 6 bước):**
  - Từ **1.067.371 dòng** gốc $\rightarrow$ loại dòng trùng (`34.335 dòng`), loại dòng thiếu `Customer ID` (`235.151 dòng` khách vãng lai), loại mã phí nội bộ/test (`POST, M, BANK CHARGES...`), loại giá/số lượng $\le 0$.
  - **Quan trọng:** Không xóa bỏ hóa đơn hủy (mã bắt đầu bằng `'C'`), mà tách riêng thành **18.390 dòng hủy** (`cancelled_invoices.csv`) để tính tỷ lệ hủy đơn `CancelRate` ở Giai đoạn 3.
  - Còn lại **776.579 dòng mua hợp lệ** của **5.852 khách hàng**, lưu vào biến `df_valid` (bảng chuẩn dùng làm gốc cho toàn bộ các bước sau).
- [ ] **Mục 4.1 (Biểu đồ Doanh thu theo tháng):**
  - Doanh thu tăng vọt vào **tháng 9, 10, 11** hàng năm do khách nhập hàng mùa lễ Giáng sinh $\rightarrow$ dữ liệu có **tính mùa vụ rất mạnh** (tiền đề cho Giai đoạn 4).
- [ ] **Mục 4.2 (Biểu đồ Khoảng cách giữa 2 lần mua liên tiếp & Các mốc phân vị):**
  - Ghép các hóa đơn trong cùng 1 ngày của 1 khách thành **1 lần ghé mua**.
  - **Trung vị (`P50`) = 32 ngày** (50% các lần quay lại diễn ra trong vòng 1 tháng); **Trung bình = 59,3 ngày**.
  - **Phân vị `P75 = 70 ngày`**, **`P90 = 148 ngày`**, **`P95 = 221 ngày`**.
  - **Tại sao chọn ngưỡng Churn = 90 ngày (1 quý)?** Vì tại mốc 90 ngày đã bao phủ tới **80,6%** toàn bộ các lần quay lại mua hàng (cứ 10 lần khách còn gắn bó thì hơn 8 lần họ quay lại trong vòng 90 ngày). Im lặng quá 90 ngày là bất thường + tròn 1 quý kinh doanh.

---

## 3. Giai đoạn 2 — Chọn ngày chốt & Gán nhãn chống rò rỉ (`notebooks/02_labeling.ipynb`)
- [ ] **Mục 1 (Nguyên tắc Ngày chốt `Snapshot Date` = `09/09/2011`):**
  - Ngày cuối cùng của bộ dữ liệu là `09/12/2011`, lùi lại đúng **90 ngày** ra ngày chốt **`09/09/2011`**.
  - **Chống rò rỉ dữ liệu (Data Leakage):**
    - Giao dịch **trước `09/09/2011`** (**612.030 dòng mua** + **14.519 dòng hủy**) $\rightarrow$ chỉ dùng để tính **đặc trưng (Features)**.
    - Giao dịch **90 ngày sau (`10/09/2011 – 09/12/2011`)** $\rightarrow$ chỉ dùng để xem khách có quay lại không nhằm **gán nhãn `churn`**.
- [ ] **Mục 2 (Kết quả gán nhãn trên `5.245 khách hàng`):**
  - **Khách rời bỏ (`churn = 1`):** **2.970 khách (56,6%)** — không phát sinh đơn nào trong 90 ngày sau ngày chốt.
  - **Khách ở lại (`churn = 0`):** **2.275 khách (43,4%)** — có ít nhất 1 đơn mua hợp lệ trong 90 ngày sau ngày chốt.
  - Tỷ lệ `56,6% / 43,4%` khá cân bằng, rất thuận lợi để huấn luyện mô hình.
- [ ] **Mục 3 (Bảng & Biểu đồ Phân tích độ nhạy 3 mốc 60 / 90 / 120 ngày):**
  - Ngưỡng **60 ngày:** Churn vọt lên **65,2%** (báo động giả cao).
  - Ngưỡng **120 ngày:** Mất thêm 1 tháng dữ liệu và quá trễ để giữ chân khách.
  - $\rightarrow$ Ngưỡng **90 ngày (56,6%)** là điểm cân bằng tối ưu nhất.

---

## 4. Giai đoạn 3 — Tạo 21 đặc trưng hành vi (`notebooks/03_features.ipynb`)
- [ ] **Mục 1 (Gom `612.030 dòng` hóa đơn quá khứ thành bảng `5.245 khách × 21 đặc trưng`):**
  - **Nhóm 1 — RFM & cơ bản (7 biến):** `Recency`, `Frequency`, `Monetary`, `ProductDiversity` (độ đa dạng mặt hàng), `CancelRate` (tỷ lệ hủy đơn), `AOV` (giá trị trung bình đơn), `MonthlySpendStd` (độ biến động chi tiêu tháng).
  - **Nhóm 2 — Cửa sổ ngắn hạn 30 & 90 ngày sát ngày chốt (4 biến):** `Frequency_30d`, `Frequency_90d`, `Monetary_30d`, `Monetary_90d` (bắt tín hiệu khách xưa mua nhiều nhưng gần đây ngưng mua).
  - **Nhóm 3 — Xu hướng suy giảm (2 biến):** `Ratio_Freq_90d`, `Ratio_Monetary_90d` (tỷ trọng 90 ngày cuối so với cả đời).
  - **Nhóm 4 — Vòng đời & Nhịp mua cá nhân (4 biến):** `Tenure` (thâm niên), `IsOneTimeBuyer` (cờ khách mua đúng 1 ngày — chiếm **31,3% = 1.644 khách**), `AvgInterPurchaseDays` (nhịp mua trung bình của riêng khách đó), `RecencyToIntervalRatio` (thời gian im lặng hiện tại gấp mấy lần nhịp mua quen thuộc).
  - **Nhóm 5 — Biến đổi Log (4 biến):** `Frequency_log`, `Monetary_log`, `Tenure_log`, `AvgInterPurchase_log` — lấy $\log(1+x)$ để nén các giá trị mua sỉ khổng lồ, giúp mô hình tuyến tính học tốt hơn.
- [ ] **Mục 2 (Bảng so sánh trung bình giữa nhóm Ở lại và Rời bỏ):**
  - Chi tiêu 30 ngày cuối (`Monetary_30d`): Nhóm ở lại chi **235,57 bảng** vs Nhóm rời bỏ chỉ chi **28,51 bảng** (gấp hơn 8 lần).
  - Tỷ số im lặng so với nhịp cá nhân (`RecencyToIntervalRatio`): Nhóm ở lại **1,86 lần** vs Nhóm rời bỏ **3,97 lần**.
  - Khách mua 1 lần (`IsOneTimeBuyer`): Nhóm ở lại **15%** vs Nhóm rời bỏ **44%**.
- [ ] **Mục 3 & 4 (Biểu đồ tương quan Spearman & Phân phối Log):**
  - Thanh màu đỏ (tương quan dương với churn: `Recency`, `RecencyToIntervalRatio`, `IsOneTimeBuyer`) $\rightarrow$ càng cao càng dễ bỏ đi.
  - Thanh màu xanh (tương quan âm với churn: `Frequency`, `Monetary`, `Frequency_90d`) $\rightarrow$ càng cao càng gắn bó.

---

## 5. Giai đoạn 4 — Chia tập dữ liệu theo thời gian (`notebooks/04_split.ipynb`)
- [ ] **Mục 1 (Tại sao chia theo thời gian `Temporal Split` mà không chia ngẫu nhiên `Random Split`?):**
  - Chia ngẫu nhiên sẽ làm mô hình học thông tin tương lai để đoán quá khứ.
  - Chọn **3 ngày chốt cách nhau đúng 6 tháng** (lớn hơn cửa sổ nhãn 90 ngày nên nhãn tập trước kết thúc hoàn toàn trước ngày chốt tập sau):
    1. **Tập Train (`09/09/2010`):** **3.331 khách** — Tỷ lệ churn **42,1%** (dùng để dạy mô hình).
    2. **Tập Validation (`09/03/2011`):** **4.549 khách** — Tỷ lệ churn **65,2%** (dùng để chọn siêu tham số).
    3. **Tập Test (`09/09/2011`):** **5.245 khách** — Tỷ lệ churn **56,6%** (chỉ dùng 1 lần để đánh giá cuối cùng).
- [ ] **Mục 2 & 3 (Giải thích vì sao tỷ lệ Churn chênh lệch giữa các tập & Biểu đồ trục thời gian):**
  - Tập Train và Test có ngày chốt tháng 9 $\rightarrow$ cửa sổ nhãn 90 ngày rơi vào **tháng 10, 11, 12 (mùa cao điểm Giáng sinh)** nên khách mua lại nhiều, tỷ lệ rời bỏ thấp (`42,1%` và `56,6%`).
  - Tập Val có ngày chốt tháng 3 $\rightarrow$ cửa sổ nhãn rơi vào **tháng 3, 4, 5 (mùa thấp điểm)** nên tỷ lệ rời bỏ cao (`65,2%`).
- [ ] **Mục 4 (Kiểm tra toàn vẹn & Khách hàng lặp lại giữa các kỳ):**
  - Khách đã mua ở kỳ trước tiếp tục xuất hiện trong lịch sử kỳ sau là hoàn toàn tự nhiên theo thời gian (đúng kịch bản doanh nghiệp định kỳ mỗi quý dự báo lại trên tập khách hàng hiện hữu). Không bị rò rỉ nhãn vì 21 đặc trưng và nhãn 90 ngày được tính mới hoàn toàn ở mỗi kỳ.

---

## 6. Chốt báo cáo: Tiến độ hiện tại & Kế hoạch tiếp theo (1 phút)
- [ ] **Hiện trạng:** Đã hoàn thành xong Giai đoạn 1 đến Giai đoạn 4; hiện đang thực hiện **Giai đoạn 5 (Huấn luyện và so sánh mô hình)**.
- [ ] **4 công việc tiếp theo sẽ triển khai:**
  - [ ] **Bước 1 — Hoàn thiện Giai đoạn 5 (Huấn luyện & So sánh thuật toán):**
    - Huấn luyện 3 thuật toán đại diện 3 trường phái: **Logistic Regression** (tuyến tính), **Random Forest** (Bagging), **XGBoost** (Boosting) + thử nghiệm kết hợp **Ensemble**.
    - So sánh với **Luật RFM truyền thống** qua các chỉ số **PR-AUC, ROC-AUC** và **Recall@Top-K% / Lift@Top-K%** (tối ưu ngân sách chăm sóc Top 10%–20% khách nguy cơ cao nhất).
  - [ ] **Bước 2 — Thực hiện Giai đoạn 6 (Giải thích mô hình bằng SHAP & Đề xuất kinh doanh):**
    - Dùng **SHAP (Explainable AI)** để mở "hộp đen" mô hình, xác định đặc trưng nào tác động mạnh nhất và tìm **ngưỡng số ngày im lặng (`Recency`) cần can thiệp sớm** trước khi khách chạm mốc 90 ngày.
  - [ ] **Bước 3 — Xây dựng Website Demo ứng dụng (Deploy Model lên Web):**
    - Đóng gói mô hình tốt nhất (`.joblib`) đưa lên giao diện Website trực quan để người dùng:
      1. Xem bảng xếp hạng **Top khách hàng có nguy cơ rời bỏ cao nhất**.
      2. Tra cứu từng mã khách hàng / nhập thông số để **dự báo xác suất rời bỏ tức thì**, kèm biểu đồ giải thích nguyên nhân và gợi ý hành động giữ chân khách.
  - [ ] **Bước 4 — Hoàn thiện cuốn Báo cáo tốt nghiệp:**
    - Tổng hợp toàn bộ bảng biểu, hình ảnh thực nghiệm và kết quả Website Demo để nộp thầy duyệt.

