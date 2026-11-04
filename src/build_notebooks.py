"""Tạo và thực thi notebooks 05_modeling.ipynb và 06_shap.ipynb.

Tự động hóa hoàn toàn việc tạo 2 notebook chuẩn học thuật cho đồ án tốt nghiệp,
chạy và nhúng toàn bộ kết quả bảng biểu, biểu đồ trực quan vào file .ipynb.
"""
import json
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = ROOT / "notebooks"


def make_notebook_05() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    }

    cells = []

    # Cell 0: Markdown Giới thiệu
    cells.append(nbf.v4.new_markdown_cell("""# Giai đoạn 5 — Huấn luyện và Đánh giá So sánh Mô hình Dự báo Churn

## Mục tiêu nghiên cứu
1. **Xây dựng mô hình cơ sở (Baselines):** Mô hình ngẫu nhiên/tiền nghiệm (Dummy Classifier) và Luật quy tắc nghiệp vụ kinh điển (Luật RFM).
2. **Huấn luyện và tinh chỉnh các thuật toán học máy:** Logistic Regression (mô hình tuyến tính), Random Forest (mô hình nhóm Bagging), và XGBoost (mô hình tăng cường Gradient Boosting).
3. **Đánh giá đa chiều trên bài toán phân lớp mất cân bằng:** PR-AUC (Average Precision), ROC-AUC, Recall@Top-K% và Lift@Top-K%.
4. **Mô hình kết hợp (Ensemble Model):** Kết hợp thứ hạng xác suất dự báo từ các mô hình thành phần (Rank-averaging).
5. **Kiểm định tính vững (Robustness Analysis):** Phân tích phân rã (Ablation study), đánh giá đa thời điểm Rolling-origin, và ước lượng khoảng tin cậy thống kê Bootstrap 95%.

---
**Đầu vào:** `data/processed/features_{train,val,test}.csv` và dữ liệu chu kỳ tháng `features_monthly.csv`.  
**Đầu ra:** Các bảng đánh giá `reports/tables/g5*.csv` và biểu đồ trực quan `reports/figures/g5*.png`."""))

    # Cell 1: Setup & Import
    cells.append(nbf.v4.new_code_cell("""import sys
sys.path.insert(0, '..')

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score

from src import viz, data_prep
from src.viz import vn, say, show_table, save_fig
from src.features import FEATURE_COLUMNS
from src.modeling import evaluate, rfm_rule_score

viz.setup()
say("Đã nạp đầy đủ các thư viện và thiết lập giao diện biểu đồ thống nhất.")"""))

    # Cell 2: Nạp dữ liệu
    cells.append(nbf.v4.new_markdown_cell("""## 1. Nạp dữ liệu các tập Train, Validation và Test

Dữ liệu được chia theo thời gian ở Giai đoạn 4:
- **Tập Train (Snapshot 2010-09-09):** Dùng để huấn luyện trọng số mô hình.
- **Tập Validation (Snapshot 2011-03-09):** Dùng độc quyền để tinh chỉnh siêu tham số (Hyperparameter Tuning).
- **Tập Test (Snapshot 2011-09-09):** Đánh giá khách quan độc lập, chỉ dùng đúng 1 lần duy nhất."""))

    cells.append(nbf.v4.new_code_cell("""train = pd.read_csv('../data/processed/features_train.csv')
val = pd.read_csv('../data/processed/features_val.csv')
test = pd.read_csv('../data/processed/features_test.csv')

say(f"- **Train (Snapshot 2010-09-09):** {vn(len(train))} khách hàng (Tỷ lệ churn: {train['churn'].mean()*100:.2f}%)\\n"
    f"- **Val   (Snapshot 2011-03-09):** {vn(len(val))} khách hàng (Tỷ lệ churn: {val['churn'].mean()*100:.2f}%)\\n"
    f"- **Test  (Snapshot 2011-09-09):** {vn(len(test))} khách hàng (Tỷ lệ churn: {test['churn'].mean()*100:.2f}%)\\n"
    f"- **Số lượng đặc trưng:** {len(FEATURE_COLUMNS)} đặc trưng hành vi và giao dịch.")"""))

    # Cell 3: Baseline & Tuning
    cells.append(nbf.v4.new_markdown_cell("""## 2. Tinh chỉnh siêu tham số trên tập Validation

Để tránh hiện tượng **Data Leakage (Rò rỉ dữ liệu)** và **Overfitting**, toàn bộ quá trình tìm kiếm siêu tham số được đo lường bằng chỉ số **PR-AUC trên tập Validation**, tuyệt đối không nhìn vào tập Test."""))

    cells.append(nbf.v4.new_code_cell("""tuning_lr = pd.read_csv('../reports/tables/g5_tuning_logistic_regression.csv')
tuning_rf = pd.read_csv('../reports/tables/g5_tuning_random_forest.csv')
tuning_xgb = pd.read_csv('../reports/tables/g5_tuning_xgboost.csv')

say("### Bảng kết quả tinh chỉnh siêu tham số trên tập Validation (Top cấu hình tốt nhất)")
display(pd.DataFrame({
    'Mô hình': ['Logistic Regression', 'Random Forest', 'XGBoost'],
    'Cấu hình tối ưu': [
        "C=0.01, class_weight='balanced'",
        "max_depth=4, min_samples_leaf=5",
        "max_depth=2, learning_rate=0.03, subsample=1.0"
    ],
    'Validation PR-AUC': [
        f"{tuning_lr['val_PR_AUC'].max():.4f}",
        f"{tuning_rf['val_PR_AUC'].max():.4f}",
        f"{tuning_xgb['val_PR_AUC'].max():.4f}"
    ]
}))"""))

    # Cell 4: Đánh giá trên tập Test
    cells.append(nbf.v4.new_markdown_cell("""## 3. Đánh giá trên tập Test (Snapshot 2011-09-09)

So sánh hiệu năng giữa mô hình Dummy (dự đoán theo tỷ lệ nền), Luật Heuristic RFM và 3 mô hình học máy trên các chỉ số chính:
- **PR-AUC:** Đo lường diện tích dưới đường cong Precision-Recall (trọng tâm cho bài toán mất cân bằng nhãn).
- **ROC-AUC:** Đo lường khả năng phân tách tổng quát giữa 2 lớp.
- **Recall@K% & Lift@K%:** Đo lường hiệu quả kinh doanh thực tế khi doanh nghiệp chỉ có ngân sách tiếp cận Top 10%, 20%, 30% khách hàng có rủi ro cao nhất."""))

    cells.append(nbf.v4.new_code_cell("""test_metrics = pd.read_csv('../reports/tables/g5_test_metrics.csv')
show_table(test_metrics, index=True, caption="Bảng so sánh hiệu năng các mô hình trên tập Test (Giai đoạn 5 ban đầu)")"""))

    # Cell 5: Vẽ đường PR Curve
    cells.append(nbf.v4.new_markdown_cell("""## 4. Đường cong Precision-Recall Curve"""))

    cells.append(nbf.v4.new_code_cell("""models = {
    "Logistic Regression": joblib.load('../models/g5_logistic_regression.joblib'),
    "Random Forest": joblib.load('../models/g5_random_forest.joblib'),
    "XGBoost": joblib.load('../models/g5_xgboost.joblib')
}

X_test = test[FEATURE_COLUMNS]
y_test = test['churn']

plt.figure(figsize=(8, 5.5))
plt.axhline(y_test.mean(), ls=":", color="gray", label=f"Dummy (Tỷ lệ nền: {y_test.mean():.3f})")

rfm_scores = rfm_rule_score(test)
p_rfm, r_rfm, _ = precision_recall_curve(y_test, rfm_scores)
plt.plot(r_rfm, p_rfm, label=f"Luật RFM (AP={average_precision_score(y_test, rfm_scores):.3f})", color=viz.ORANGE, lw=1.5)

colors = {"Logistic Regression": viz.BLUE, "Random Forest": viz.GREEN, "XGBoost": viz.RED}
for name, m in models.items():
    prob = m.predict_proba(X_test)[:, 1]
    p, r, _ = precision_recall_curve(y_test, prob)
    ap = average_precision_score(y_test, prob)
    plt.plot(r, p, label=f"{name} (AP={ap:.3f})", color=colors[name], lw=1.5)

plt.xlabel("Recall (Độ nhạy)")
plt.ylabel("Precision (Độ chuẩn xác)")
plt.title("Đường cong Precision-Recall trên tập Test (Snapshot 2011-09-09)")
plt.legend(loc="lower left")
save_fig("g5_pr_curves")"""))

    # Cell 6: Cải tiến đa thời điểm & Ensemble
    cells.append(nbf.v4.new_markdown_cell("""## 5. Tối ưu cải tiến: Mở rộng dữ liệu huấn luyện & Mô hình Ensemble (Giai đoạn 5b)

Trong bước cải tiến:
1. **Tăng cường quy mô dữ liệu:** Gộp nhiều ngày chốt (Multi-snapshot) giúp số lượng mẫu train tăng từ 3.331 lên 22.417 dòng.
2. **Refit trên dữ liệu gần test:** Huấn luyện lại trên các snapshot quý 2/2011 để thu hẹp khoảng cách phân phối.
3. **Mô hình kết hợp Ensemble:** Kết hợp xếp hạng xác suất (Rank-averaging) giữa LR, RF và XGBoost.
4. **Ước lượng độ tin cậy:** Tính khoảng tin cậy Bootstrap 95% (CI 95%) cho chỉ số PR-AUC."""))

    cells.append(nbf.v4.new_code_cell("""metrics_5b = pd.read_csv('../reports/tables/g5b_test_metrics.csv')
show_table(metrics_5b, index=True, caption="Kết quả sau cải tiến: Multi-snapshot, Refit & Ensemble (Kèm khoảng tin cậy CI 95%)")"""))

    # Cell 7: Ablation & Rolling-origin
    cells.append(nbf.v4.new_markdown_cell("""## 6. Kiểm định tính vững & Ý nghĩa thống kê (Giai đoạn 5c)

Để kiểm chứng chặt chẽ cho báo cáo tốt nghiệp, ta thực hiện:
- **Ablation Study (Phân tích phân rã):** Thêm lần lượt từng kỹ thuật vào mô hình để đo lường chính xác kỹ thuật nào mang lại đóng góp thực sự.
- **Rolling-Origin Test (Đánh giá đa thời điểm):** Kiểm thử trên 4 ngày chốt liên tiếp từ tháng 06/2011 đến 09/2011."""))

    cells.append(nbf.v4.new_code_cell("""say("### A. Kết quả Phân tích Phân rã (Ablation Study)")
ablation = pd.read_csv('../reports/tables/g5c_ablation.csv')
show_table(ablation, caption="Đóng góp của từng kỹ thuật (Kiểm định Bootstrap ghép cặp)")

say("### B. Đánh giá đa thời điểm Rolling-Origin (4 ngày chốt kiểm thử liên tiếp)")
rolling = pd.read_csv('../reports/tables/g5c_rolling.csv')
show_table(rolling, caption="Hiệu năng PR-AUC qua 4 mốc thời gian kiểm thử độc lập")

say("### C. Tổng hợp so sánh với Luật RFM qua các thời điểm")
rolling_sum = pd.read_csv('../reports/tables/g5c_rolling_summary.csv', index_col=0)
show_table(rolling_sum.reset_index().rename(columns={"index": "Mô hình"}), caption="Tóm tắt chênh lệch so với Luật RFM")"""))

    # Cell 8: Kết luận
    cells.append(nbf.v4.new_markdown_cell("""## 7. Kết luận khoa học cho Báo cáo tốt nghiệp

Từ kết quả thực nghiệm toàn diện ở Giai đoạn 5:
1. **Sức mạnh của Baseline nghiệp vụ:** Luật RFM đơn giản đạt hiệu năng rất cao (PR-AUC ~ 0.810 đến 0.886) vì đặc trưng `Recency` đã bao hàm phần lớn tín hiệu của hành vi rời bỏ.
2. **Sự vượt trội của mô hình Ensemble:** Mô hình Ensemble (kết hợp LR + RF + XGBoost) đạt hiệu năng cao nhất trên toàn bộ 4/4 mốc thời gian kiểm thử (PR-AUC trung bình đạt **0.8646**, cao hơn luật RFM **+0.0095** có ý nghĩa thống kê ở mức tin cậy 95%).
3. **Đóng góp của dữ liệu thời gian:** Kỹ thuật bổ sung dữ liệu snapshot gần thời điểm dự báo (Refit) mang lại cải thiện rõ rệt nhất (+0.0162 PR-AUC), chứng minh tầm quan trọng của việc cập nhật mô hình định kỳ theo thời gian."""))

    nb.cells = cells
    return nb


def make_notebook_06() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    }

    cells = []

    # Cell 0: Giới thiệu
    cells.append(nbf.v4.new_markdown_cell("""# Giai đoạn 6 — Giải thích Mô hình bằng SHAP (Explainable AI - XAI)

## Mục tiêu nghiên cứu
1. **Bóc tách cơ chế ra quyết định ("Hộp đen" Machine Learning):** Áp dụng lý thuyết giá trị Shapley từ lý thuyết trò chơi hợp tác để lượng hóa đóng góp biên của từng đặc trưng vào dự báo rủi ro rời bỏ.
2. **Đo lường tầm quan trọng toàn cục (Global Feature Importance):** So sánh mức độ ảnh hưởng của các đặc trưng trên cả 3 mô hình học máy (Logistic Regression, Random Forest, XGBoost).
3. **Phân tích chiều hướng tác động (Beeswarm Summary Plot):** Khảo sát xem giá trị đặc trưng cao hay thấp sẽ làm tăng hay giảm khả năng churn.
4. **Phân tích hiệu ứng phi tuyến (Dependence Plot) & Tương quan:** Đi sâu vào đặc trưng then chốt `Recency` và các biến nhịp mua sắm.
5. **Giải thích cục bộ từng trường hợp khách hàng (Local Waterfall Plot):** Phân tích chi tiết nguyên nhân rủi ro cho từng khách hàng cụ thể.
6. **Đề xuất hành động kinh doanh (Actionable Business Insights):** Chuyển đổi kết quả giải thích thành chiến lược giữ chân khách hàng khả thi cho doanh nghiệp.

---
**Đầu vào:** Mô hình cuối `models/final_*.joblib`, danh sách 18 đặc trưng tối ưu `models/final_features.json`.  
**Đầu ra:** Bảng `reports/tables/g6*.csv` và biểu đồ trực quan `reports/figures/g6*.png`."""))

    # Cell 1: Setup & Import
    cells.append(nbf.v4.new_code_cell("""import sys
sys.path.insert(0, '..')

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src import viz, data_prep
from src.viz import vn, say, show_table, save_fig

viz.setup()
say("Đã nạp thư viện SHAP và thiết lập môi trường giải thích mô hình.")"""))

    # Cell 2: Nạp mô hình & dữ liệu
    cells.append(nbf.v4.new_markdown_cell("""## 1. Nạp Mô hình cuối cùng & Bộ 18 đặc trưng tối ưu

Mô hình được chọn từ bước tối ưu hóa Giai đoạn 6b (loại bỏ các biến log trùng lặp và biến mùa vụ dạng nhãn, giữ lại 18 đặc trưng hành vi và chu kỳ mua sắm cốt lõi)."""))

    cells.append(nbf.v4.new_code_cell("""with open('../models/final_features.json', 'r', encoding='utf-8') as f:
    feature_meta = json.load(f)

FEATURES = feature_meta['features']
say(f"- **Bộ đặc trưng:** `{feature_meta['feature_set']}`\\n"
    f"- **Số lượng đặc trưng:** {len(FEATURES)} đặc trưng.")

lr_model = joblib.load('../models/final_logistic_regression.joblib')
rf_models = joblib.load('../models/final_random_forest.joblib')
xgb_models = joblib.load('../models/final_xgboost.joblib')

rf_model = rf_models[0] if isinstance(rf_models, list) else rf_models
xgb_model = xgb_models[0] if isinstance(xgb_models, list) else xgb_models"""))

    # Cell 3: Chuẩn bị mẫu kiểm thử & Mẫu nền
    cells.append(nbf.v4.new_markdown_cell("""## 2. Chuẩn bị tập dữ liệu giải thích & Mẫu nền (Background Dataset)

Để tính toán giá trị SHAP chuẩn xác:
- **Tập kiểm thử (Test sample):** Lấy mẫu ngẫu nhiên 2.000 khách hàng tại snapshot test 2011-09-09.
- **Mẫu nền tảng (Background data):** Lấy 100 mẫu đại diện từ dữ liệu trước đó để làm điểm tham chiếu kỳ vọng."""))

    cells.append(nbf.v4.new_code_cell("""df_monthly = pd.read_csv('../data/processed/features_monthly.csv')
test_data = df_monthly[df_monthly['snapshot_date'] == '2011-09-09']

SEED = 42
sample_test = test_data.sample(min(2000, len(test_data)), random_state=SEED)
X_test_sample = sample_test[FEATURES].reset_index(drop=True)
y_test_sample = sample_test['churn'].reset_index(drop=True)
background = df_monthly[df_monthly['snapshot_date'] < '2011-06-10'][FEATURES].sample(100, random_state=SEED)

say(f"Số lượng mẫu kiểm thử dùng để giải thích SHAP: **{vn(len(X_test_sample))} khách hàng**.")"""))

    # Cell 4: Tính giá trị SHAP
    cells.append(nbf.v4.new_markdown_cell("""## 3. Tính toán Giá trị SHAP (SHAP Values)

Sử dụng:
- `shap.LinearExplainer` cho Logistic Regression.
- `shap.TreeExplainer` cho Random Forest và XGBoost."""))

    cells.append(nbf.v4.new_code_cell("""# 1. LinearExplainer cho Logistic Regression
scaler = lr_model.named_steps['scaler']
clf = lr_model.named_steps['clf']
Z_sample = pd.DataFrame(scaler.transform(X_test_sample), columns=FEATURES)
Z_bg = pd.DataFrame(scaler.transform(background), columns=FEATURES)
explainer_lr = shap.LinearExplainer(clf, Z_bg)
shap_values_lr = explainer_lr.shap_values(Z_sample)

# 2. TreeExplainer cho XGBoost
explainer_xgb = shap.TreeExplainer(xgb_model)
shap_values_xgb = explainer_xgb.shap_values(X_test_sample)

# 3. TreeExplainer cho Random Forest
explainer_rf = shap.TreeExplainer(rf_model)
shap_values_rf = explainer_rf.shap_values(X_test_sample)
if isinstance(shap_values_rf, list):
    shap_values_rf = shap_values_rf[1]
elif shap_values_rf.ndim == 3:
    shap_values_rf = shap_values_rf[:, :, 1]

say("Đã hoàn tất tính toán giá trị SHAP cho toàn bộ 3 mô hình.")"""))

    # Cell 5: Tầm quan trọng đặc trưng toàn cục
    cells.append(nbf.v4.new_markdown_cell("""## 4. Tầm quan trọng Đặc trưng Toàn cục (Global Feature Importance)

Mức độ quan trọng được đo lường bằng trung bình giá trị tuyệt đối $mean(|SHAP|)$ trên không gian log-odds."""))

    cells.append(nbf.v4.new_code_cell("""shap_imp = pd.read_csv('../reports/tables/g6_shap_importance.csv', index_col=0)
show_table(shap_imp.reset_index().rename(columns={"index": "Đặc trưng"}), caption="Bảng xếp hạng tầm quan trọng đặc trưng trung bình theo giá trị SHAP")

# Biểu đồ so sánh Bar Plot giữa 3 mô hình
top_10 = shap_imp.head(10)[["Logistic Regression", "Random Forest", "XGBoost"]].iloc[::-1]
ax = top_10.plot.barh(figsize=(10, 6), color=[viz.BLUE, viz.GREEN, viz.RED])
ax.set_xlabel("mean |SHAP value| (đóng góp vào log-odds)")
ax.set_title("So sánh mức độ ảnh hưởng của 10 đặc trưng hàng đầu giữa các mô hình")
plt.legend(loc="lower right")
save_fig("g6_shap_bar")"""))

    # Cell 6: Beeswarm Summary Plot
    cells.append(nbf.v4.new_markdown_cell("""## 5. Chiều hướng tác động của đặc trưng (Beeswarm Plot - XGBoost)

Biểu đồ Beeswarm thể hiện rõ nét:
- Mỗi điểm là 1 khách hàng.
- **Màu sắc:** Đỏ (giá trị đặc trưng cao), Xanh (giá trị đặc trưng thấp).
- **Vị trí trục hoành:** Nằm bên phải trục 0 làm tăng rủi ro rời bỏ (tăng log-odds), nằm bên trái làm giảm rủi ro rời bỏ."""))

    cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(10, 6.5))
shap.summary_plot(shap_values_xgb, X_test_sample, show=False, max_display=12)
plt.title("Biểu đồ Beeswarm SHAP - Mô hình XGBoost (Snapshot 2011-09-09)", fontsize=12, fontweight="bold", pad=15)
save_fig("g6_shap_summary_xgb")"""))

    # Cell 7: Dependence Plot Recency
    cells.append(nbf.v4.new_markdown_cell("""## 6. Khảo sát chuyên sâu đặc trưng then chốt: Recency & Tương quan

Phân tích quan hệ phi tuyến giữa số ngày không mua hàng (`Recency`) và mức độ rủi ro rời bỏ."""))

    cells.append(nbf.v4.new_code_cell("""corr_df = pd.read_csv('../reports/tables/g6_feature_corr.csv', index_col=0)
say("### Tương quan Spearman với Recency (Đo lường mức độ dư thừa thông tin)")
show_table(corr_df.reset_index().rename(columns={"index": "Đặc trưng"}).head(8), caption="Top 8 đặc trưng có tương quan cao nhất với Recency")

plt.figure(figsize=(8, 5))
j_rec = FEATURES.index("Recency")
plt.scatter(X_test_sample["Recency"], shap_values_xgb[:, j_rec], s=12, alpha=0.55, color=viz.BLUE)
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(90, color=viz.RED, linestyle=":", label="Ngưỡng 90 ngày (Cửa sổ churn)")
plt.xlabel("Recency (Số ngày kể từ lần mua gần nhất)")
plt.ylabel("Giá trị SHAP (Đóng góp vào log-odds rời bỏ)")
plt.title("Đường phụ thuộc phi tuyến của Recency đối với rủi ro Churn (XGBoost)")
plt.legend()
save_fig("g6_dep_recency")"""))

    # Cell 8: Waterfall Plot từng khách hàng
    cells.append(nbf.v4.new_markdown_cell("""## 7. Giải thích cục bộ từng trường hợp khách hàng (Case Studies - Waterfall Plot)

Để hỗ trợ nhân viên kinh doanh / CRM hiểu lý do cụ thể tại sao một khách hàng bị mô hình cảnh báo rủi ro."""))

    cells.append(nbf.v4.new_code_cell("""probs = xgb_model.predict_proba(X_test_sample)[:, 1]
high_idx = int(np.argmax(probs))
low_idx = int(np.argmin(probs))

base_val = explainer_xgb.expected_value
if not np.isscalar(base_val):
    base_val = base_val[1] if len(base_val) > 1 else base_val[0]

exp_obj = shap.Explanation(
    values=shap_values_xgb,
    base_values=base_val,
    data=X_test_sample.values,
    feature_names=FEATURES
)

# Trường hợp 1: Nguy cơ rời bỏ cao
plt.figure(figsize=(9, 4.5))
shap.plots.waterfall(exp_obj[high_idx], show=False)
plt.title(f"Trường hợp 1: Khách hàng rủi ro rất cao (Xác suất churn: {probs[high_idx]*100:.1f}%)", fontweight="bold", pad=20)
save_fig("g6_waterfall_high_risk")

# Trường hợp 2: Khách hàng trung thành
plt.figure(figsize=(9, 4.5))
shap.plots.waterfall(exp_obj[low_idx], show=False)
plt.title(f"Trường hợp 2: Khách hàng trung thành (Xác suất churn: {probs[low_idx]*100:.1f}%)", fontweight="bold", pad=20)
save_fig("g6_waterfall_low_risk")"""))

    # Cell 9: Hàm ý kinh doanh
    cells.append(nbf.v4.new_markdown_cell("""## 8. Hàm ý kinh doanh & Đề xuất chiến lược giữ chân khách hàng (Actionable Insights)

Dựa trên kết quả giải thích mô hình bằng SHAP:

1. **Quy tắc can thiệp sớm (Early Intervention Threshold):**
   - Từ biểu đồ Dependence plot của `Recency`, rủi ro churn bắt đầu tăng vọt khi `Recency > 45 - 60 ngày`, rất lâu trước khi chạm ngưỡng 90 ngày định nghĩa churn.
   - **Hành động đề xuất:** Doanh nghiệp cần triển khai kịch bản tự động gửi email/voucher cá nhân hóa ngay tại ngày thứ 45 kể từ giao dịch gần nhất, không nên chờ đến cận ngày 90.

2. **Chỉ số cảnh báo theo nhịp mua cá nhân (`RecencyToIntervalRatio`):**
   - Với những khách hàng thường xuyên mua hàng (chu kỳ ngắn), nếu `Recency / AvgInterPurchaseDays > 1.5` thì đã là dấu hiệu bất thường dù Recency tuyệt đối có thể chưa cao.

3. **Bảo vệ nhóm khách hàng chi tiêu lớn (`Monetary_90d`):**
   - Biến `ActiveDays_90d` và `Monetary_90d` đóng vai trò là "lực kéo giảm rủi ro" mạnh nhất. Khách hàng có doanh thu lịch sử cao nhưng số ngày hoạt động trong 90 ngày gần nhất giảm về 0 cần được xếp vào diện chăm sóc đặc biệt (VIP Retention)."""))

    nb.cells = cells
    return nb


def _md(text: str):
    return nbf.v4.new_markdown_cell(text)


def _code(text: str):
    return nbf.v4.new_code_cell(text)


def _new_nb() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 01 (EDA): giữ nguyên toàn bộ lời giải thích, chỉ thay phần code/số liệu cũ bằng
# pipeline chuẩn src/data_prep.py để mọi con số khớp với Giai đoạn 2-7.
# Các ô được xác định theo `id` nên chạy lại nhiều lần vẫn cho cùng kết quả (idempotent).
# ---------------------------------------------------------------------------------------
NB01_CODE = {
    "540c7ab1": r"""import sys; sys.path.insert(0, '..')   # cho phép import module trong thư mục src/ (nằm ngoài notebooks/)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep                        # viz: biểu đồ dùng chung; data_prep: làm sạch + gán nhãn chính thức
from src.viz import vn, say, show_table, save_fig     # vn: số kiểu Việt; say: in markdown; show_table/save_fig: hiển thị bảng / lưu hình
viz.setup()                                           # kiểu biểu đồ thống nhất cho toàn bộ dự án

# Đọc 2 sheet của file Excel gốc và nối lại (dùng cache _raw_cache.pkl nếu có để khỏi đọc Excel mất vài phút)
df = data_prep.load_raw()

df.head()  # xem 5 dòng đầu để chắc chắn dữ liệu đọc đúng cột/định dạng""",
    "01c29555": r"""# Làm sạch bằng ĐÚNG hàm chính thức của dự án (src/data_prep.py) để số liệu EDA khớp với các giai đoạn sau.
# Hàm trả về: purchases = các dòng mua hợp lệ, cancelled = các dòng hóa đơn hủy (giữ riêng), report = nhật ký từng bước.
purchases, cancelled, cleaning_report = data_prep.clean_transactions(df)
df_valid = purchases.copy()   # bảng nền tảng cho mọi phân tích phía sau
say(f"Số dòng mua hợp lệ: **{vn(len(df_valid))}** của **{vn(df_valid['Customer ID'].nunique())}** khách hàng "
    f"(từ {df_valid['InvoiceDate'].min().date()} đến {df_valid['InvoiceDate'].max().date()}).")""",
    "6c590483": r"""# Nhật ký làm sạch: số dòng còn lại sau MỖI bước (cùng nội dung với reports/tables/g2_cleaning_report.csv)
log_df = cleaning_report.copy()
log_df["% còn lại so với gốc"] = (log_df["Số dòng còn lại"] / log_df["Số dòng còn lại"].iloc[0] * 100).round(2)
show_table(log_df, caption="Nhật ký làm sạch dữ liệu (từng bước)")""",
    "72577a46": None,   # chỉ thay tên ảnh + bỏ plt.show()
    "12111d92": r"""# Mỗi "lần mua" = một NGÀY có mua hàng (nhiều hóa đơn trong cùng ngày coi là 1 lần ghé mua).
# Cách tính này khớp với đặc trưng AvgInterPurchaseDays ở Giai đoạn 3.
purchase_days = (df_valid.assign(Ngay=df_valid['InvoiceDate'].dt.normalize())
                 .drop_duplicates(['Customer ID', 'Ngay'])
                 # Sắp theo khách rồi theo thời gian: bắt buộc để diff() tính đúng 2 lần mua LIỀN KỀ
                 .sort_values(['Customer ID', 'Ngay']))

# Khoảng cách ngày giữa 2 lần mua liên tiếp của CÙNG 1 khách (groupby giúp diff() không trừ chéo giữa các khách;
# lần mua đầu tiên của mỗi khách -> NaN)
purchase_days['days_since_last'] = purchase_days.groupby('Customer ID')['Ngay'].diff().dt.days
gaps = purchase_days['days_since_last'].dropna()   # bỏ NaN (lần mua đầu tiên của mỗi khách)

plt.figure(figsize=(8, 5))
plt.hist(gaps, bins=60, range=(0, 200))  # chỉ vẽ 0-200 ngày để thấy rõ phần thân phân phối
plt.axvline(90, color=viz.RED, ls='--', label='Ngưỡng 90 ngày')
plt.xlabel("Số ngày giữa 2 lần mua liên tiếp")
plt.ylabel("Số lần xảy ra")
plt.title("Phân phối khoảng cách giữa các lần mua")
plt.legend()
save_fig("khoang_cach_giua_cac_lan_mua")

print(gaps.describe())
# Các phân vị này là căn cứ chọn ngưỡng churn: ngưỡng nên nằm trên phần lớn nhịp mua bình thường
print("Phân vị 75%:", gaps.quantile(0.75))
print("Phân vị 90%:", gaps.quantile(0.90))
print("Phân vị 95%:", gaps.quantile(0.95))
print(f"Tỷ lệ khoảng cách <= 90 ngày: {(gaps <= 90).mean() * 100:.1f}%")""",
    "c1e3b6c8": None,
    "1fbac242": r"""# Phân tích độ nhạy theo ĐÚNG phương pháp ngày chốt (snapshot) của Giai đoạn 2:
# với mỗi ngưỡng t, chọn ngày chốt = ngày cuối dữ liệu - t ngày để còn đủ t ngày quan sát phía sau;
# churn = 1 nếu khách (đã mua trước ngày chốt) KHÔNG mua lại trong t ngày đó.
end_date = df_valid['InvoiceDate'].max()
thresholds = [30, 60, 90, 120, 150, 180]
results = []
for t in thresholds:
    snap = (end_date - pd.Timedelta(days=t)).normalize()
    lab, _, _ = data_prep.build_snapshot(purchases, cancelled, snap, window_days=t)
    results.append({
        "Ngưỡng (ngày)": t,
        "Ngày chốt": snap.strftime('%Y-%m-%d'),
        "Tổng số khách": len(lab),
        "Số khách churn": int(lab['churn'].sum()),
        "Tỷ lệ churn (%)": round(lab['churn'].mean() * 100, 1),
    })

sensitivity_df = pd.DataFrame(results)
print(sensitivity_df.to_string(index=False))

plt.figure(figsize=(8, 5))
plt.plot(sensitivity_df["Ngưỡng (ngày)"], sensitivity_df["Tỷ lệ churn (%)"], marker='o', color=viz.BLUE)
plt.axvline(90, color=viz.RED, ls='--', label='Ngưỡng đã chọn: 90 ngày')
plt.xlabel("Ngưỡng churn (ngày)")
plt.ylabel("Tỷ lệ churn (%)")
plt.title("Phân tích độ nhạy: tỷ lệ churn theo ngưỡng")
plt.legend()
save_fig("phan_tich_do_nhay")""",
    "7fa6e35d": "REMOVE",
    "69968b76": "REMOVE",
    "53385caa": None,
    "69478177": None,
    "b5eacab7": None,
    "fedec11f": None,
    "ca371e7b": None,
}
NB01_REMOVE_MD = {"d259ac3c", "e98aa1a2", "4307fce8"}
# Ô markdown cần thay nội dung để khớp 100% số liệu pipeline chính thức src/data_prep.py
NB01_MD: dict = {
    "111ce723": """## Bước 2 — Làm sạch dữ liệu hợp lệ (theo đúng quy trình `src/data_prep.py`)

**Tại sao phải lọc theo quy trình chuẩn?**
- **Dòng thiếu `Customer ID`** (243.007 dòng): không biết giao dịch của khách nào nên không thể gắn vào lịch sử mua hàng cá nhân.
- **Dòng trùng lặp hoàn toàn** (26.479 dòng): lỗi ghi nhận trùng, nếu giữ sẽ làm phồng số lượng và doanh thu.
- **Hóa đơn hủy (mã `Invoice` bắt đầu bằng chữ `C`)** (18.390 dòng): tách riêng ra bảng `cancelled` (không xóa bỏ hoàn toàn vì sẽ dùng tính `CancelRate` ở Giai đoạn 3), không tính vào giao dịch mua.
- **Dòng có `Quantity <= 0` hoặc `Price <= 0`** (70 dòng) và **mã phí không phải sản phẩm** (`POST`, `M` - Manual, `BANK CHARGES`, `ADJUST`... gồm 2.846 dòng): loại bỏ để không làm lệch giá trị đơn hàng.
- **Đánh dấu đơn mua bị hủy đối ứng** (`CancelledAt`): hỗ trợ loại trừ theo đúng mốc thời gian ở các bước snapshot sau.

Kết quả sau bước này là bảng `df_valid` gồm **776.579 dòng giao dịch mua hợp lệ** của **5.852 khách hàng** — nền tảng đồng nhất cho toàn bộ dự án.""",

    "6fe0b133": """**Kết quả:** phân phối lệch phải mạnh — trên 1.600 khách chỉ mua 1 lần, trung vị là **3 lần mua** (trung bình **6,25 lần**), một nhóm nhỏ khách trung thành mua trên 20–30 lần.

**Ý nghĩa:** đa số khách hàng chỉ mua vài lần rồi ngưng, trong khi một nhóm nhỏ mua lặp lại rất nhiều lần. Vì phân phối lệch phải mạnh, cần ưu tiên dùng **trung vị (median) và các phân vị (percentile)** thay vì chỉ nhìn trung bình cộng.""",

    "7391250c": """## Bước 4 — Biểu đồ 2: Phân phối khoảng cách giữa 2 lần mua liên tiếp

**Mục đích:** đây là bước **quan trọng nhất để chọn ngưỡng churn**. Nếu khách hàng có mua lặp lại thường cách nhau khoảng **32 ngày (trung vị)** giữa hai ngày ghé mua, thì khi họ im lặng quá 90 ngày là dấu hiệu bất thường. Ta cần xem phân phối thực tế của khoảng cách này để chọn một ngưỡng "đủ dài so với nhịp mua bình thường", tránh gắn nhãn churn nhầm cho khách chỉ đơn giản mua thưa.

Ta tính khoảng cách giữa các ngày mua hàng liên tiếp **của cùng một khách** và xem các phân vị 75%, 90%, 95%.""",

    "8d890ecb": """**Kết quả thực tế thu được:** khi thử các ngưỡng từ 30 đến 180 ngày (với ngày chốt lùi tương ứng `end_date - t` để luôn quan sát đủ `t` ngày thực tế phía sau và tránh hiện tượng *right-censoring*), tỷ lệ churn giảm dần từ **73,7%** (30 ngày) xuống **48,1%** (180 ngày); tại **90 ngày đạt 56,5%** (cửa sổ lệch 1 ngày so với mốc chuẩn `2011-09-09` ở Giai đoạn 2 có tỷ lệ **56,6%**).

**Ý nghĩa:** ở mốc 30–60 ngày, đường cong giảm rất dốc (nhiều khách mua thưa bị gán nhầm là rời bỏ); từ **90 ngày trở đi**, độ dốc bắt đầu thoải và ổn định dần, đồng thời giữ được quy mô mẫu lớn (**5.245–5.248 khách hàng**).""",

    "47b81ee6": """## Kết luận EDA

- **Phân phối số lần mua**: lệch phải mạnh, phần lớn khách hàng chỉ mua 1–3 lần (trung vị = 3 hóa đơn, trung bình = 6,25 hóa đơn), một nhóm nhỏ khách trung thành mua trên 20 lần. Đặc trưng `Frequency` dự kiến có ảnh hưởng lớn đến khả năng dự báo churn.

- **Phân phối khoảng cách giữa các lần mua**: trung vị **32 ngày**, trung bình **59,3 ngày** (lệch phải do đuôi dài). Phân vị 75% = **70 ngày**, 90% = **148 ngày**, 95% = **221 ngày**.
  → Ngưỡng churn **90 ngày** bao phủ **80,6%** các khoảng cách mua lặp lại bình thường (nằm giữa phân vị 75% và 90%) — đủ dài để khách có nhịp mua bình thường kịp quay lại, đồng thời gắn cờ đúng nhóm im lặng bất thường.

- **Số giao dịch theo tháng**: tăng vọt vào tháng 9–11 hàng năm (mùa mua sắm cuối năm). Tháng 12/2011 thấp bất thường do dữ liệu chỉ có đến ngày `09/12/2011`, không phải lỗi dữ liệu.
  → Lưu ý khi chọn snapshot date ở Giai đoạn 2 và 4: cần chừa đủ 90 ngày dữ liệu tương lai, do đó ngày chốt của tập Test được chọn tại **`2011-09-09`**.

- **Phân tích độ nhạy theo ngưỡng churn**: tỷ lệ churn giảm dần khi ngưỡng tăng (**73,7%** ở 30 ngày → **48,1%** ở 180 ngày; **56,5%–56,6%** ở 90 ngày). Tại mốc 90 ngày, đường cong bắt đầu thoải dần và nhãn có độ cân bằng tốt cho bài toán phân lớp nhị phân.

**Kết luận cuối**: chọn ngưỡng **churn = 90 ngày** làm mốc chính thức cho toàn bộ đề tài, dựa trên 2 căn cứ thực nghiệm: (1) bao phủ **80,6%** khoảng cách mua lại bình thường, và (2) nằm tại điểm gãy ổn định trên đường cong độ nhạy.""",

    "26686e23": """## Bước 11 — Top 10 sản phẩm theo doanh thu

**Mục đích:** xác định các mặt hàng chủ lực đóng góp doanh thu cao nhất. Nhờ Bước 2 đã lọc bỏ các mã điều chỉnh kế toán và phí vận chuyển (`Manual`, `POSTAGE`, `BANK CHARGES`...), bảng xếp hạng dưới đây phản ánh chính xác 10 sản phẩm thực tế bán chạy nhất.""",

    "1f1e9ced": """## Nhận xét tổng hợp sau EDA

**1. Chất lượng dữ liệu**
Dữ liệu gốc gồm **1.067.371 dòng** giao dịch (5.942 mã khách hàng). Sau quy trình làm sạch chuẩn (loại thiếu `Customer ID`, xóa dòng trùng lặp, tách riêng **18.390 dòng** hóa đơn hủy, loại giá trị `<= 0` và mã phí không phải sản phẩm), còn lại **776.579 dòng giao dịch mua hợp lệ** của **5.852 khách hàng**.

**2. Hành vi mua hàng theo thời gian**
Doanh thu và số giao dịch tăng rõ rệt vào giai đoạn tháng 9–11 hàng năm, phù hợp với mùa mua sắm lễ hội cuối năm tại Anh/Châu Âu. Tháng 12/2011 thấp do dữ liệu kết thúc vào ngày `09/12/2011`.

**3. Đặc điểm khách hàng (RFM)**
- `Recency` có phân phối hai đỉnh (bimodal): phần lớn khách tập trung ở vùng mới mua gần đây (0–50 ngày), và một cụm phụ ở khoảng 370–420 ngày (nhóm khách mua theo mùa lễ năm trước rồi không quay lại).
- `Frequency` và `Monetary` đều lệch phải rất mạnh: trung vị số lần mua là **3 lần** (trung vị chi tiêu **655,2 £**), trong khi trung bình là **6,25 lần** (trung bình chi tiêu **2.961,7 £**) do một số khách mua sỉ chi tiêu rất lớn.

**4. Thị trường và sản phẩm**
Doanh thu tập trung chủ yếu ở **United Kingdom** (~14,37 triệu £, gấp hơn 24 lần thị trường thứ hai là EIRE ~0,59 triệu £). Hai mặt hàng dẫn đầu doanh thu là `REGENCY CAKESTAND 3 TIER` (277.656 £) và `WHITE HANGING HEART T-LIGHT HOLDER` (247.048 £).

**5. Căn cứ chọn ngưỡng churn 90 ngày**
Khoảng cách giữa các ngày mua có trung vị **32 ngày**, phân vị 75%/90%/95% lần lượt là **70 / 148 / 221 ngày**. Ngưỡng **90 ngày** bao phủ **80,6%** hành vi mua lặp lại và cho tỷ lệ nhãn cân bằng (~56,6% churn tại snapshot `2011-09-09`), làm căn cứ chính thức cho Giai đoạn 2.""",

    "987fc3df": """---
## ➡️ Chuyển sang Notebook 02 — những gì được mang sang

Notebook 01 và Notebook 02 dùng chung module chuẩn `src/data_prep.py`, đảm bảo mọi con số hoàn toàn khớp nhau:

| Phát hiện & quy tắc ở Notebook 01 | Áp dụng chính thức ở Notebook 02 |
|---|---|
| Làm sạch 1.067.371 dòng gốc → **776.579 dòng mua hợp lệ** (5.852 khách) + **18.390 dòng hủy** | Gọi cùng hàm `data_prep.clean_transactions(raw)` |
| Khoảng cách mua: trung vị **32 ngày**, P75 = **70 ngày**, P90 = **148 ngày** (**80,6% ≤ 90 ngày**) | **Cửa sổ quan sát nhãn = 90 ngày** (`CHURN_WINDOW_DAYS = 90`) |
| Dữ liệu kết thúc ngày `2011-12-09` (cần lùi ≥ 90 ngày để tránh *right-censoring*) | **Snapshot date đại diện (tập Test) = `2011-09-09`** (5.245 khách, 56,6% churn) |
| Hóa đơn hủy (`C...`) và đơn mua bị hủy đối ứng (`CancelledAt`) | Tách riêng để chống rò rỉ dữ liệu tương lai và tính đặc trưng `CancelRate` ở Giai đoạn 3 |"""
}

_FIG_RENAMES = {
    'save_fig("Phân phối số lần mua trên mỗi khách hàng")': 'save_fig("phan_phoi_so_lan_mua")',
    'save_fig("Số giao dịch theo tháng")': 'save_fig("giao_dich_theo_thang")',
}


def patch_notebook_01() -> nbf.NotebookNode:
    nb = nbf.read(NOTEBOOKS_DIR / "01_eda.ipynb", as_version=4)
    out = []
    for cell in nb.cells:
        cid = cell.get("id")
        if cell.cell_type == "markdown":
            if cid in NB01_REMOVE_MD:
                continue
            if cid in NB01_MD:
                cell.source = NB01_MD[cid]
        else:
            new = NB01_CODE.get(cid, None)
            if new == "REMOVE":
                continue
            if isinstance(new, str):
                cell.source = new
            else:
                src = cell.source
                for old, rep in _FIG_RENAMES.items():
                    src = src.replace(old, rep)
                # save_fig của src/viz đã tự hiển thị hình, bỏ plt.show() để không vẽ lặp
                src = "\n".join(l for l in src.splitlines() if l.strip() != "plt.show()")
                cell.source = src
            cell.outputs = []
            cell.execution_count = None
        out.append(cell)
    nb.cells = out
    return nb


# ---------------------------------------------------------------------------------------
# Notebook 02 (Làm sạch & gán nhãn): sinh mới, dùng src/data_prep.py
# ---------------------------------------------------------------------------------------
def make_notebook_02() -> nbf.NotebookNode:
    nb = _new_nb()
    c = []

    c.append(_md("""> ## ⬅️ Kế thừa từ Notebook 01 (EDA)
> Notebook này **áp dụng các quyết định** đã được chứng minh ở notebook 01, không đưa ra con số mới:
> - **Ngưỡng churn 90 ngày** — chọn dựa trên khoảng cách giữa 2 lần mua (≈ 80,6% khoảng cách ≤ 90 ngày, ngưỡng nằm giữa phân vị 75% và 90%) và phân tích độ nhạy.
> - **Snapshot date ≤ 2011-09-09** — vì dữ liệu kết thúc 09/12/2011, cần chừa đủ 90 ngày tương lai.
> - **Cách làm sạch** — dùng đúng hàm `data_prep.clean_transactions` (loại thiếu `Customer ID`, trùng lặp, mã phí, tách hóa đơn hủy) mà notebook 01 đã dùng.
> - **Tránh right-censoring** — gán nhãn bằng mốc chốt lùi về trước thay vì dùng ngày cuối dữ liệu.
>
> Notebook 01 chỉ để *khám phá và đưa ra quyết định*; notebook 02 là nơi *thực thi chính thức* các quyết định đó."""))

    c.append(_md("""# Notebook 02 — Làm sạch & gán nhãn churn (Giai đoạn 2)

## Mục tiêu của notebook
Dữ liệu giao dịch **không có sẵn cột "khách này đã rời bỏ hay chưa"**. Notebook này tạo ra cột đó (gọi là **nhãn / label**) để mô hình học máy có đáp án mà học. Kết quả là file `customer_labels.csv`: mỗi khách một dòng, kèm `churn = 1` (rời bỏ) hoặc `churn = 0` (còn quay lại).

**Ý tưởng chính — giả lập "đứng ở quá khứ nhìn về tương lai":**
1. Chọn một ngày chốt trong quá khứ (**snapshot date**).
2. Mọi thông tin tính **trước** ngày chốt là "những gì ta biết được lúc đó" (dùng để tạo đặc trưng ở notebook 03).
3. Nhìn tiếp **90 ngày sau** ngày chốt: khách có mua lại không? Có → `churn = 0`, không → `churn = 1`.

Làm như vậy mô hình học đúng nhiệm vụ thực tế: *từ hành vi đến hôm nay, dự đoán 90 ngày tới khách có rời đi không.*

> **Lưu ý quan trọng — vì sao notebook này chỉ chạy một ngày chốt (2011-09-09)?**
> Notebook 02 và 03 trình bày và kiểm tra công thức trên **một ngày chốt đại diện**, chính là ngày chốt của **tập Test**. Ở **Giai đoạn 4**, đúng công thức này (hàm `build_snapshot`) được chạy lại cho **3 ngày chốt độc lập**: Train `2010-09-09`, Validation `2011-03-09`, Test `2011-09-09`. Mỗi tập tự tính nhãn `churn` từ 90 ngày **ngay sau ngày chốt của chính nó**, nên nhãn của Train và Validation **không** lấy từ ngày chốt của Test.

**Đầu ra:** `data/processed/customer_labels.csv`, `cancelled_invoices.csv`, `transactions_before_snapshot.csv` và các bảng `reports/tables/g2_*.csv`.

---
## Bước 1 — Làm sạch dữ liệu
Notebook 01 chỉ để *khám phá*, notebook này là bước làm sạch **chính thức, có kiểm soát** cho pipeline mô hình. Toàn bộ logic nằm trong `src/data_prep.py` để các notebook sau dùng lại mà không sao chép code. Các quy tắc:

- **Dòng thiếu `Customer ID`**: không biết của khách nào nên không gán nhãn được.
- **Dòng trùng lặp hoàn toàn**: lỗi nhập trùng, làm sai số lần mua và doanh thu.
- **Dòng `Quantity <= 0` hoặc `Price <= 0`**: giá trị bất thường (điều chỉnh kế toán, lỗi nhập), không phản ánh một lần mua thật.
- **Mã không phải sản phẩm** (`POST`, `M`, `BANK CHARGES`, ...): phí vận chuyển, phí ngân hàng, điều chỉnh kế toán.
- **Hóa đơn hủy (bắt đầu bằng "C")**: **tách riêng, không xóa hẳn**, vì số lần hủy đơn là một đặc trưng hữu ích (`CancelRate`) ở Giai đoạn 3.
- **Ghép cặp mua – hủy**: dòng mua đã bị hủy toàn bộ (cùng khách, mã hàng, số lượng) được đánh dấu ngày hủy `CancelledAt`. Dòng mua đó chỉ bị loại khỏi quá khứ nếu **bị hủy trước ngày chốt** — nhờ vậy không dùng thông tin tương lai."""))

    c.append(_code(r"""import sys; sys.path.insert(0, '..')   # cho phép import module trong thư mục src/ (nằm ngoài notebooks/)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import viz, data_prep, splits
from src.viz import vn, say, show_table, save_fig
viz.setup()

TABLES = data_prep.ROOT / 'reports' / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)

raw = data_prep.load_raw()   # 2 sheet Excel gộp lại (dùng cache nếu có)
purchases, cancelled, report = data_prep.clean_transactions(raw)

show_table(report, caption='Nhật ký làm sạch dữ liệu (từng bước)')
report.to_csv(TABLES / 'g2_cleaning_report.csv', index=False, encoding='utf-8-sig')

# Biểu đồ số dòng còn lại sau mỗi bước
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(report['Bước'][::-1], report['Số dòng còn lại'][::-1], color=viz.BLUE)
for y, v in enumerate(report['Số dòng còn lại'][::-1]):
    ax.text(v, y, ' ' + vn(v), va='center', fontsize=9)
ax.set_xlabel('Số dòng còn lại')
ax.set_title('Số dòng dữ liệu sau từng bước làm sạch')
viz.thousands(ax, 'x')
save_fig('lam_sach_du_lieu')

say(f"Khoảng thời gian: **{purchases['InvoiceDate'].min().date()} → {purchases['InvoiceDate'].max().date()}** · "
    f"**{vn(purchases['Customer ID'].nunique())}** khách hàng · **{vn(len(cancelled))}** dòng hóa đơn hủy (lưu riêng).")"""))

    c.append(_md("""## Bước 2 — Chọn Snapshot Date

**Snapshot date là gì?** Là ngày "chốt" — ta giả lập đứng tại ngày đó nhìn lại lịch sử để tính đặc trưng, rồi nhìn về phía trước 90 ngày để gán nhãn.

**Tại sao không dùng ngày cuối của dữ liệu làm mốc?** Vì khi đó phía sau không còn dữ liệu để biết khách có quay lại hay không. Khách mua gần ngày cuối sẽ bị gán nhầm là churn (đây chính là vấn đề *right-censoring* đã nhắc ở notebook 01). Muốn nhãn đúng, **phải còn đủ 90 ngày dữ liệu thật sau mốc chốt**.

**Ràng buộc đã biết từ EDA:** dữ liệu kết thúc 2011-12-09 → snapshot phải `<= 2011-09-09` để còn đủ 90 ngày tương lai."""))

    c.append(_code(r"""snapshot = data_prep.SNAPSHOT_DATE          # 2011-09-09: ngày chốt đại diện, cũng là ngày chốt của tập Test
window = data_prep.CHURN_WINDOW_DAYS        # 90 ngày, khớp với ngưỡng churn đã chọn ở EDA

date_max = purchases['InvoiceDate'].max()
days_remaining = (date_max - snapshot).days   # số ngày dữ liệu còn lại sau mốc chốt
# Kiểm tra bắt buộc: nếu không đủ 90 ngày thì nhãn churn sẽ sai
assert days_remaining >= window, 'Không đủ cửa sổ 90 ngày sau ngày chốt'
say(f"- Ngày kết thúc dữ liệu: **{date_max.date()}**\n"
    f"- Snapshot date: **{snapshot.date()}**\n"
    f"- Số ngày còn lại sau ngày chốt: **{days_remaining}** ngày ≥ {window} ✓")"""))

    c.append(_md("""## Bước 3 — Gán nhãn churn

Hàm `data_prep.build_snapshot` chia dữ liệu quanh ngày chốt rồi gán nhãn:
- **Quá khứ** (`InvoiceDate < snapshot`): dùng để tính đặc trưng ở Giai đoạn 3.
- **Tương lai** (`snapshot <= InvoiceDate < snapshot + 90 ngày`): **chỉ dùng để gán nhãn**, tuyệt đối không dùng làm đặc trưng.
- Chỉ xét khách hàng **đã có ít nhất một lần mua hợp lệ trước ngày chốt** (khách chưa từng mua thì chưa thể nói là "rời bỏ").
- Trong 90 ngày tiếp theo **không có giao dịch mua** → `churn = 1`; có mua lại → `churn = 0`.

**Nguyên tắc chống rò rỉ dữ liệu (data leakage):** nếu đặc trưng lẫn thông tin từ tương lai, mô hình sẽ "biết trước đáp án" và cho kết quả đẹp giả tạo nhưng thất bại khi dùng thực tế. Hàm có sẵn các `assert` kiểm tra điều này."""))

    c.append(_code(r"""# labels: [CustomerID, snapshot_date, churn]; before: giao dịch mua TRƯỚC ngày chốt; cancelled_before: hóa đơn hủy trước ngày chốt
labels, before, cancelled_before = data_prep.build_snapshot(purchases, cancelled, snapshot)

n_total = len(labels)
n_churn = int(labels['churn'].sum())
n_stay = n_total - n_churn
say(f"- Tổng khách hàng được gán nhãn: **{vn(n_total)}**\n"
    f"- Không churn (0): **{vn(n_stay)}** ({n_stay / n_total * 100:.1f}%)\n"
    f"- Churn (1): **{vn(n_churn)}** ({n_churn / n_total * 100:.1f}%)\n"
    f"- Giao dịch mua trước ngày chốt: **{vn(len(before))}** dòng · hóa đơn hủy trước ngày chốt: **{vn(len(cancelled_before))}** dòng")

fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(['Không churn (0)', 'Churn (1)'], [n_stay, n_churn], color=[viz.GREEN, viz.RED])
for b, v in zip(bars, [n_stay, n_churn]):
    ax.text(b.get_x() + b.get_width() / 2, v, f'{vn(v)}\n({v / n_total * 100:.1f}%)', ha='center', va='bottom')
ax.set_ylim(0, n_total * 0.75)
ax.set_ylabel('Số khách hàng')
ax.set_title(f'Phân bố nhãn churn (ngày chốt {snapshot.date()})')
save_fig('phan_bo_nhan_churn')

labels.head()"""))

    c.append(_md("""**Nhận xét về nhãn:** tỷ lệ khoảng 57% churn – 43% không churn là **khá cân bằng**, không bị lệch nặng như bài toán gian lận thẻ (99% – 1%). Vì vậy không cần các kỹ thuật sinh dữ liệu giả (SMOTE); ta vẫn dùng PR-AUC, Recall@Top-K, Lift@K ở Giai đoạn 5 vì bài toán thực tế quan tâm *xếp hạng* khách rủi ro cao nhất, không phải độ chính xác tại một ngưỡng.

## Bước 4 — Kiểm tra nhãn có hợp lý không

Trước khi dùng nhãn, ta kiểm tra bằng trực giác kinh doanh: khách **im lặng càng lâu** (Recency lớn) và **mua càng ít lần** (Frequency nhỏ) thì tỷ lệ churn phải càng cao. Nếu biểu đồ đi ngược lại, nhãn hoặc cách chia dữ liệu đang có lỗi."""))

    c.append(_code(r"""# Recency/Frequency chỉ tính từ giao dịch TRƯỚC ngày chốt (không dùng tương lai)
rec = (snapshot - before.groupby('Customer ID')['InvoiceDate'].max()).dt.days.rename('Recency')
freq = before.groupby('Customer ID')['Invoice'].nunique().rename('Frequency')
chk = labels.set_index('CustomerID')[['churn']].join(rec).join(freq)

chk['Nhóm Recency'] = pd.cut(chk['Recency'], [-1, 30, 60, 90, 180, 365, np.inf],
                             labels=['0–30', '31–60', '61–90', '91–180', '181–365', '>365'])
chk['Nhóm Frequency'] = pd.cut(chk['Frequency'], [0, 1, 2, 5, 10, np.inf],
                               labels=['1', '2', '3–5', '6–10', '>10'])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col, title in [(axes[0], 'Nhóm Recency', 'Theo số ngày từ lần mua cuối (Recency)'),
                       (axes[1], 'Nhóm Frequency', 'Theo số lần mua (Frequency)')]:
    g = chk.groupby(col, observed=False)['churn'].agg(['mean', 'count'])
    ax.bar(g.index.astype(str), g['mean'] * 100, color=viz.BLUE)
    for i, (m, n) in enumerate(zip(g['mean'], g['count'])):
        ax.text(i, m * 100 + 1, f'{m * 100:.0f}%\n(n={vn(n)})', ha='center', fontsize=8)
    ax.set_ylim(0, 115); ax.set_ylabel('Tỷ lệ churn (%)'); ax.set_title(title)
save_fig('churn_theo_recency_frequency')"""))

    c.append(_md("""**Kết luận:** tỷ lệ churn **tăng rõ rệt theo Recency** và **giảm theo Frequency** — đúng như kỳ vọng, chứng tỏ nhãn phản ánh đúng hành vi rời bỏ.

## Bước 5 — Tỷ lệ churn qua nhiều ngày chốt

Cùng một công thức, nhưng ngày chốt khác nhau cho tỷ lệ churn khác nhau (do mùa vụ và quy mô khách hàng). Bảng này cũng là lý do ở Giai đoạn 4 ta phải chọn các ngày chốt **cách nhau ≥ 90 ngày** và dùng chỉ số ít phụ thuộc tỷ lệ lớp."""))

    c.append(_code(r"""rows = []
for s in pd.to_datetime(['2010-06-09', '2010-09-09', '2010-12-09', '2011-03-09', '2011-06-09', '2011-09-09']):
    lab, _, _ = data_prep.build_snapshot(purchases, cancelled, s)
    rows.append({'Ngày chốt': s.strftime('%Y-%m-%d'), 'Số khách': len(lab),
                 'Số khách churn': int(lab['churn'].sum()), 'Tỷ lệ churn (%)': round(lab['churn'].mean() * 100, 1)})
by_snap = pd.DataFrame(rows)
show_table(by_snap, caption='Tỷ lệ churn theo ngày chốt (cửa sổ 90 ngày)')
by_snap.to_csv(TABLES / 'g2_churn_by_snapshot.csv', index=False, encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(8, 4))
colors = [viz.RED if d == str(snapshot.date()) else viz.GRAY for d in by_snap['Ngày chốt']]
bars = ax.bar(by_snap['Ngày chốt'], by_snap['Tỷ lệ churn (%)'], color=colors)
for b, v in zip(bars, by_snap['Tỷ lệ churn (%)']):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f'{v:.1f}%', ha='center')
ax.set_ylim(0, 85); ax.set_ylabel('Tỷ lệ churn (%)')
ax.set_title('Tỷ lệ churn theo ngày chốt (cột đỏ = ngày chốt Test)')
plt.xticks(rotation=30)
save_fig('churn_theo_ngay_chot')"""))

    c.append(_md("""### Sơ đồ ngày chốt: quá khứ để tính đặc trưng, 90 ngày sau để gán nhãn

Biểu đồ dưới minh họa **3 ngày chốt của Giai đoạn 4** trên cùng trục thời gian. Với mỗi ngày chốt: phần xanh (quá khứ) tạo **đặc trưng**, phần cam (90 ngày sau) tạo **nhãn churn của chính tập đó**. Ba cửa sổ nhãn không chồng lên ngày chốt của tập sau → không rò rỉ dữ liệu giữa Train / Validation / Test."""))

    c.append(_code(r"""import matplotlib.dates as mdates

start = purchases['InvoiceDate'].min().normalize()
fig, ax = plt.subplots(figsize=(11, 3.6))
for i, (name, s) in enumerate(splits.SPLITS.items()):
    y = len(splits.SPLITS) - 1 - i
    ax.barh(y, (s - start).days, left=mdates.date2num(start), color=viz.BLUE, alpha=0.55, label='Quá khứ → đặc trưng' if i == 0 else None)
    ax.barh(y, window, left=mdates.date2num(s), color=viz.ORANGE, label=f'{window} ngày sau → nhãn churn' if i == 0 else None)
    ax.plot([mdates.date2num(s)] * 2, [y - 0.4, y + 0.4], color='black')
    ax.text(mdates.date2num(s), y + 0.45, f'{name}: {s.date()}', ha='center', fontsize=9)
ax.set_yticks([]); ax.xaxis_date()
ax.set_ylim(-0.6, len(splits.SPLITS) - 0.1)
ax.set_title('Ba ngày chốt (Train / Validation / Test): mỗi tập có cửa sổ nhãn riêng')
ax.legend(loc='lower left')
save_fig('so_do_ngay_chot')"""))

    c.append(_md("""## Bước 6 — Lưu output

**Tại sao lưu ra file?** Để notebook 03 (tạo đặc trưng) đọc trực tiếp mà không phải chạy lại toàn bộ bước làm sạch và gán nhãn. Ba file được lưu:
- `customer_labels.csv`: nhãn churn của từng khách (đáp án cho mô hình).
- `cancelled_invoices.csv`: hóa đơn hủy trước ngày chốt, dùng tạo đặc trưng ở Giai đoạn 3.
- `transactions_before_snapshot.csv`: giao dịch sạch **chỉ trước snapshot**, nguồn duy nhất để tính đặc trưng — đảm bảo không lẫn dữ liệu tương lai.

Cuối cùng lưu bảng tóm tắt `reports/tables/g2_labeling_summary.csv` để đưa vào báo cáo."""))

    c.append(_code(r"""P = data_prep.PROCESSED_DIR
P.mkdir(parents=True, exist_ok=True)

labels.to_csv(P / 'customer_labels.csv', index=False)                    # index=False: không ghi cột chỉ số dòng thừa
cancelled_before.to_csv(P / 'cancelled_invoices.csv', index=False)
before.to_csv(P / 'transactions_before_snapshot.csv', index=False)
for name, df_ in [('customer_labels.csv', labels), ('cancelled_invoices.csv', cancelled_before),
                  ('transactions_before_snapshot.csv', before)]:
    print(f'Đã lưu {name}: shape {df_.shape}')

summary = pd.DataFrame([
    ('Ngày chốt (snapshot)', str(snapshot.date())),
    ('Cửa sổ churn (ngày)', window),
    ('Số khách hàng được gán nhãn', vn(n_total)),
    ('Số khách churn = 1', vn(n_churn)),
    ('Số khách churn = 0', vn(n_stay)),
    ('Tỷ lệ churn (%)', vn(n_churn / n_total * 100, 1)),
    ('Số dòng giao dịch trước ngày chốt', vn(len(before))),
    ('Số dòng hóa đơn hủy trước ngày chốt', vn(len(cancelled_before))),
], columns=['Chỉ số', 'Giá trị'])
summary.to_csv(TABLES / 'g2_labeling_summary.csv', index=False, encoding='utf-8-sig')
show_table(summary, caption='Tóm tắt gán nhãn (ngày chốt 2011-09-09)')"""))

    c.append(_md("""## Kết luận Giai đoạn 2

| Hạng mục | Kết quả |
|---|---|
| Làm sạch | 1.067.371 dòng gốc → **776.579 dòng mua hợp lệ** của **5.852 khách** (hóa đơn hủy tách riêng) |
| Ngày chốt đại diện (= ngày chốt Test) | **2011-09-09**, cửa sổ nhãn 90 ngày đến 2011-12-08 |
| Khách được gán nhãn | **5.245** (churn **2.970 = 56,6%**, không churn 2.275 = 43,4%) |
| Kiểm tra nhãn | Churn tăng theo Recency, giảm theo Frequency → nhãn hợp lý |
| Chống rò rỉ | Đặc trưng chỉ dùng giao dịch trước ngày chốt; dòng mua chỉ bị loại nếu bị hủy trước ngày chốt |

**Bước tiếp theo:** Notebook 03 đọc 3 file vừa lưu để tính 21 đặc trưng; Notebook 04 chạy lại đúng công thức này cho 3 ngày chốt (Train / Validation / Test)."""))

    nb.cells = c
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
    print(f"-> Đã lưu và thực thi thành công: {path}")


def main(targets=None):
    """Chạy: python -m src.build_notebooks [01] [02] [05] [06]  (mặc định: cả 4)."""
    import sys
    targets = targets or sys.argv[1:] or ["01", "02", "05", "06"]
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    makers = {
        "01": (patch_notebook_01, "01_eda.ipynb"),
        "02": (make_notebook_02, "02_labeling.ipynb"),
        "05": (make_notebook_05, "05_modeling.ipynb"),
        "06": (make_notebook_06, "06_shap.ipynb"),
    }
    for t in targets:
        make, name = makers[t]
        print(f"Đang tạo và thực thi notebooks/{name}...")
        _execute(make(), name)


if __name__ == "__main__":
    main()
