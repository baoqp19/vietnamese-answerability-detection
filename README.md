# Vietnamese Answerability NLP

Nghiên cứu khả năng phát hiện câu hỏi không đủ bằng chứng trả lời trong văn bản tiếng Việt bằng các phương pháp học máy.

Dataset: **UIT-ViQuAD 2.0**, gồm ba tập train, validation và test.

Đầu vào: câu hỏi (`question`) và ngữ cảnh (`context`). Nhãn `is_impossible`:

- `0`: Có thể trả lời dựa trên ngữ cảnh.
- `1`: Không đủ bằng chứng để trả lời.

## Mô hình demo hiện tại — cập nhật 13/12/2026

Đã công bố `evidence_logreg_v1`: TF-IDF + tương tác câu hỏi/ngữ cảnh + đặc
trưng bằng chứng bị chặn, huấn luyện trên 28.454 mẫu gốc và 8.068 mẫu bổ sung
(6.000 đoạn cắt có kiểm tra bằng chứng, 2.068 mẫu sự kiện kiểm soát).
Không dùng ví dụ người dùng hoặc test để fit. Ngưỡng 0,375 được chọn trong
phần holdout theo ngữ cảnh **bên trong train**.

| Validation | Mô hình cũ | Mô hình hiện tại |
|---|---:|---:|
| Accuracy | 62,14% | 63,82% |
| Macro-F1 | 56,15% | 59,03% |
| Recall thiếu bằng chứng | 41,34% | 48,66% |
| F1 thiếu bằng chứng | 39,93% | 45,02% |

Bộ kiểm soát nhân tạo: 557/558 đúng; regression đã quan sát: 14/16 đúng,
gồm cả ba ví dụ dân tộc của người dùng. Còn hai positive regression bị báo
thiếu bằng chứng; không xem bộ nhân tạo là điểm test độc lập. 98 kiểm thử đạt.
Chi tiết nhãn, giới hạn, điều kiện công bố và lệnh chạy:
[EVIDENCE_IMPROVEMENT.md](docs/EVIDENCE_IMPROVEMENT.md).
Kết quả tóm tắt được giữ tại
[latest_summary.json](results/metrics/improved/latest_summary.json).

```powershell
.\.venv\Scripts\python.exe -X utf8 -m streamlit run demo/app.py
# Tạo lượt cải tiến mới, chỉ từ train:
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_improved
# Chỉ công bố lượt đã qua mọi điều kiện nghiệm thu:
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_improved --publish-run results/metrics/improved/<UTC>
```

Demo mặc định dùng **Mô hình hiện tại**; baseline chỉ là đối chứng riêng.
Suite 21 cấu hình bên dưới là kết quả lịch sử. Chạy lại suite cũ không tự
ghi đè model cải tiến; `--publish-legacy` dành cho chủ động khôi phục baseline.

## Cấu trúc thư mục

```text
data/          Dữ liệu gốc, trung gian và đã xử lý
notebooks/     Notebook cho các giai đoạn nghiên cứu
src/           Mã nguồn
models/        Mô hình
results/       Kết quả thực nghiệm
demo/          Ứng dụng Streamlit
scripts/       Tiện ích môi trường
docs/          Tài liệu
```

Tài liệu yêu cầu dự án: [PRD](docs/PRD.md).

Báo cáo tổng hợp, diễn giải đối chứng và giới hạn nghiệm thu:
[REPORT.md](docs/REPORT.md). Hướng dẫn tái lập và khôi phục môi trường:
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

Phân tích dữ liệu: [Báo cáo EDA](docs/EDA.md) và [notebook](notebooks/01_EDA.ipynb).

Làm sạch dữ liệu: [Data Cleaning](docs/DATA_CLEANING.md) và [notebook](notebooks/02_Data_Cleaning.ipynb).

Tiền xử lý tiếng Việt: [NLP Preprocessing](docs/NLP_PREPROCESSING.md) và
[notebook](notebooks/03_NLP_Preprocessing.ipynb).

## Chạy tiền xử lý tiếng Việt

Tạo môi trường và cài dependencies (Python 3.11/3.12):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
.\.venv\Scripts\python.exe -m scripts.run_preprocessing --variants raw normalized lowercase segmented segmented_lowercase
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Đầu vào là ba file `data/processed/*.parquet`. Mỗi cấu hình được lưu riêng
trong `data/interim/preprocessing/<variant>/`, gồm Parquet, bảng thống kê và
manifest. Văn bản gốc, thứ tự hàng và nhãn được giữ nguyên; hai cột mới là
`question_preprocessed` và `context_preprocessed`. Nếu không truyền `--variants`,
lệnh chỉ chạy `normalized` (NFC/khoảng trắng, giữ chữ hoa, không tách từ).

Nhãn test hiện tại vẫn cần xác minh; tiền xử lý không xác nhận lại nhãn.

## Baseline TF-IDF + Logistic Regression

Đã có luồng `processed → tiền xử lý → TF-IDF sparse → train → validation →
joblib → tải lại → dự đoán`. Chỉ fit trên train, không đọc tập test.

```powershell
# 1. Smoke test trên các tập con stratified của hai split gốc
.\.venv\Scripts\python.exe -m scripts.run_baseline --run-name tfidf_logreg_smoke --train-limit 1000 --validation-limit 300

# 2. Huấn luyện đầy đủ 28.454 train, đánh giá 3.814 validation
.\.venv\Scripts\python.exe -m scripts.run_baseline

# 3. Dự đoán bằng pipeline đã lưu, không huấn luyện lại
.\.venv\Scripts\python.exe -m scripts.predict --question "Thủ đô Việt Nam là gì?" --context "Hà Nội là thủ đô của Việt Nam."

# 4. Kiểm thử
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Pipeline: `models/tfidf_logreg/pipeline.joblib`. Báo cáo:
`results/metrics/tfidf_logreg/`; lỗi FP/FN:
`results/error_analysis/tfidf_logreg/`. Model được giữ cục bộ và có thể tạo lại
bằng lệnh train; mã nguồn và báo cáo baseline được quản lý trong Git.

Validation hiện tại: Accuracy **68,30%**, Macro-F1 **44,85%**, Recall lớp 1
**5,08%**. Baseline đang bỏ sót nhiều câu hỏi thiếu bằng chứng; chưa phù hợp để
sử dụng như một bộ kiểm tra đáng tin cậy. Đây là mốc tham chiếu cho thực nghiệm sau.

Chi tiết thiết kế, cấu hình, kết quả và giới hạn:
[BASELINE.md](docs/BASELINE.md). Notebook đã thực thi:
[04 — Đặc trưng](notebooks/04_Feature_Engineering.ipynb),
[05 — Huấn luyện](notebooks/05_Model_Training.ipynb),
[06 — Đánh giá](notebooks/06_Model_Evaluation.ipynb).

## So sánh mô hình, thực nghiệm và demo

Đã bổ sung Naive Bayes, Linear SVM, 21 cấu hình đối chứng và lựa chọn ngưỡng
trên validation. Chi tiết phương pháp, kết quả và giới hạn:
[EXPERIMENTS.md](docs/EXPERIMENTS.md).

```powershell
# Kiểm tra quy trình trên tập con, sau đó huấn luyện đầy đủ
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_experiments --smoke
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_experiments

# Dự đoán test; chỉ tính metrics khi có gold hợp lệ
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_test

# Tạo bảng đối chứng và phân tích lỗi theo nhóm từ kết quả full đã lưu
.\.venv\Scripts\python.exe -X utf8 -m scripts.analyze_results

# API/CLI mặc định chọn models/selected/pipeline.joblib khi có
.\.venv\Scripts\python.exe -X utf8 -m scripts.predict --question "Thủ đô Việt Nam là gì?" --context "Hà Nội là thủ đô của Việt Nam."

# Giao diện Streamlit
.\.venv\Scripts\python.exe -X utf8 -m streamlit run demo/app.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

Kết quả ở `results/metrics/experiments/`; mô hình chọn nằm trong
`models/selected/`. Smoke không thay mô hình chính, baseline cũ giữ riêng.

CLI đánh giá test tạo thư mục mới tại `results/metrics/final_test_runs/<UTC>/`
mỗi lần chạy; `final_test/` giữ báo cáo lịch sử. Có thể chỉ định một thư mục
mới bằng `--output-dir`. Báo cáo EDA nằm trong `results/metrics/eda/` và
`results/figures/eda/`; bảng phân tích bổ sung ở `results/metrics/analysis/`.
Ở suite lịch sử đã chạy đủ 21 cấu hình, mô hình chọn là **TF-IDF + đặc trưng quan hệ +
Logistic Regression**, ngưỡng 0,375; validation Macro-F1 **56,15%**, Recall
lớp 1 **41,34%**, F1 lớp 1 **39,93%**, Accuracy **62,14%**.
[Notebook 07](notebooks/07_Experiments.ipynb) kiểm chứng bảng so sánh và phân tích
lỗi; [notebook 08](notebooks/08_Demo.ipynb) minh họa dự đoán và cách mở demo.

Validation được dùng để chọn mô hình/ngưỡng nên chưa phải điểm độc lập.
Test hiện thiếu gold đã xác minh; `evaluation_status.json` ghi rõ trạng thái,
không báo điểm từ các nhãn False đồng loạt. Có thể cung cấp CSV gold theo
hướng dẫn trong tài liệu thực nghiệm để đánh giá sau khi chốt mô hình.
