# Baseline TF-IDF + Logistic Regression

## Phạm vi và kết quả bàn giao

Triển khai baseline đầu tiên theo FR-05, phần Logistic Regression của FR-06,
đánh giá validation của FR-08 và API dự đoán của FR-09. Chuỗi xử lý:

```text
data/processed/train.parquet       → fit toàn pipeline
data/processed/validation.parquet  → predict/transform, không fit

Pipeline
  features
    preprocessing: VietnameseTextPreprocessor
    tfidf: PairTfidfVectorizer (một vectorizer dùng chung)
  classifier: LogisticRegression

→ báo cáo validation → joblib → tải trong tiến trình mới → dự đoán văn bản gốc
```

Test không được đọc trong script huấn luyện này; nhãn test hiện tại vẫn chưa
được xác minh. Chưa triển khai Naive Bayes, SVM, BoW, char n-gram, đặc trưng quan
hệ hoặc ứng dụng Streamlit trong bước baseline này.

## 1. Đọc dữ liệu và giữ cách chia gốc

Nguồn duy nhất là `data/processed/train.parquet` và `validation.parquet`.
Giữ nguyên split; không gộp train/validation, không chia lại toàn bộ dataset.
Nhãn lấy từ `is_impossible` và đối chiếu cột `label` nếu có cả hai:

- `0 = answerable`: đủ thông tin trả lời trong context.
- `1 = unanswerable`: không đủ bằng chứng trả lời trong context.

Đầu vào mô hình chỉ có `question`, `context`. ID, title, answers,
plausible_answers, label và is_impossible không trở thành đặc trưng.
Đầu vào thiếu/rỗng hoặc sai kiểu bị từ chối rõ ràng; không tự xóa mẫu hay ép
giá trị thiếu thành chữ. Train phải có đủ hai lớp.

Smoke test chọn 1.000 train và 300 validation theo stratified sampling **bên
trong từng split**, seed 42. Giữ lại thứ tự nguồn sau khi lấy mẫu. Danh sách
vị trí hàng được lưu trong manifest. Chạy đầy đủ dùng tất cả 28.454 train và
3.814 validation, không lấy mẫu.

## 2. Tiền xử lý và TF-IDF dùng chung

Cấu hình mặc định là `normalized`: NFC và khoảng trắng; giữ chữ hoa, không tách
từ underthesea, không bỏ dấu và không loại stopword. Bước này nằm trong artifact,
áp dụng giống nhau cho train, validation và suy luận. Luôn nhận văn bản gốc,
không đưa các cột đã tách từ trở lại bộ tiền xử lý lần nữa.

Một `TfidfVectorizer` được fit trên **56.908 văn bản**: 28.454 câu hỏi theo sau
bởi 28.454 ngữ cảnh train. Ngữ cảnh lặp theo từng hàng được giữ nguyên khi tính
document frequency. Đây là 2N văn bản của train, không phải 2N mẫu phân loại.
Không ghép câu hỏi với context thành một chuỗi trước khi fit, nên bigram không
đi qua ranh giới hai trường.

Với cùng từ vựng V và cùng IDF đã học, transform riêng rồi ghép:

```text
X[i] = [TFIDF(question[i]), TFIDF(context[i])]
shape = (số mẫu, 2 × |V|)
```

TF khi `sublinear_tf=True` là `1 + log(count)` với count > 0. IDF được làm
mượt: `log((1 + 2N) / (1 + df)) + 1`. Mỗi vector văn bản được chuẩn hóa L2
riêng trước khi ghép. Không dùng scaler bổ sung vì baseline chỉ có TF-IDF đã
chuẩn hóa, chưa có các đặc trưng số với thang đo khác nhau.

Token pattern `(?u)\b\w+\b` lấy cả token một ký tự và chữ số. Word unigram ở
đây là token theo regex, chưa phải từ tiếng Việt đã tách. Dấu câu là ranh giới
token; chẳng hạn ngày tháng và số thập phân có thể bị chia thành nhiều token.
Tiền xử lý vẫn giữ nguyên dấu câu trong văn bản, nhưng baseline word TF-IDF
không có đặc trưng riêng cho dấu câu. Vectorizer đặt `lowercase=False`,
`strip_accents=None`, `stop_words=None`; lựa chọn lowercase do tiền xử lý quyết định.

Toàn bộ ghép đặc trưng dùng `scipy.sparse.hstack`, đầu ra CSR float64.
Không gọi `toarray()`/`todense()` trên TF-IDF. Tên cột có tiền tố `question__`
và `context__` để truy vết hai block. Các vector OOV có thể bằng 0; số hàng
toàn 0 được ghi trong feature summary. Không fit lại để thêm từ validation.

## 3. Cấu hình cố định và huấn luyện

Nguồn cấu hình: `BaselineConfig` trong `src/config.py`.

| Tham số | Giá trị |
|---|---|
| Tiền xử lý | normalized, giữ chữ hoa, không tách từ |
| Analyzer / n-gram | word / (1, 1) |
| max_features | 50.000 cho từ vựng dùng chung |
| min_df / max_df | 2 / 1,0 |
| sublinear_tf / smooth_idf | True / True |
| TF-IDF norm / dtype | L2 / float64 |
| Classifier | LogisticRegression |
| C / regularization | 1,0 / L2 |
| Solver | liblinear |
| class_weight | None |
| max_iter / tol | 1.000 / 0,0001 |
| random_state | 42 |
| Quy tắc quyết định | predict mặc định, tương ứng ngưỡng xác suất 0,5 |

Không tìm siêu tham số hoặc ngưỡng trong lượt baseline này. Khi chưa hội tụ,
`ConvergenceWarning` được chuyển thành lỗi rõ ràng thay vì xuất mô hình chưa
hội tụ. Xác suất là đầu ra Logistic Regression, chưa có kiểm định calibration.

Mốc đối chiếu `DummyClassifier(strategy="most_frequent")` chỉ học lớp phổ biến
trên train. Không lấy lớp phổ biến từ validation. Smoke test dùng để kiểm tra
quy trình, không thay thế kết quả toàn bộ dữ liệu.

## 4. Kết quả thực tế trên validation

Tất cả số liệu dưới đây được lấy từ `results/metrics/*/metrics.json` và
`comparison.csv`, cùng cấu hình nêu trên. Chỉ số lớp 1 đo phát hiện thiếu bằng chứng.

| Lượt / mô hình | Accuracy | Precision lớp 1 | Recall lớp 1 | F1 lớp 1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Smoke: Logistic Regression | 68,67% | 28,57% | 2,20% | 4,08% | 42,68% |
| Smoke: lớp phổ biến | 69,67% | 0,00% | 0,00% | 0,00% | 41,06% |
| Full: Logistic Regression | 68,30% | 35,54% | 5,08% | 8,89% | 44,85% |
| Full: lớp phổ biến | 69,56% | 0,00% | 0,00% | 0,00% | 41,02% |

Confusion matrix full, hàng là nhãn thật và cột là nhãn dự đoán:

| | Dự đoán 0 | Dự đoán 1 |
|---|---:|---:|
| Thật 0 | 2.546 (TN) | 107 (FP) |
| Thật 1 | 1.102 (FN) | 59 (TP) |

Mô hình bỏ sót **1.102/1.161 mẫu lớp 1**. Accuracy còn thấp hơn mốc luôn đoán
lớp 0, dù Macro-F1 nhỉnh hơn mốc đó. Baseline chưa đáp ứng tốt mục tiêu phát
hiện thiếu bằng chứng; kết quả này là mốc nghiên cứu và không chứng minh khả
năng kiểm tra bằng chứng đáng tin cậy.

Giới hạn cấu trúc: logit chỉ là tổng trọng số TF-IDF của câu hỏi và context,
`b + wq·q + wc·c`. Chưa có tương tác như token overlap, cosine hoặc bằng chứng
trong câu gần nhất, nên không trực tiếp đo quan hệ giữa một câu hỏi cụ thể
và context. Đây là giải thích về giới hạn biểu diễn; chưa có thực nghiệm
ablation để định lượng nguyên nhân gây lỗi.

Các bước nghiên cứu tiếp theo có thể đối chứng class_weight, ngưỡng trên
validation, word bigram/lowercase/tách từ và đặc trưng quan hệ. Cần ghi thành
lượt mới với cùng quy trình đánh giá, không ghi đè kết quả baseline để trình
bày như cùng một cấu hình. Không dùng test để quyết định các thay đổi này.

## 5. Sparse và kiểm chứng artifact

| Thống kê full | Train | Validation |
|---|---:|---:|
| Số hàng | 28.454 | 3.814 |
| Số chiều | 38.496 | 38.496 |
| Số phần tử khác 0 | 3.786.137 | 482.756 |
| Bộ nhớ CSR (data + indices + indptr) | 45.547.464 byte | 5.808.332 byte |
| Kích thước dense ước tính, không được tạo | 8.762.921.472 byte | 1.174.589.952 byte |

Từ vựng thực có 19.248 token, ít hơn giới hạn 50.000. TF-IDF không có NaN/Inf,
không âm và không có hàng toàn 0 trên hai split full hiện tại.

Runner tự kiểm tra:

- Từ vựng và IDF không thay đổi sau khi transform validation.
- Nhãn và xác suất sau joblib load giống hệt trước lưu trên **toàn bộ validation**.
- API dự đoán từng cặp khớp dự đoán batch trên ví dụ thật, chọn hai mẫu đầu mỗi lớp.
- SHA-256 của train/validation không thay đổi.

Kiểm thử còn chặn mọi lời gọi chuyển CSR sang dense khi fit/predict, kiểm tra
token chỉ xuất hiện trong validation không vào từ vựng, metadata không vào
đặc trưng, và chạy CLI dự đoán trong **tiến trình Python mới**.
Ở mốc hoàn tất baseline, **72 kiểm thử** của dự án đạt, gồm **22 kiểm thử baseline**. Cả ba
notebook 04–06 đã thực thi đầy đủ và lưu đầu ra; notebook 05 chạy smoke rồi full,
notebook 06 tính lại chỉ số và đối chiếu với báo cáo đã lưu.

Trạng thái kiểm thử hiện tại nằm trong [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## 6. Chạy lại từ thư mục gốc

Môi trường hiện có là `.venv`, Python 3.12.0; các phiên bản được ghi trong
manifest và `requirements-lock.txt`. Có thể cài lại dependencies đã chốt bằng
`python -m pip install -r requirements-lock.txt` trong môi trường Python tương thích.

```powershell
# Smoke trước
.\.venv\Scripts\python.exe -m scripts.run_baseline --run-name tfidf_logreg_smoke --train-limit 1000 --validation-limit 300

# Full sau khi smoke thành công
.\.venv\Scripts\python.exe -m scripts.run_baseline

# Load pipeline đã lưu rồi dự đoán văn bản gốc
.\.venv\Scripts\python.exe -m scripts.predict --question "Thủ đô Việt Nam là gì?" --context "Hà Nội là thủ đô của Việt Nam."

# Chỉ kiểm thử baseline, hoặc toàn bộ dự án
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_baseline.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

CLI train có `--data-dir`, `--output-dir`, `--model-dir`, `--run-name`,
`--train-limit`, `--validation-limit`, `--preprocessing`, `--max-features`,
`--min-df`, `--ngram-max`, `--C`, `--class-weight`, `--max-iter`.
Chạy lại cùng run_name sẽ tạo lại báo cáo và artifact cho lượt đó.

Ví dụ API dùng lại:

```python
from src.predict import load_pipeline, predict_answerability

pipeline = load_pipeline("models/tfidf_logreg/pipeline.joblib")
result = predict_answerability(
    question="Thủ đô Việt Nam là gì?",
    context="Hà Nội là thủ đô của Việt Nam.",
    pipeline=pipeline,
)
print(result)  # label, class_name, label_vi, probability_answerable/unanswerable
```

Kết quả trên một ví dụ bất kỳ vẫn có thể sai. Nhãn phản ánh mô hình phân loại;
API không sinh đáp án. Hàm load chỉ dùng artifact tin cậy do dự án tạo, và
phải chạy trong môi trường có mã `src/` cùng các phiên bản thư viện tương ứng.

## 7. Đầu ra và notebook

| Đường dẫn | Nội dung |
|---|---|
| `models/<run_name>/pipeline.joblib` | Toàn bộ tiền xử lý, vectorizer/IDF và classifier |
| `results/metrics/<run_name>/manifest.json` | Cấu hình, seed, phiên bản, nguồn dữ liệu, hash, lấy mẫu, xác nhận reload |
| `metrics.json`, `comparison.csv` | Logistic Regression và mốc lớp phổ biến |
| `feature_summary.json` | Số chiều, nnz, sparse memory, kiểm tra số hữu hạn |
| `classification_report.csv`, `confusion_matrix.csv` | Báo cáo từng lớp và ma trận nhầm lẫn |
| `validation_predictions.csv` | Vị trí hàng nguồn, ID, văn bản, nhãn thật/dự đoán, xác suất, loại lỗi |
| `top_coefficients.csv` | Trọng số liên hệ với lớp 1 ở hai block; không phải giải thích nhân quả |
| `reload_prediction_examples.json` | Dự đoán API từ pipeline đã tải lại, gồm nhãn thật để đối chiếu |
| `results/error_analysis/<run_name>/validation_fn.csv` | Mẫu thật 1, dự đoán 0, sắp xếp theo xác suất lớp 1 tăng dần |
| `results/error_analysis/<run_name>/validation_fp.csv` | Mẫu thật 0, dự đoán 1, sắp xếp xác suất lớp 1 giảm dần |
| `results/figures/<run_name>/confusion_matrix.png` | Hình confusion matrix validation |

Các đường dẫn tệp metrics trong bảng nằm dưới thư mục metrics/run_name.
Model và môi trường ảo được gitignore; báo cáo của `tfidf_logreg` và
`tfidf_logreg_smoke` được giữ trong Git. Cột source_row tính từ 0 theo vị trí
hàng trong file processed, không giả định ID là duy nhất giữa các split.

- Notebook 04: biểu diễn TF-IDF, kiểm tra leakage và bộ nhớ sparse.
- Notebook 05: chạy smoke rồi full, so sánh chỉ số và kiểm chứng artifact.
- Notebook 06: tải pipeline, đánh giá lại validation, trực quan hóa và truy vết FP/FN.

Tham khảo API chính thức:
[TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html),
[LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
[kiểm soát rò rỉ dữ liệu](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
