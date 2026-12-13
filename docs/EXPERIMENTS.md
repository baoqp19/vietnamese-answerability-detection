# Thực nghiệm, lựa chọn mô hình và demo

Phần này tiếp nối [baseline cố định](BASELINE.md). Artifact và báo cáo
`tfidf_logreg`/`tfidf_logreg_smoke` được giữ nguyên để làm mốc đối chiếu.

## Quy trình tái lập

Chạy từ thư mục gốc với môi trường đã cài dependencies:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_experiments --smoke
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_experiments
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_test
.\.venv\Scripts\python.exe -X utf8 -m scripts.analyze_results
.\.venv\Scripts\python.exe -X utf8 -m scripts.predict --question "Thủ đô Việt Nam là gì?" --context "Hà Nội là thủ đô của Việt Nam."
.\.venv\Scripts\python.exe -X utf8 -m streamlit run demo/app.py
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

`-X utf8` giúp xử lý đầu ra tiếng Việt trong PowerShell. Môi trường hiện có
dùng Python 3.12; phiên bản thư viện thực tế được ghi trong manifest từng suite.
`scripts/setup_env.ps1` tạo môi trường mới khi cần, dependencies nằm trong
`requirements.txt` và `requirements-lock.txt`.

CLI test mặc định tạo `results/metrics/final_test_runs/<UTC>/` mới mỗi lần;
`results/metrics/final_test/` là báo cáo lịch sử. Nếu dùng `--output-dir`,
thư mục đó phải rỗng. Xem [REPRODUCIBILITY.md](REPRODUCIBILITY.md) khi `.venv` hỏng.

Smoke dùng 1.000 train/300 validation, lấy mẫu stratified trong từng split
gốc, seed 42 và giữ thứ tự hàng. Smoke không thay artifact chính.
Full dùng toàn bộ 28.454 train/3.814 validation. Không gộp/chia lại dữ liệu.
Chạy lại cùng suite sẽ tạo lại kết quả suite đó; baseline cũ được lưu riêng.

## Thiết kế thực nghiệm

21 cấu hình được xác định trong `src/experiments.py` trước khi đọc test:

| Nhóm | Cấu hình và đối chứng |
|---|---|
| Thuật toán | MultinomialNB, LogisticRegression, LinearSVC trên cùng TF-IDF normalized unigram |
| Tiền xử lý | raw, normalized, lowercase, segmented và segmented_lowercase |
| Văn bản | BoW, TF-IDF word unigram, word 1–2 gram, char 3–5 gram |
| Quan hệ | Thêm thống kê độ dài, overlap, cosine Q/C và cosine với câu gần nhất |
| Thiên lệch dữ liệu | Chỉ câu hỏi hoặc chỉ ngữ cảnh; không đủ điều kiện chọn làm mô hình chính |
| Mất cân bằng | class_weight=None so với balanced cho Logistic Regression |
| Tham số | C = 0,1 / 1 / 10 cho Logistic Regression và SVM; alpha = 0,1 / 1 / 10 cho NB |

Manifest và `comparison.csv` ghi `reference` và `changed_factor` cho mỗi dòng.
Đối chứng theo từng yếu tố sử dụng **ngưỡng mặc định**; `default_*` trong bảng
giúp tách ảnh hưởng cấu hình khỏi ảnh hưởng việc chọn ngưỡng. Char 3–5 gram
thay cả analyzer và phạm vi n-gram; không diễn giải như chỉ thay một số n-gram.

Giữ cùng max_features=50.000, min_df=2, seed=42, C=1, alpha=1 khi các tham số
đó không phải yếu tố đang thử. TF-IDF dùng sublinear_tf, L2 và giữ dấu.
NB chỉ nhận đặc trưng không âm. Linear SVM trả margin, không có xác suất.
Không có yêu cầu GPU hoặc dịch vụ trả phí.

## Đặc trưng và kiểm soát rò rỉ

Chỉ `question`/`context` đi vào pipeline. Một vectorizer học từ các văn bản
train của những trường được chọn; transform từng trường rồi ghép sparse CSR.
BoW dùng số đếm; TF-IDF dùng IDF học trên train. Probe chỉ một trường cũng
chỉ fit từ vựng trên chính trường đó. Metadata, ID, title và trường đáp án
không được dùng làm đặc trưng.

Các thống kê quan hệ gồm 11 giá trị không âm:

- log(1 + độ dài ký tự/token) của hai văn bản;
- tỷ lệ độ dài token câu hỏi/ngữ cảnh;
- tỷ lệ token chung theo mỗi phía, Jaccard và tỷ lệ token câu hỏi thiếu trong context;
- cosine TF-IDF Q/C và cosine lớn nhất giữa câu hỏi với các câu trong context.

Token dùng regex giữ dấu/số/phủ định; khi tách từ, dấu gạch dưới giữ cụm nhiều
âm tiết thành một token. Tách câu gần đúng theo `. ! ?` và xuống dòng, có thể
tách chưa đúng các số thập phân hoặc viết tắt. Cosine dùng word TF-IDF riêng
chỉ fit trên train, không học IDF trên validation/test.

`MaxAbsScaler` chỉ fit thống kê quan hệ trên train, giữ sparse và không âm.
Giá trị validation có thể vượt 1 khi lớn hơn cực đại train; không fit lại scaler.
Cache câu chỉ tồn tại trong lượt transform; artifact không giữ văn bản validation.
Ma trận TF-IDF không bị chuyển sang dense. Các cấu hình cùng đặc trưng dùng
chung transformer đã fit để giảm thời gian chạy, classifier vẫn fit riêng.

## Chọn cấu hình và ngưỡng

Mỗi classifier chỉ học nhãn train. Validation dùng để chọn cấu hình, siêu
tham số và ngưỡng, với thứ tự ưu tiên Macro-F1 → F1 lớp 1 → Recall lớp 1.
Hai probe một phía chỉ phục vụ chẩn đoán và bị loại khỏi danh sách chọn.
Khi bằng điểm giữa mô hình, dùng tên cấu hình để quyết định nhất quán.

Grid ngưỡng xác suất: 0,05 đến 0,95, bước 0,025, kèm 0,5. Grid margin SVM:
-1,5 đến 1,5, bước 0,05, kèm 0. Khi bằng điểm giữa ngưỡng, ưu tiên gần ngưỡng
mặc định, rồi ngưỡng nhỏ hơn. Nhãn lớp 1 khi score >= ngưỡng đã lưu.
Grid hữu hạn không bảo đảm ngưỡng tối ưu trên mọi giá trị có thể có.

Tham số `sublinear_tf` và `max_df` được truyền vào cả TF-IDF văn bản và
TF-IDF phục vụ cosine quan hệ. Khóa tái sử dụng đặc trưng chứa `sublinear_tf`,
tránh dùng chung ma trận cho hai cấu hình khác nhau. Các cấu hình lịch sử
đều dùng `sublinear_tf=True`, `max_df=1.0`; sửa này giữ nguyên cách suy luận
của artifact đã lưu. Manifest của các lượt train mới có thêm hash mã nguồn.

`ThresholdClassifier` lưu cả pipeline đã fit và ngưỡng. Hàm API, CLI, notebook
và demo đều dùng cùng ngưỡng đó. Xác suất NB/Logistic Regression chưa được
kiểm định calibration. SVM chỉ hiển thị điểm quyết định.

**Điểm validation sau lựa chọn có thể lạc quan:** cùng validation được dùng
nhiều lần để chọn mô hình và ngưỡng. Chưa có đánh giá độc lập hoặc nested CV.
Không diễn giải cải thiện validation thành chất lượng test hay bảo đảm thực tế.
Không huấn luyện lại trên train+validation trong lần bàn giao này.

## Kết quả chạy thực tế

Suite smoke và full đều hoàn tất **21/21 cấu hình** ngày 01/12/2026.
Bảng và cấu hình nằm trong `results/metrics/experiments/comparison.csv`,
`manifest.json`, `selection.json`. Smoke lưu riêng ở `experiments_smoke/`.

Ba thuật toán trên cùng TF-IDF normalized unigram, ngưỡng mặc định:

| Mô hình | Accuracy | Macro-F1 | F1 lớp 1 |
|---|---:|---:|---:|
| Naive Bayes | 69,43% | 41,06% | 0,17% |
| Logistic Regression | 68,30% | 44,85% | 8,89% |
| Linear SVM | 63,63% | 50,09% | 24,08% |

Mô hình được chọn là **relation_logreg**: Logistic Regression C=1, L2,
liblinear, class_weight=None; normalized unigram và 11 đặc trưng quan hệ,
ngưỡng xác suất lớp 1 **0,375**. Mô hình chỉ fit trên train.

| Cấu hình | Accuracy | Macro-F1 | Precision lớp 1 | Recall lớp 1 | F1 lớp 1 |
|---|---:|---:|---:|---:|---:|
| Baseline cũ, ngưỡng 0,5 | 68,30% | 44,85% | 35,54% | 5,08% | 8,89% |
| Cùng baseline, chọn ngưỡng trên validation | 59,65% | 51,75% | 32,97% | 31,52% | 32,23% |
| Thêm quan hệ, ngưỡng 0,5 | 67,99% | 48,69% | 40,45% | 10,94% | 17,22% |
| Thêm quan hệ, ngưỡng 0,375 — được chọn | 62,14% | 56,15% | 38,62% | 41,34% | 39,93% |

Macro-F1 tăng **11,29 điểm phần trăm**, Recall lớp 1 tăng **36,26 điểm phần
trăm** so với baseline cũ. So với chính baseline đã chọn ngưỡng, Macro-F1
tăng **4,39 điểm phần trăm**. Accuracy giảm so với baseline cũ; không đánh
đồng cải thiện một chỉ số với cải thiện mọi mặt.

Ma trận của mô hình được chọn, hàng là nhãn thật, cột là nhãn dự đoán:

| | Dự đoán 0 | Dự đoán 1 |
|---|---:|---:|
| Thật 0 | 1.890 | 763 |
| Thật 1 | 681 | 480 |

Đã giảm số FN từ 1.102 xuống 681, đồng thời FP tăng từ 107 lên 763.
Mô hình vẫn bỏ sót hơn nửa số câu thiếu bằng chứng và có nhiều báo động sai.
Biến thể relation_balanced_logreg đạt Recall lớp 1 47,55%, F1 lớp 1 42,04%
nhưng Macro-F1 55,81%, nên không được chọn theo quy tắc Macro-F1 đã định.

Các probe một phía cho thấy câu hỏi hoặc ngữ cảnh riêng vẫn có tín hiệu
phân loại: Macro-F1 sau chọn ngưỡng lần lượt 51,47% và 48,68%. Đây là dấu
hiệu cần lưu ý về thiên lệch/tín hiệu thống kê; chưa chứng minh nguyên nhân
hay khả năng suy luận ngữ nghĩa của mô hình.

Mỗi cấu hình có manifest, metrics ở ngưỡng mặc định và ngưỡng đã chọn,
bảng tìm ngưỡng, dự đoán validation và artifact. Tải lại artifact phải cho
nhãn và điểm giống hệt trước khi lưu trên toàn validation.

Mô hình được chọn có classification report, confusion matrix, ảnh PNG, bảng
dự đoán đầy đủ và FP/FN theo `source_row`. Notebook 07 đối chiếu nhãn/metrics
với artifact và kiểm tra các ví dụ lỗi khớp văn bản nguồn.

Một số lỗi thật, vị trí tính từ 0 trong validation:

| source_row | Loại | Quan sát |
|---|---|---|
| 22 | FN | Câu hỏi thêm “Hai” vào tên gọi thành phố tình yêu; context có nhiều token giống nhau nhưng không hỗ trợ cụm được hỏi. |
| 32 | FN | Câu hỏi hỏi công trình “dưới đỉnh Montmartre”, trong khi context nói nhà thờ ở đỉnh. Độ giống từ vựng không kiểm tra được quan hệ vị trí. |
| 6 | FP | Context đã mô tả Paris ở giao điểm các tuyến thương mại đường bộ/đường sông; mô hình vẫn gán thiếu bằng chứng cho câu hỏi về vị trí địa lý. |

Đây là diễn giải thủ công trên các ví dụ có thể truy vết, không phải giải
thích nhân quả cho toàn bộ mô hình. Mẫu source_row 30 có cách hỏi/nhãn khó
diễn giải; được giữ nguyên để tránh tự sửa gold theo dự đoán của mô hình.

## Test: nhãn hiện tại không phải gold đã xác minh

Quan sát trong file địa phương: 7.301 dòng đều `is_impossible=False`,
`answers` và `plausible_answers` thiếu toàn bộ. Script chuyển đổi của nguồn
Hugging Face dùng `q.get("is_impossible", False)` khi trường nhãn vắng mặt.
Điều này giải thích một cách có thể xảy ra cho các nhãn False đồng loạt;
**đây là suy luận từ script, không chứng minh trực tiếp JSON gốc đã thiếu nhãn**.
[Script chuyển đổi nguồn](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0/blob/main/process_viquad.py).

Vì vậy, `scripts.evaluate_test` tải mô hình đã chốt, xuất dự đoán không nhãn,
ghi `evaluation_status.json` và để `test_metrics=null` khi chưa có gold hợp lệ.
Không suy nhãn từ dự đoán/đáp án thiếu và không thay test bằng validation.
Nguồn test được giữ nguyên, bao gồm các cặp trùng và giao nhau với train đã
ghi trong [EDA](EDA.md); khi có gold, vẫn phải nêu giới hạn giao nhau này.

Khi có nhãn đã xác minh, cung cấp CSV gồm `source_row` (từ 0), `question`,
`context`, `is_impossible` và ghi nguồn:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_test --labels data/gold/test_labels.csv --label-source "Nguồn gold đã xác minh" --output-dir results/metrics/final_test_verified
```

CSV phải phủ đúng mọi hàng, không trùng vị trí, khớp nguyên văn Q/C và có cả
hai lớp. Việc kiểm tra này chỉ bảo đảm căn chỉnh và định dạng; người cung cấp
phải xác minh độ tin cậy của gold. Hash nguồn gold và mô hình được ghi lại.
Test có thể thiếu cột nhãn hoặc có nhãn null; gold ngoài vẫn được kiểm tra
và sử dụng. Train/validation tiếp tục bắt buộc có cột nhãn. Chuỗi đáp án
rỗng/khoảng trắng không được xem là có chú thích khi audit.
Không tự ghi đè một thư mục đánh giá test đã có kết quả: dùng thư mục mới
để giữ dấu vết. Việc đọc test diễn ra sau chọn mô hình; không tune hoặc refit
trong script đánh giá cuối cùng.

## Demo và notebook

- `demo/app.py`: chọn artifact đã train, nhập Q/C, trả kết quả tiếng Việt,
  ngưỡng, xác suất hoặc margin đúng loại. Có thông báo thiếu mô hình và văn bản.
- `notebooks/07_Experiments.ipynb`: so sánh thuật toán, ablation, chọn mô hình,
  ngưỡng, kiểm chứng kết quả và ví dụ FP/FN.
- `notebooks/08_Demo.ipynb`: tải artifact, đối chiếu ví dụ thật, xử lý rỗng,
  phân biệt margin SVM và hướng dẫn chạy ứng dụng.

Kiểm thử bao gồm sparse/nonnegative, scaler/IDF không fit trên validation,
metadata không đi vào đặc trưng, ngưỡng sau serialize, ba thuật toán trên
cùng split, nhãn test giả, CSV gold lệch hàng và giao diện Streamlit.
Ở mốc hoàn tất thực nghiệm ngày 01/12/2026, **83 kiểm thử đã đạt** và server
Streamlit phản hồi health HTTP 200. Trạng thái xác minh sau sửa đổi được ghi
riêng trong [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

Phân tích đối chứng và lỗi theo độ dài ngữ cảnh/dấu hiệu câu hỏi được tạo bằng
`scripts.analyze_results`, lưu tại `results/metrics/analysis/`. Quy tắc nhóm
là mô tả từ vựng, không phải nhãn nguyên nhân lỗi. Báo cáo diễn giải tại
[REPORT.md](REPORT.md). Demo chỉ hiển thị điểm validation từ metadata cạnh
artifact khi hash khớp mô hình thực sự đang dùng.

Phần chưa thể nghiệm thu đầy đủ: điểm test độc lập của FR-08 và sản phẩm
gold test. Cần nhãn test đã xác minh từ nguồn có thẩm quyền; mã đánh giá đã
sẵn sàng và được kiểm thử với gold mô phỏng có căn chỉnh đúng.
