# PRD: Vietnamese Answerability Classification

## 1. Tổng quan

**Đề tài:** Nghiên cứu khả năng phát hiện câu hỏi không đủ bằng chứng trả lời trong văn bản tiếng Việt bằng các phương pháp học máy.

Tài liệu xác định phạm vi, yêu cầu chức năng và tiêu chí nghiệm thu của dự án.

Bài toán nhận cặp câu hỏi và ngữ cảnh, sau đó dự đoán khả năng trả lời dựa trên ngữ cảnh.

| Thành phần | Ý nghĩa |
|---|---|
| `question` | Câu hỏi tiếng Việt |
| `context` | Văn bản cung cấp bằng chứng |
| `is_impossible = 0` | Có thể trả lời dựa trên ngữ cảnh |
| `is_impossible = 1` | Không đủ bằng chứng để trả lời |

## 2. Mục tiêu và phạm vi

### 2.1. Mục tiêu

- Xây dựng quy trình nghiên cứu từ khám phá dữ liệu đến đánh giá và minh họa mô hình.
- So sánh Naive Bayes, Logistic Regression và Linear SVM trên cùng dữ liệu.
- Đánh giá ảnh hưởng của tiền xử lý và đặc trưng quan hệ giữa câu hỏi với ngữ cảnh.
- Phân tích lỗi, đặc biệt các trường hợp không đủ bằng chứng nhưng được dự đoán là có thể trả lời.
- Bảo đảm thực nghiệm có thể tái lập từ cấu hình và mã nguồn.

### 2.2. Phạm vi

Quy trình gồm EDA, làm sạch dữ liệu, tiền xử lý tiếng Việt, trích xuất đặc trưng, huấn luyện, đánh giá và demo Streamlit.

Đầu vào mô hình chính gồm cả `question` và `context`.
Kết quả là nhãn phân loại khả năng trả lời.

Sinh câu trả lời, chatbot, hệ thống RAG và khai thác kiến thức ngoài ngữ cảnh nằm ngoài phạm vi.
Dự án sử dụng các phương pháp học máy truyền thống, không phụ thuộc dịch vụ LLM.

## 3. Dữ liệu và nguyên tắc thực nghiệm

### 3.1. Nguồn dữ liệu

Dataset: **UIT-ViQuAD 2.0**, gồm ba file Parquet tương ứng với train, validation và test.

Nguồn tham chiếu: [UIT-ViQuAD 2.0 trên Hugging Face](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0).

Đường dẫn được khai báo trong `src/config.py`.
Các file dữ liệu gốc nằm tại `data/raw/` và được lưu cùng repository.

Các cột cần xác thực khi đọc dữ liệu:

| Loại | Cột | Mục đích |
|---|---|---|
| Đầu vào bắt buộc | `question`, `context` | Đầu vào mô hình |
| Nhãn bắt buộc | `is_impossible` | Nhãn boolean hoặc số nguyên 0/1 |
| Tham khảo, cần xác nhận schema | `id`, `uit_id`, `title`, `answers`, `plausible_answers` | Truy vết, EDA và phân tích lỗi |

Số hàng, kiểu dữ liệu và phân bố nhãn được xác định từ các file thực tế.

### 3.2. Phân chia dữ liệu

- **Train:** Fit mô hình, vectorizer, scaler và các thành phần học từ dữ liệu.
- **Validation:** So sánh phương pháp, chọn siêu tham số và ngưỡng quyết định.
- **Test:** Đánh giá cuối cùng sau khi chốt cấu hình.

Giữ nguyên ba tập dữ liệu. Không gộp rồi chia ngẫu nhiên lại.
Không dùng kết quả test để lựa chọn phương pháp hoặc điều chỉnh tham số.

### 3.3. Kiểm soát rò rỉ dữ liệu

- Chỉ sử dụng `question` và `context` làm đầu vào mặc định.
- Loại `answers`, `plausible_answers`, ID và các trường suy ra nhãn khỏi tập đặc trưng.
- Sử dụng `title` cho EDA, không dùng làm đặc trưng mặc định.
- Fit toàn bộ transformer trên train và chỉ transform validation/test.
- Phân biệt trùng ID, trùng cặp câu hỏi/ngữ cảnh và trùng ngữ cảnh.
- Không loại hàng loạt câu hỏi chỉ vì cùng sử dụng một ngữ cảnh.

## 4. Yêu cầu chức năng

### FR-01. Đọc và xác thực dữ liệu

Đọc các file Parquet theo cấu hình.
Kiểm tra cột bắt buộc, kiểu dữ liệu, nhãn, giá trị thiếu và kích thước từng tập.
Thông báo lỗi rõ ràng khi thiếu file hoặc schema không hợp lệ.

**Tiêu chí nghiệm thu:** Với ba file hợp lệ, bước kiểm tra xuất thống kê từng tập.
Với file thiếu cột bắt buộc, bước kiểm tra báo tên cột thiếu.

### FR-02. Phân tích khám phá dữ liệu

Thống kê phân bố nhãn, văn bản rỗng, độ dài văn bản và các phân vị.
Kiểm tra trùng ID, trùng cặp, nhãn mâu thuẫn và giao nhau ngữ cảnh giữa các tập.
Lưu bảng tổng hợp và biểu đồ vào `results/`.

**Tiêu chí nghiệm thu:** Khi chạy EDA, bảng và biểu đồ phản ánh dữ liệu thực tế.
Phần phân tích phân biệt số liệu quan sát với giả thuyết nghiên cứu.

### FR-03. Làm sạch dữ liệu

Xác thực câu hỏi, ngữ cảnh và nhãn theo quy tắc chất lượng đã xác định.
Giữ thông tin truy vết và ghi số mẫu thay đổi theo từng tập.
Lưu dữ liệu sau xử lý vào `data/processed/`, không ghi đè dữ liệu gốc.

**Tiêu chí nghiệm thu:** Khi áp dụng quy tắc làm sạch, có thống kê số mẫu trước và sau xử lý.
Mọi mẫu bị loại đều có lý do. Không lọc dữ liệu test để cải thiện chỉ số đánh giá.

### FR-04. Tiền xử lý tiếng Việt

Hỗ trợ đối chứng giữa văn bản gốc và văn bản chuẩn hóa Unicode NFC, khoảng trắng.
Lowercase và tách từ bằng underthesea là các lựa chọn cấu hình.
Bảo toàn dấu tiếng Việt, số, từ phủ định và thông tin tên riêng.
Áp dụng nhất quán cho câu hỏi và ngữ cảnh.

**Tiêu chí nghiệm thu:** Khi xử lý văn bản tiếng Việt, các kiểm tra bảo toàn dấu và phủ định đạt yêu cầu.
Định nghĩa rõ token được tính theo âm tiết hay từ.

### FR-05. Trích xuất đặc trưng

Baseline sử dụng một bộ TF-IDF fit trên câu hỏi và ngữ cảnh của tập train.
Transform riêng hai văn bản rồi ghép `[TFIDF(question), TFIDF(context)]` với cùng bộ từ vựng.

Các cấu hình đối chứng gồm BoW, word unigram, word 1–2 gram và char 3–5 gram.
Đặc trưng bổ sung gồm độ dài, tỷ lệ trùng token, cosine theo cặp và cosine với câu gần nhất trong ngữ cảnh.

Sử dụng ma trận thưa và scaler phù hợp.
Baseline chỉ dùng câu hỏi hoặc ngữ cảnh phục vụ kiểm tra thiên lệch dữ liệu.

**Tiêu chí nghiệm thu:** Sau khi transform, số hàng khớp số mẫu và số cột nhất quán giữa các tập.
Đặc trưng không chứa NaN/Inf. MultinomialNB chỉ nhận đặc trưng không âm.

### FR-06. Huấn luyện mô hình

So sánh `MultinomialNB`, `LogisticRegression` và `LinearSVC`.
Giữ cùng cách chia dữ liệu và đặc trưng khi so sánh thuật toán.
Hỗ trợ chạy kiểm tra trên tập con train/validation trước khi huấn luyện đầy đủ.
Lưu pipeline gồm tiền xử lý, vectorizer, scaler và classifier bằng joblib.

**Tiêu chí nghiệm thu:** Khi huấn luyện từng baseline, có cấu hình và kết quả validation tương ứng.
Pipeline đã lưu có thể tải lại để dự đoán mà không fit lại transformer.

### FR-07. Thực nghiệm đối chứng

So sánh các lựa chọn tiền xử lý, n-gram và đặc trưng quan hệ theo từng yếu tố.
Chọn siêu tham số và ngưỡng quyết định trên validation.
Ghi cấu hình, seed, phiên bản thư viện và kết quả cho mỗi thực nghiệm.

**Tiêu chí nghiệm thu:** Có ít nhất một thí nghiệm cải tiến với baseline tương ứng.
Bảng so sánh xác định rõ yếu tố thay đổi và điều kiện giữ cố định.

### FR-08. Đánh giá và phân tích lỗi

Báo cáo Accuracy, Precision/Recall/F1 lớp 1 và Macro-F1.
Ưu tiên Recall/F1 lớp không đủ bằng chứng và Macro-F1.
Xuất classification report, confusion matrix và phân tích FP/FN.

Sau khi chốt phương pháp bằng validation, thực hiện đánh giá test cuối cùng.
Nếu huấn luyện lại trên train và validation, ghi rõ quy trình fit lại toàn bộ pipeline.

**Tiêu chí nghiệm thu:** Báo cáo cuối cùng có cấu hình, phiên bản pipeline và kết quả test.
Phân tích FN lớp 1 kèm ví dụ truy vết được.
Các ví dụ được chọn từ dự đoán thực tế.

### FR-09. Dự đoán và demo

Hàm dự đoán nhận `question` và `context`, trả nhãn cùng tên lớp.
Chỉ trả điểm số hoặc xác suất khi mô hình hỗ trợ.
Không diễn giải `decision_function` của LinearSVC thành xác suất.

Demo Streamlit gồm hai trường văn bản, thao tác dự đoán và kết quả tiếng Việt.
Ứng dụng tải pipeline đã lưu và thông báo rõ khi thiếu artifact.
Nội dung hiển thị nêu giới hạn phân loại bằng chứng, không sinh đáp án.

**Tiêu chí nghiệm thu:** Với pipeline hợp lệ và hai văn bản đầu vào, demo trả nhãn mà không huấn luyện lại.
Với đầu vào rỗng hoặc thiếu artifact, demo hiển thị thông báo phù hợp.

## 5. Yêu cầu phi chức năng

| Mã | Yêu cầu |
|---|---|
| NFR-01 | Cấu hình tập trung; sử dụng `random_state=42` cho thành phần có hỗ trợ. |
| NFR-02 | Thực nghiệm chạy trên CPU; không yêu cầu GPU, dịch vụ trả phí hoặc cloud. |
| NFR-03 | Sau khi cài dependencies và có dataset, pipeline chạy cục bộ mà không cần mạng. |
| NFR-04 | Giữ ma trận đặc trưng ở dạng sparse; tránh chuyển toàn bộ TF-IDF sang dense. |
| NFR-05 | Logic dùng lại đặt trong `src/`; notebook phục vụ phân tích và diễn giải. |
| NFR-06 | Dữ liệu gốc, trung gian, đã xử lý và metadata được quản lý trong Git; mô hình, môi trường ảo và thông tin bí mật được loại khỏi Git. |
| NFR-07 | Kiểm thử tập trung vào nhãn, schema, tiền xử lý và tính nhất quán của pipeline. |
| NFR-08 | Metrics, biểu đồ và kết luận có nguồn từ thực nghiệm có thể tái lập. |

Công nghệ: Python, pandas, numpy, pyarrow, scipy, scikit-learn, matplotlib,
seaborn, underthesea, Jupyter, joblib và Streamlit.

## 6. Tổ chức mã nguồn

| Thư mục | Vai trò |
|---|---|
| `data/` | Dữ liệu gốc và các thư mục raw, interim, processed |
| `notebooks/` | Phân tích theo từng giai đoạn nghiên cứu |
| `src/` | Cấu hình, đọc dữ liệu, EDA, cleaning, preprocessing, features, train, evaluate, predict |
| `scripts/` | Tiện ích môi trường và các lệnh chạy pipeline |
| `models/` | Pipeline và mô hình đã lưu |
| `results/figures/` | Biểu đồ |
| `results/metrics/` | Bảng và chỉ số đánh giá |
| `results/error_analysis/` | Kết quả phân tích lỗi |
| `demo/` | Ứng dụng Streamlit |
| `docs/` | Yêu cầu dự án và phương pháp nghiên cứu |

## 7. Sản phẩm bàn giao

- Mã nguồn và notebook cho toàn bộ quy trình nghiên cứu.
- Cấu hình môi trường và danh sách dependencies.
- Báo cáo EDA và quy tắc làm sạch dữ liệu.
- Pipeline của ba baseline và bảng so sánh validation.
- Thực nghiệm đối chứng và phân tích lỗi.
- Pipeline được chọn cùng báo cáo đánh giá test cuối cùng.
- Demo Streamlit và tài liệu phương pháp.

Nghiệm thu dựa trên tính đúng đắn, khả năng tái lập và chất lượng phân tích.
Không đặt trước ngưỡng chất lượng mô hình khi chưa có baseline làm cơ sở.

## 8. Rủi ro và biện pháp kiểm soát

| Rủi ro | Biện pháp |
|---|---|
| Rò rỉ nhãn hoặc thông tin đáp án | Giới hạn đầu vào và fit transformer trên train |
| Mất cân bằng nhãn | Báo cáo phân bố nhãn, Recall/F1 lớp 1 và Macro-F1 |
| Mất ngữ nghĩa khi tiền xử lý | Đối chứng văn bản gốc, bảo toàn dấu và phủ định |
| Trùng ngữ cảnh gây diễn giải sai | Phân biệt trùng ngữ cảnh với trùng cặp câu hỏi/ngữ cảnh |
| Ma trận TF-IDF lớn | Sử dụng sparse và kiểm soát n-gram, min_df, max_features |
| Điều chỉnh quá mức theo test | Chọn cấu hình trên validation, đánh giá test sau khi chốt |
| Điểm SVM bị hiểu thành xác suất | Phân biệt raw score với xác suất đã hiệu chỉnh |

## 9. Thuật ngữ

| Thuật ngữ | Ý nghĩa |
|---|---|
| Answerability | Khả năng trả lời câu hỏi từ ngữ cảnh |
| EDA | Phân tích khám phá dữ liệu |
| Baseline | Phương pháp cơ sở để so sánh |
| Leakage | Rò rỉ thông tin vào quá trình học hoặc lựa chọn mô hình |
| FP lớp 1 | Dự đoán không đủ bằng chứng nhưng nhãn thực là có thể trả lời |
| FN lớp 1 | Dự đoán có thể trả lời nhưng nhãn thực là không đủ bằng chứng |
| Artifact | Pipeline, mô hình hoặc tệp đầu ra được lưu từ thực nghiệm |
