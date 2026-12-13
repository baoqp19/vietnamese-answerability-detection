# Tiền xử lý tiếng Việt

## Mục tiêu và quy tắc

Thực hiện FR-04 trong PRD, áp dụng cùng cấu hình cho `question` và `context`.
Logic dùng lại nằm trong `src/preprocessing.py`; lệnh xuất dữ liệu là
`python -m scripts.run_preprocessing`.

Thứ tự xử lý:

1. Chuẩn hóa Unicode NFC để hợp nhất biểu diễn dấu tổ hợp.
2. Thu gọn các khoảng trắng Unicode (kể cả tab, xuống dòng, NBSP) thành một dấu cách,
   bỏ khoảng trắng ở hai đầu.
3. Nếu bật tách từ, gọi `underthesea.word_tokenize(text, format="text", use_token_normalize=False)`.
   Tắt sửa token mặc định của underthesea để giữ cách đặt dấu/chính tả gốc,
   chẳng hạn không tự đổi `hoà` thành `hòa`.
   Sau đó đối chiếu ký tự theo thứ tự với nguồn, khôi phục `Ð/ð` mà tokenizer vẫn
   tự đổi thành `Đ/đ`. Nếu bộ tách từ làm mất/đổi ký tự khác, dừng với lỗi rõ ràng.
4. Nếu bật lowercase, chuyển chữ thường sau tách từ, để bộ tách từ còn nhận được
   thông tin chữ hoa trong tên riêng.

Không bỏ dấu, stopword, từ phủ định, số hoặc dấu câu; không stemming, sửa chính tả
hay thay thế thực thể. Mặc định giữ nguyên chữ hoa. Lowercase là đối chứng chủ động
làm mất thông tin hoa/thường, không xóa nội dung tên riêng. Bộ tách từ có thể chuẩn hóa
cách biểu diễn và vị trí khoảng trắng/dấu câu; bản gốc luôn được giữ để đối chiếu.

## Cấu hình đối chứng

| Biến thể | NFC | Khoảng trắng | Tách từ | Lowercase |
|---|---|---|---|---|
| `raw` | Không | Không | Không | Không |
| `normalized` (mặc định) | Có | Có | Không | Không |
| `lowercase` | Có | Có | Không | Có |
| `segmented` | Có | Có | Có | Không |
| `segmented_lowercase` | Có | Có | Có | Có |

`PreprocessingConfig` cho phép điều khiển từng tùy chọn; riêng tách từ yêu cầu
`unicode_nfc=True` vì underthesea chuẩn hóa biểu diễn Unicode bên trong. Các cấu hình này
đã được đối chiếu trên validation trong [EXPERIMENTS.md](EXPERIMENTS.md).
Chỉ so sánh tiền xử lý với cùng thuật toán/đặc trưng và ngưỡng mặc định;
không kết luận từ số lượng token hoặc lựa chọn dựa trên test.

Khi chưa tách từ, `text.split()` đếm **đơn vị cách trắng**, không tương đương số từ
tiếng Việt (ví dụ `Việt Nam` có hai đơn vị). Sau tách từ, từ nhiều âm tiết được nối
bằng `_`, ví dụ `Việt_Nam`; dấu câu cũng có thể là một token riêng. Vì vậy tổng token
sau tách từ không được diễn giải là số từ vựng thuần túy. Không dùng phép đếm token
để kết luận bảo toàn nội dung.

## API và tích hợp pipeline

```python
import pandas as pd
from sklearn.pipeline import Pipeline
from src.preprocessing import (
    PreprocessingConfig, VietnameseTextPreprocessor, preprocess_text, preprocess_frame,
)

config = PreprocessingConfig(word_segmentation=True, lowercase=False)
text = preprocess_text("  Việt Nam không có 2 đáp án! ", config)

# Bản dữ liệu phục vụ phân tích: giữ mọi cột gốc, thêm hai cột mới.
frame = pd.DataFrame({"question": ["Ở đâu?"], "context": [" Tại Việt Nam. "]})
prepared = preprocess_frame(frame, config)

# Pipeline nhận văn bản gốc khi huấn luyện và khi dự đoán.
# Thêm bước features/classifier sau transformer khi triển khai mô hình.
pipeline = Pipeline([("preprocessing", VietnameseTextPreprocessor(config))])
pipeline.fit(frame)
model_inputs = pipeline.transform(frame)
```

Transformer chỉ xuất `question`, `context` đã xử lý, không đưa ID, đáp án hoặc nhãn
vào đầu vào mô hình. `fit` xác thực đầu vào nhưng không học từ vựng, thống kê hay nhãn;
vectorizer/scaler ở bước sau vẫn phải chỉ fit trên train. Pipeline dùng được với
`sklearn.base.clone` và `joblib`.

Chọn một trong hai cách: dùng văn bản gốc qua transformer, hoặc đọc hai cột đã xử lý
và chuyển thẳng sang bước đặc trưng. Không đưa văn bản đã tách từ qua bộ tách từ lần
nữa; không cam kết tính lũy đẳng của underthesea với đầu vào đã chứa `_`.

## Bảo toàn dữ liệu

- Không sửa các file raw/processed; xuất vào thư mục riêng theo cấu hình.
- Không loại, gộp hoặc đổi thứ tự hàng, kể cả test và các cặp trùng.
- `preprocess_frame` giữ các cột gốc và thêm `question_preprocessed`,
  `context_preprocessed`. Từ chối ghi đè nếu hai cột này đã tồn tại.
- Giá trị thiếu được giữ nguyên, văn bản trắng có thể thành chuỗi rỗng; không ép
  thành `"None"`, `"nan"` hoặc tự xóa hàng. Sai kiểu văn bản làm chương trình dừng.
  Bước dự đoán cần kiểm tra đầu vào thiếu/rỗng trước khi gọi classifier.
- Chỉ số `answer_start` trong chú thích vẫn tham chiếu **context gốc**, không tham
  chiếu cột sau chuẩn hóa/tách từ. Dự án phân loại không cần sửa các offset này.
- Schema Arrow của các cột gốc, bao gồm cấu trúc chú thích lồng nhau, được bảo toàn
  và đối chiếu sau khi lưu Parquet. SHA-256 nguồn được kiểm tra trước/sau.
- Tách từ dùng bộ xử lý có sẵn của underthesea, không huấn luyện lại trên các split.
  Code không gọi dịch vụ hoặc tải model tự động; cần cài dependencies trước.

## Lệnh chạy và đầu ra

Chạy tại thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_preprocessing
.\.venv\Scripts\python.exe -m scripts.run_preprocessing --variants raw normalized lowercase segmented segmented_lowercase
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_preprocessing.py -v
```

Có thể đổi nguồn bằng `--data-dir` (chứa train/validation/test.parquet) và nơi lưu
bằng `--output-dir`. Không được dùng thư mục nguồn, thư mục cha hoặc thư mục con
của nguồn làm output. Mỗi lần chạy cùng cấu hình sẽ tạo lại sản phẩm của cấu hình đó.

Đầu ra tại `data/interim/preprocessing/<variant>/`:

- `train.parquet`, `validation.parquet`, `test.parquet`.
- `preprocessing_summary.csv`: số hàng thay đổi, thiếu/rỗng và tổng đơn vị cách trắng
  trước/sau, cho từng split và cột.
- `preprocessing_manifest.json`: cấu hình, thứ tự xử lý, đơn vị token, phiên bản
  Python/thư viện, SHA-256 nguồn/sản phẩm và cờ cần xác minh chú thích.

Nhãn test vẫn là nhãn ghi trong nguồn, **chưa được xác nhận là ground truth**.
Các phép biến đổi không dựa vào nhãn hoặc đáp án. Tổng số hàng dự kiến là 28.454
train, 3.814 validation và 7.301 test cho mỗi cấu hình.

Notebook `notebooks/03_NLP_Preprocessing.ipynb` trình bày ví dụ tiếng Việt, kiểm tra
bảo toàn, tạo năm cấu hình trên dữ liệu thực và so sánh thống kê đầu ra.

## Kết quả kiểm tra trên dữ liệu hiện có

Với cấu hình `normalized`, số hàng thay đổi văn bản là:

| Split | Số mẫu | Câu hỏi thay đổi | Ngữ cảnh thay đổi |
|---|---:|---:|---:|
| Train | 28.454 | 98 | 0 |
| Validation | 3.814 | 7 | 0 |
| Test | 7.301 | 47 | 28 |

Các con số trên tính theo hàng câu hỏi/ngữ cảnh, không theo số ngữ cảnh duy nhất;
thay đổi thuộc chuẩn hóa NFC/khoảng trắng, không phải loại mẫu. `raw` giữ nguyên
văn bản. Các cấu hình có lowercase/tách từ chủ động thay đổi biểu diễn nhiều hơn;
bảng chi tiết nằm trong summary của từng cấu hình và notebook.

Môi trường chạy: Python 3.12.0, underthesea 9.5.0, underthesea_core 3.3.2,
pandas 3.1.1, pyarrow 26.0.1 và scikit-learn 1.9.1. Danh sách đầy đủ được chốt
trong `requirements-lock.txt`; manifest ghi phiên bản cho từng lần xuất.

Ở mốc hoàn tất bước tiền xử lý, 50 kiểm thử của dự án đạt, gồm 23 kiểm thử tiền xử lý: dấu tổ hợp,
phủ định, số, tên riêng, ký tự `Ð/ð`, dấu `_` có sẵn, giá trị thiếu/rỗng,
không làm thay đổi nguồn, sklearn clone/Pipeline, joblib và Parquet round-trip.

Đây là số kiểm thử ở mốc lịch sử. Trạng thái xác minh hiện tại và lệnh chạy
toàn bộ tests được ghi trong [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
