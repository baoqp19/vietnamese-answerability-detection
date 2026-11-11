# Vietnamese Answerability NLP

Nghiên cứu khả năng phát hiện câu hỏi không đủ bằng chứng trả lời trong văn bản tiếng Việt bằng các phương pháp học máy.

Dataset: **UIT-ViQuAD 2.0**, gồm ba tập train, validation và test.

Đầu vào: câu hỏi (`question`) và ngữ cảnh (`context`). Nhãn `is_impossible`:

- `0`: Có thể trả lời dựa trên ngữ cảnh.
- `1`: Không đủ bằng chứng để trả lời.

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

Phân tích dữ liệu: [Báo cáo EDA](docs/EDA.md) và [notebook](notebooks/01_EDA.ipynb).

Làm sạch dữ liệu: [Data Cleaning](docs/DATA_CLEANING.md) và [notebook](notebooks/02_Data_Cleaning.ipynb).
