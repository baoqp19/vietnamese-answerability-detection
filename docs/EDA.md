# Phân tích khám phá UIT-ViQuAD 2.0

## Dữ liệu khảo sát

Ba file Parquet trong `data/raw/` có cùng tám cột. Hai đầu vào là `question`
và `context`; nhãn `is_impossible` có kiểu boolean.

| Split | Số mẫu | Nhãn 0 trong file | Nhãn 1 trong file | Tỷ lệ nhãn 1 |
|---|---:|---:|---:|---:|
| Train | 28.454 | 19.238 | 9.216 | 32,39% |
| Validation | 3.814 | 2.653 | 1.161 | 30,44% |
| Test | 7.301 | 7.301 | 0 | 0,00% |

**Nhãn test cần được xác minh trước khi đánh giá.** Cả 7.301 giá trị đều là
`False`, đồng thời `answers` và `plausible_answers` đều thiếu. Quan sát này
không đủ để kết luận mọi câu hỏi test đều có thể trả lời. Chưa có cơ sở dùng
nhãn test hiện tại để đo khả năng phát hiện câu hỏi không đủ bằng chứng.

Trên train và validation, số mẫu có nội dung trong `answers` lần lượt là
19.238 và 2.653, khớp số mẫu nhãn 0. Các mẫu nhãn 1 không chứa nội dung đáp án
trong `answers`. Trường `plausible_answers` có nội dung ở 9.216 và 1.161 mẫu
nhãn 1 tương ứng. Các trường đáp án chỉ phục vụ kiểm tra chú thích, không làm
đầu vào mô hình.

## Chất lượng và trùng lặp

- Không có câu hỏi, ngữ cảnh hoặc nhãn bị thiếu; không có đầu vào rỗng.
- Không trùng `id` bên trong từng split.
- Train và validation không trùng cặp câu hỏi/ngữ cảnh và không có nhãn mâu thuẫn.
- Test có 220 hàng thuộc các nhóm trùng cặp, tương ứng 110 hàng dư nếu giữ một
  hàng cho mỗi cặp. Dữ liệu vẫn được giữ nguyên.

| Hai split | Ngữ cảnh dùng chung | Cặp câu hỏi/ngữ cảnh dùng chung |
|---|---:|---:|
| Train / validation | 0 | 0 |
| Train / test | 449 | 2 |
| Validation / test | 133 | 0 |

Các phép so sánh dùng chuỗi gốc, chưa chuẩn hóa. Cùng ngữ cảnh có thể đi kèm
nhiều câu hỏi và không đồng nghĩa với trùng mẫu. `id` và `uit_id` có giao nhau
giữa split; khi truy vết cần giữ cả tên split và kiểm tra nội dung.

## Độ dài văn bản

| Split | Câu hỏi: trung bình ký tự | Ngữ cảnh: trung bình ký tự | Ngữ cảnh: P95 | Ngữ cảnh: lớn nhất |
|---|---:|---:|---:|---:|
| Train | 65,21 | 833,34 | 1.460 | 7.221 |
| Validation | 64,56 | 797,20 | 1.322 | 2.852 |
| Test | 64,99 | 821,35 | 1.384 | 3.760 |

Thống kê tính theo hàng câu hỏi/ngữ cảnh. Độ dài theo khoảng trắng được báo
cáo riêng, không diễn giải thành số từ tiếng Việt đã tách. Biểu đồ boxplot
ẩn điểm ngoại lệ để dễ đọc; bảng phân vị và giá trị lớn nhất vẫn giữ đầy đủ.
So sánh theo lớp chỉ sử dụng các split không bị đánh dấu cần xác minh chú thích.

## Cơ sở cho bước làm sạch

Train và validation chưa có căn cứ loại mẫu vì thiếu đầu vào hoặc trùng cặp.
Không loại mẫu theo trường đáp án phụ trợ, độ dài hoặc việc dùng chung ngữ cảnh.
Giữ bản gốc và thông tin truy vết; các biến thể chuẩn hóa được tạo riêng.

Giữ nguyên test và xác minh nguồn nhãn trước đánh giá cuối cùng. Phân bố test
hiện tại không được dùng để lựa chọn mô hình hoặc ngưỡng quyết định.

## Tái lập phân tích

Lần xác minh ngày 11/12/2026 dùng Python 3.12.14. Phiên bản thư viện được lưu trong
`requirements-lock.txt`; kernel `viquad-nlp` được đăng ký cục bộ trong `.venv`.

```powershell
.\.venv\Scripts\python.exe -m scripts.inspect_data
.\.venv\Scripts\python.exe -m scripts.run_eda
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_EDA.ipynb
```

Notebook [01_EDA.ipynb](../notebooks/01_EDA.ipynb) lưu bảng, biểu đồ và ví dụ
từ train. Các bảng CSV và manifest được xuất vào `results/metrics/eda/`, biểu đồ
PNG vào `results/figures/eda/`. Các sản phẩm này được giữ trong Git.
Manifest ghi thời điểm chạy, phiên bản thư viện,
số mẫu, kích thước và SHA-256 của từng file dữ liệu.
