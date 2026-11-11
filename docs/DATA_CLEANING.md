# Data Cleaning

## Quy tắc

Train và validation chỉ loại hàng thiếu hoặc rỗng ở `question`, `context`,
hoặc thiếu `is_impossible`. Sai kiểu văn bản, thiếu cột bắt buộc và nhãn ngoài
0/1 làm bước xác thực dừng với thông báo lỗi.

Test giữ nguyên số hàng, thứ tự và giá trị nhãn. Cặp trùng, ngữ cảnh dùng chung,
độ dài văn bản và trường đáp án phụ trợ không phải điều kiện loại mẫu.

Không thay đổi văn bản, chuẩn hóa Unicode, lowercase hoặc tách từ ở giai đoạn này.
Cột `label` ánh xạ từ `is_impossible`: `0 = answerable`, `1 = unanswerable`.
Kiểu nullable integer bảo toàn giá trị thiếu nếu xuất hiện trong test.

## Kết quả trên dữ liệu hiện có

| Split | Trước | Sau | Loại | Nhãn 0 | Nhãn 1 |
|---|---:|---:|---:|---:|---:|
| Train | 28.454 | 28.454 | 0 | 19.238 | 9.216 |
| Validation | 3.814 | 3.814 | 0 | 2.653 | 1.161 |
| Test | 7.301 | 7.301 | 0 | 7.301 | 0 |

Không có hàng vi phạm quy tắc thiếu/rỗng đầu vào hoặc thiếu nhãn.
Các cột gốc được so sánh bằng Arrow sau khi lưu Parquet, bao gồm trường lồng nhau.
SHA-256 của ba file nguồn không đổi.

**Nhãn test vẫn cần xác minh.** Toàn bộ nhãn ghi trong file là `False`, trong khi
chú thích đáp án đều thiếu. Cột `label` chỉ chuyển đổi biểu diễn, không xác nhận
tính đúng đắn của nhãn. Giới hạn này được giữ trong metadata đầu ra.

## Đầu ra

Các file được lưu trong `data/processed/`:

- `train.parquet`, `validation.parquet`, `test.parquet`: giữ các cột gốc và thêm `label`.
- `cleaning_summary.csv`: số hàng trước/sau, nhãn và cờ cần kiểm tra chú thích.
- `cleaning_issues.csv`: split, vị trí dòng gốc tính từ 0, ID, lý do và hành động.
  Một dòng có nhiều lỗi có thể xuất hiện nhiều lần trong bảng này.
- `cleaning_manifest.json`: quy tắc, phiên bản thư viện, hash nguồn và hash đầu ra.

## Chạy phân tích

```powershell
.\.venv\Scripts\python.exe -m scripts.run_cleaning
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_cleaning.py -v
```

Notebook [02_Data_Cleaning.ipynb](../notebooks/02_Data_Cleaning.ipynb) trình bày
quy tắc và kết quả kiểm tra. Đường dẫn các split đã xử lý được khai báo trong
`PROCESSED_PATHS` tại `src/config.py`.
