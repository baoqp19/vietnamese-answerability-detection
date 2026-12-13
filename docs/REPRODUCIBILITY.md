# Tái lập và xác minh dự án

## Cập nhật mô hình bằng chứng ngày 13/12/2026

Luồng mới: `python -X utf8 -m scripts.run_improved`, sau đó
`python -X utf8 -m scripts.run_improved --publish-run results/metrics/improved/<UTC>`
chỉ khi lượt đó qua mọi điều kiện nghiệm thu. Mô hình cũ được backup trước
khi thay; suite baseline không tự ghi đè mô hình cải tiến. Xem đầy đủ nguồn
nhãn, quy trình split và các giới hạn tại [EVIDENCE_IMPROVEMENT.md](EVIDENCE_IMPROVEMENT.md).
98 kiểm thử đã đạt; notebook 07 dùng artifact của suite lịch sử,
notebook 08 đọc metadata cạnh model hiện tại để lấy đúng kết quả.

## Môi trường

Dùng Python 3.11 hoặc 3.12. Lần khôi phục/xác minh ngày 11/12/2026 dùng
Python 3.12.14, pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, pyarrow
26.0.1, underthesea 9.5.0, Streamlit 1.67.0. Các lượt full lịch sử dùng
Python 3.12.0; phiên bản từng lượt nằm trong manifest, không sửa hồi tố.

Từ thư mục gốc:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
.\.venv\Scripts\python.exe -X utf8 -m pip check
```

`requirements-lock.txt` chốt các phiên bản cho môi trường Windows. Một số
package như pywinpty dành riêng cho Windows; không coi lock này là lock đa nền tảng.

## Khôi phục .venv hỏng

Nếu gặp `No Python at ...`, cung cấp đường dẫn Python thật trên máy:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1 -PythonExecutable "C:\duong-dan-Python312\python.exe" -Repair
```

Thay đường dẫn ví dụ bằng interpreter đã cài. Script kiểm tra phiên bản trước
khi sửa, lưu `pyvenv.cfg.before-repair`, cập nhật đường dẫn interpreter và giữ
các package hiện có. Chỉ sửa tại chỗ bằng cùng phiên bản minor (3.12 → 3.12).
Nếu đổi 3.11 ↔ 3.12, đổi tên `.venv` để giữ bản cũ rồi tạo môi trường mới.
`-SkipInstall` dùng khi các package đã có đủ; sau đó vẫn cần chạy `pip check`
và tests. Thông báo `Environment ready` chỉ xác nhận interpreter chạy được.

## Quy trình từ dữ liệu gốc

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.inspect_data
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_eda
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_cleaning
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_preprocessing --variants raw normalized lowercase segmented segmented_lowercase
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_baseline
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_experiments --smoke
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_experiments
.\.venv\Scripts\python.exe -X utf8 -m scripts.analyze_results
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_test
```

Các bản preprocessing xuất ra phục vụ phân tích. Pipeline huấn luyện nhận
văn bản gốc từ processed và tự áp dụng preprocessing; không tách từ hai lần.
Chạy lại cleaning/preprocessing/train sẽ tạo lại sản phẩm cùng tên. Smoke
lưu riêng và không thay mô hình selected. Không chạy train nếu chỉ cần đọc
báo cáo hoặc dự đoán bằng artifact đang có.

| Đầu ra | Vị trí |
|---|---|
| EDA CSV, schema, manifest | `results/metrics/eda/` |
| Biểu đồ EDA | `results/figures/eda/` |
| Dữ liệu đã làm sạch | `data/processed/` |
| Các biến thể tiền xử lý | `data/interim/preprocessing/<variant>/` |
| So sánh 21 cấu hình | `results/metrics/experiments/` |
| Đối chứng và phân tích theo nhóm | `results/metrics/analysis/` |
| Pipeline dùng mặc định | `models/selected/pipeline.joblib` |
| Metadata của pipeline | `models/selected/selection.json` |
| Test từng lần chạy CLI | `results/metrics/final_test_runs/<UTC>/` |

`final_test/` giữ đánh giá lịch sử. CLI mặc định tạo thư mục UTC mới mỗi lần,
không sửa báo cáo cũ. API `evaluate_test()` vẫn từ chối thư mục đầu ra đã có
nội dung; người gọi API cung cấp thư mục mới cho mỗi đánh giá.
Các thư mục `final_test_runs/` được giữ cục bộ và gitignore để tránh lưu lặp
toàn bộ văn bản test sau mỗi lượt dự đoán; báo cáo lịch sử `final_test/`
vẫn được quản lý trong Git.

Khi có gold CSV xác minh, dùng `--labels`, `--label-source` và thư mục đầu ra
mới theo [EXPERIMENTS.md](EXPERIMENTS.md). Nhãn test vắng/null được hỗ trợ;
gold vẫn phải phủ đủ source_row, khớp nguyên văn Q/C, có cả hai lớp 0/1.

## Kiểm thử và đọc notebook

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 -m streamlit run demo/app.py
```

Notebook 01–03 xử lý dữ liệu; 04–06 minh họa baseline; 07–08 đọc kết quả
full và artifact đã train. Các notebook 02, 03, 05 có cell ghi lại sản phẩm
pipeline. Kernel `viquad-nlp` được script setup đăng ký trong `.venv`.

Các số 50/72/83 tests trong tài liệu chuyên đề thuộc các mốc phát triển cũ.
Ngày 11/12/2026, toàn bộ **90 tests đạt**, gồm các ca mới về test thiếu nhãn,
gold ngoài, chạy CLI lặp lại, tham số TF-IDF, báo cáo demo lệch artifact và
căn chỉnh phân tích lỗi. `pip check` không phát hiện xung đột dependencies.

Notebook 01, 07 và 08 đã được thực thi lại đầy đủ sau sửa đổi, không có output
lỗi trong cell. Đã tải lại 21 artifact thực nghiệm và artifact selected,
đối chiếu trên toàn bộ 3.814 hàng validation: nhãn giống hệt CSV lịch sử,
score khớp với rtol/atol 1e-12 và hash artifact không đổi. Bằng chứng tại
[artifact_verification.json](../results/metrics/analysis/artifact_verification.json).
CLI dự đoán và đánh giá test đã chạy thành công; lượt test hiện tại vẫn
ghi `awaiting_verified_labels` và không xuất metrics từ nhãn giả.

Manifest của các lượt train mới bổ sung hash file Python trong `src/` và
`scripts/`, giúp truy vết cả mã chưa commit. Manifest lịch sử được giữ nguyên.
Khác phiên bản Python hoặc thư viện có thể ảnh hưởng tái lập số thực; luôn
đối chiếu metrics, dự đoán và hash artifact thay vì chỉ so tên cấu hình.
