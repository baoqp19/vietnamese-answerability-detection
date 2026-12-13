# Kiểm tra demo ngày 13/12/2026

Mô hình `evidence_logreg_v1` vẫn sai nhiều trên câu ngắn thông thường, nhất là
câu có đủ bằng chứng. Chạy trực tiếp artifact và chạy form Streamlit bằng
AppTest đều tái hiện được hai lỗi người dùng gửi. HTTP health của demo trả 200.

## Artifact và cách chạy

- SHA256: `e28a9c39e6f79c2758330671beb30c5daddb0114cb3aa24584d9cc90a1e400f1`.
- Ngưỡng giữ nguyên: 0,375. Không fit, không chọn lại ngưỡng, không thay model.
- Chạy: `.\.venv\Scripts\python.exe -X utf8 -m scripts.review_demo_cases`.
- Báo cáo cục bộ: `results/metrics/manual_review/20261213T082549215935Z/`.
- Trong đó có `predictions.csv`, `predictions.json`, `summary.json`,
  `failure_traces.json`, `ui_verification.json`, `diagnostic_variants.json`.

## Hai ví dụ người dùng

| Câu hỏi | Ngữ cảnh | Kết luận đúng | Dự đoán hiện tại |
|---|---|---|---|
| Chủ nhật thư viện có mở cửa không | Thư viện mở cửa lúc 7 giờ và đóng cửa lúc 18 giờ. Chủ nhật nghỉ | Có đủ bằng chứng: không mở cửa | Thiếu bằng chứng, điểm lớp này 88,7% |
| Nam mua bao nhiêu cuốn sách | Nam mua hai cuốn sách ở nhà sách gần trường | Có đủ bằng chứng: hai cuốn | Thiếu bằng chứng, điểm lớp này 55,1% |

Câu có thể trả lời bằng **không** vẫn thuộc lớp có đủ bằng chứng.
Các điểm trên chưa được hiệu chỉnh xác suất; không phải độ đúng của kết luận.

## Kết quả chẩn đoán mới

64 ví dụ viết tay mới và 2 ví dụ người dùng, nhãn được đọc theo ngữ cảnh.
Không có cặp câu hỏi/ngữ cảnh trùng chính xác sau chuẩn hóa với train gốc,
train crops hoặc train controlled của lần huấn luyện đã công bố.

| Nhóm | Đúng / tổng |
|---|---:|
| Hai ví dụ người dùng | 0/2 |
| Đủ bằng chứng, hỏi trực tiếp | 3/8 |
| Đủ bằng chứng, diễn đạt khác/số viết bằng chữ | 0/8 |
| Thiếu thuộc tính cần hỏi | 8/8 |
| Sai thực thể | 8/8 |
| Khác chủ đề | 8/8 |
| Phủ định nhưng chưa cung cấp đáp án thật | 7/8 |
| Có phủ định nhưng vẫn trả lời được | 1/8 |
| Nhiều câu có thông tin gây nhiễu | 6/8 |
| **Tổng ví dụ mới** | **41/66 (62,12%)** |

Trong 30 câu đủ bằng chứng, chỉ nhận ra 7 câu (23,33%); 23 câu bị báo thiếu.
Trong 36 câu thiếu bằng chứng, nhận đúng 34 câu (94,44%). Macro-F1 là 54,51%.
Mô hình đang nghiêng mạnh về lớp thiếu bằng chứng trên bộ này.
16 regression cũ được chạy riêng, vẫn đúng 14/16.

Đây là bộ chẩn đoán có chủ đích, nhỏ, không phải lấy mẫu ngẫu nhiên để ước lượng
độ chính xác thực tế. Sau khi đã xem kết quả, chỉ nên dùng làm regression.
Điểm 557/558 trước đó đo trên mẫu sinh từ ít cấu trúc tương tự dữ liệu bổ sung;
khác tên thực thể chưa đủ để kiểm tra khả năng hiểu nhiều cách diễn đạt.
98 kiểm thử phần mềm đạt cũng không bảo đảm chất lượng ngữ nghĩa của mô hình.

## Nguyên nhân có bằng chứng

1. **Số viết bằng chữ bị bỏ sót ở các đặc trưng số.** `has_number`,
   `has_count_evidence` trong `src/evidence.py` nhận chữ số bằng `\d+`.
   Với câu hỏi của Nam giữ nguyên, đổi duy nhất `hai` thành `2` trong ngữ cảnh
   làm điểm thiếu bằng chứng giảm từ 55,07% xuống 3,74%, nhãn chuyển sang đúng.
   TF-IDF vẫn có thể thấy từ `hai`, nhưng mô hình chưa xử lý nhất quán hai biểu
   diễn của cùng số lượng.
2. **Bỏ sót dạng có…không.** Pattern `yes_no` có `có phải`, `đúng không`,
   `hay không`, `phải không`, thiếu dạng `có … không`. Câu thư viện bị xếp
   `other`; chữ `không` cuối câu hỏi còn bị ghi nhận như phủ định. Với ngữ cảnh
   `Thư viện không mở cửa vào Chủ nhật.`, câu hỏi `có mở cửa không` cho điểm
   thiếu bằng chứng 96,76%, còn `có mở cửa hay không` cho 26,96% và nhãn đúng.
3. **Đặc trưng độ ngắn vẫn ảnh hưởng lớn.** Đã bỏ tỷ lệ độ dài thô nhưng còn
   `bounded_context_size` và các tương tác của nó. Phân rã điểm tuyến tính
   của hai ví dụ cho thấy các đặc trưng này đóng góp mạnh về lớp thiếu bằng
   chứng. Chặn miền số về [0,1] chưa loại bỏ việc học tắt theo độ dài.
   Đây là phân rã điểm, không phải chứng minh nhân quả riêng từng đặc trưng.
4. **Dữ liệu bổ sung và bộ nghiệm thu còn hẹp.** `controlled_facts` tập trung
   tổ chức giả định, số thành viên, năm thành lập, trụ sở và người phụ trách;
   mẫu số lượng dùng chữ số. Các câu sinh và cách hỏi còn tương tự nhau giữa
   train/evaluation. Nhóm dương tính đạt điểm cao trong bộ này nhưng sai nhiều
   khi chuyển sang mua sách, phương tiện, nguyên nhân, màu sắc và giờ mở cửa.

## Căn cứ cho lần sửa tiếp

- Bổ sung số viết bằng chữ, giờ/ngày, hỏi có…không, cách trả lời phủ định và
  câu diễn đạt lại; kiểm tra cả câu đủ và thiếu bằng chứng theo cặp tối thiểu.
- Xử lý số và kiểu câu hỏi là đặc trưng hỗ trợ, không dùng luật ép nhãn cho
  hai ví dụ đã thấy. Mô hình đã fit cần huấn luyện lại khi thay schema đặc trưng.
- So sánh cấu hình bỏ hoàn toàn đặc trưng độ dài với cấu hình có chúng trên
  holdout, đồng thời kiểm tra validation dài. Không chọn cấu hình bằng 66 câu này.
- Chia holdout theo họ cấu trúc/cách diễn đạt, ngoài chia theo thực thể.
- Điều kiện công bố cần giới hạn riêng tỷ lệ bỏ sót câu có bằng chứng, các cặp
  số bằng chữ/chữ số, có…không, phủ định có đáp án và nhiễu chéo thực thể.
  Không chỉ tối ưu một điểm chung hoặc tăng ngưỡng để làm đúng ví dụ đã thấy.

Lần kiểm tra này chưa khắc phục model. Demo tiếp tục dùng artifact được ghi ở trên.
