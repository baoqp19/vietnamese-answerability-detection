# Cải tiến phân loại bằng chứng trên ngữ cảnh ngắn

Triển khai sau audit ngày 13/12/2026. Các baseline và kết quả 21 cấu hình cũ
vẫn được giữ nguyên để đối chiếu. Các lượt mới nằm trong
`results/metrics/improved/<UTC>/`, mô hình trong `models/improved/<UTC>/`.

## Dữ liệu bổ sung và độ tin cậy của nhãn

`src/augmentation.py` tạo hai nguồn riêng, chỉ từ train hoặc các sự kiện giả định:

- **Đoạn cắt từ train:** với nhãn answerable, giữ câu chứa nguyên văn gold answer,
  một câu lân cận mỗi phía và mọi content token trong câu hỏi từng xuất hiện ở
  đoạn gốc. Tìm vị trí đáp án bằng nội dung để xử lý offset nguồn bị lệch.
  Với nhãn unanswerable, giữ câu gần câu hỏi nhất và kế thừa nhãn gốc.
  Đây là nhãn kế thừa có kiểm tra cơ học, **không phải chú thích ngữ nghĩa mới
  đã được con người duyệt từng mẫu**. Dùng trọng số 0,5 để hạn chế ảnh hưởng.
- **Sự kiện kiểm soát:** các tổ chức/quốc gia giả định có một sự kiện rõ ràng;
  tạo câu hỏi đúng, thiếu thuộc tính, khác chủ đề, sai thực thể, thiếu thông tin
  hoặc phủ định. Mỗi mẫu có `evidence`, `rationale`, `verification`, `group`.
  Mẫu positive phải chứa chính xác bằng chứng đã khai báo. Có câu hỏi yes/no
  trả lời được từ câu phủ định, tránh đồng nhất phủ định với thiếu bằng chứng.

Train, dev và evaluation của sự kiện kiểm soát dùng tên thực thể khác nhau;
evaluation có biến thể cách hỏi riêng. Đây là bộ kiểm soát nhân tạo, không
thay thế tập test thực tế độc lập. Các ví dụ người dùng đã quan sát nằm trong
regression suite, bị loại khỏi augmentation theo hash cặp Q/C đã chuẩn hóa.

Dữ liệu xuất tại `data/interim/evidence_augmentation/<UTC>/`. Giữ `source_row`
và hash ngữ cảnh nguồn cho đoạn cắt. Không sửa `data/raw` hoặc `data/processed`.

## Biểu diễn và mô hình

`src/evidence.py` dùng TF-IDF word 1–2 gram, chuẩn hóa NFC và lowercase,
fit từ vựng/IDF trên dữ liệu huấn luyện. Mỗi mẫu có các khối sparse:

```text
[Q, C, phần TF-IDF câu hỏi có trong context,
 phần TF-IDF câu hỏi thiếu trong context, Q * C]
```

Bổ sung độ phủ token/content token, IDF coverage, cosine toàn đoạn/câu gần
nhất, bigram coverage và tín hiệu loại câu hỏi × bằng chứng. Toàn bộ đặc
trưng số được chặn trong [0,1]; không dùng tỷ lệ độ dài câu hỏi/ngữ cảnh thô.
Một chỉ báo kích thước context bị chặn (40 / (40 + số token)) chỉ dùng để
học cách tín hiệu bằng chứng thay đổi giữa đoạn ngắn và dài. Không gán nhãn
bằng một ngưỡng độ dài. Classifier vẫn là Logistic Regression chạy trên CPU.

Các tín hiệu từ vựng và kiểu câu hỏi là đặc trưng được học trọng số, không có
luật đổi nhãn riêng cho câu hỏi dân tộc, tên Việt Nam hay ví dụ người dùng.
Mô hình vẫn không phải hệ thống suy luận ngữ nghĩa hoàn chỉnh.

## Chọn cấu hình và kiểm chứng

`scripts.run_improved` chia **bên trong train** theo ngữ cảnh: 80% fit, 20%
chọn cấu hình/ngưỡng, seed 42; không có ngữ cảnh nguồn dùng chung hai phía.
Crops của mỗi phía chỉ tạo từ chính phía đó. Thử C = 0,3 / 1 / 3 và trọng số
sự kiện kiểm soát = 1 / 3; trọng số dữ liệu gốc = 1, crops = 0,5. Nhân đôi
trọng số controlled positive vì counterfactual negative có nhiều mẫu hơn.

Chọn cấu hình và ngưỡng bằng 0,7 × Macro-F1 ngữ cảnh gốc + 0,3 × Macro-F1
bộ ngắn nội bộ. Sau đó fit lại trên toàn bộ train và augmentation từ train.
Validation gốc dùng kiểm tra nghiệm thu; không tune lại ngưỡng trên đó.
Validation đã được xem trong lịch sử dự án nên không gọi là test độc lập.
Không đọc test khi huấn luyện/cải tiến.

Chỉ công bố khi **tất cả** điều kiện sau đạt:

- Macro-F1 validation không giảm quá 0,5 điểm phần trăm so với mô hình cũ.
- Recall lớp thiếu bằng chứng trên validation không thấp hơn mô hình cũ.
- Accuracy mỗi nhóm của evaluation kiểm soát đạt ít nhất 80%.
- Đúng ít nhất 14/16 regression đã quan sát và đúng cả ba ví dụ dân tộc.

Các điều kiện trên là tiêu chí nghiệm thu, không chứng minh độ tin cậy với
mọi câu tự do. Báo cáo cả precision, recall, FP/FN và support; không chỉ công
bố accuracy tổng hợp trên dữ liệu nhân tạo.

## Lệnh chạy và bảo toàn mô hình cũ

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_improved
# Chỉ công bố lượt đã qua toàn bộ điều kiện:
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_improved --publish-run results/metrics/improved/<UTC>
```

`selection.json` ghi cấu hình, ngưỡng, nguồn dữ liệu/hash, kết quả đối chứng,
các điều kiện và trạng thái đạt/trượt. Công bố kiểm tra lại hash artifact,
hash train/validation và model cũ đang hoạt động. Backup nguyên vẹn model và
metadata cũ tại `models/improved/<UTC>/previous_selected/` trước khi thay
`models/selected/`. Artifact sau serialize phải giữ nguyên điểm validation.

Demo mặc định dùng mô hình hiện tại; tên cấu hình hiển thị ở kết quả. Các
baseline vẫn có thể chọn riêng và không tự nhận những cải tiến mới.
Điểm xác suất chưa được kiểm định calibration. Điểm test cuối cùng vẫn chờ
gold đã xác minh, như giới hạn đã công bố của dự án.
