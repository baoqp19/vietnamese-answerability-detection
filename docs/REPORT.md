# Báo cáo tổng hợp: Phân loại khả năng trả lời tiếng Việt

**Bản lịch sử của suite 21 cấu hình.** Mô hình demo đã được thay ngày
13/12/2026 bằng `evidence_logreg_v1`, sau kiểm chứng validation và ngữ cảnh ngắn.
Macro-F1 mới 59,03%, Recall lớp 1 48,66%. Xem
[cải tiến bằng chứng](EVIDENCE_IMPROVEMENT.md) và phần cập nhật trong README;
các bảng phía dưới giữ nguyên để đối chiếu với baseline lịch sử.

Ngày cập nhật: 11/12/2026. Báo cáo tổng hợp thí nghiệm full ngày 01/12/2026
và phân tích bổ sung trên dự đoán đã lưu; không thay đổi nhãn hoặc chọn lại mô hình.

## 1. Bài toán và câu hỏi nghiên cứu

Đầu vào là cặp câu hỏi/ngữ cảnh tiếng Việt. Nhãn 0 nghĩa là có thể trả lời
từ ngữ cảnh; nhãn 1 nghĩa là thiếu bằng chứng trả lời. Hệ thống không sinh
đáp án và không dùng kiến thức ngoài ngữ cảnh.

Các câu hỏi nghiên cứu:


1. NB, Logistic Regression và Linear SVM khác nhau thế nào trên cùng TF-IDF?
2. Chuẩn hóa, lowercase, tách từ và biểu diễn văn bản ảnh hưởng ra sao?
3. Các đặc trưng quan hệ Q/C có cải thiện so với ghép hai vector văn bản?
4. Chọn ngưỡng thay đổi mức bỏ sót và báo động sai như thế nào?


## 2. Bối cảnh nghiên cứu

[Rajpurkar, Jia và Liang (2018)](https://aclanthology.org/P18-2124/)
đưa các câu hỏi không trả lời được nhưng có hình thức giống câu hỏi có đáp án
vào SQuAD, nhấn mạnh yêu cầu nhận biết khi đoạn văn không hỗ trợ câu trả lời.
Điều này là cơ sở để xem answerability là một đầu ra cần đánh giá riêng.

[Nguyen và cộng sự (2022)](https://arxiv.org/abs/2203.11400)
giới thiệu UIT-ViQuAD 2.0 trong ViMRC/VLSP 2021, mở rộng đọc hiểu tiếng Việt
với câu hỏi không trả lời được. Nghiên cứu đó đánh giá hệ thống đọc hiểu
trích xuất; dự án này thu hẹp sang phân loại nhị phân bằng học máy truyền thống.
Không so trực tiếp Macro-F1 phân loại ở đây với F1/Exact Match trích xuất đáp án.

[Dataset card của bản phân phối](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0/blob/main/README.md)
ghi các split 28.454/3.814/7.301 mẫu. Mọi kết luận về chất lượng nhãn trong
báo cáo dựa trên kiểm tra file cục bộ, không chỉ dựa vào mô tả dataset card.

## 3. Dữ liệu và phương pháp

| Split | Số mẫu | Nhãn 0 ghi trong file | Nhãn 1 ghi trong file | Vai trò |
|---|---:|---:|---:|---|
| Train | 28.454 | 19.238 | 9.216 | Fit transformer và classifier |
| Validation | 3.814 | 2.653 | 1.161 | Chọn cấu hình và ngưỡng |
| Test | 7.301 | 7.301 | 0 | Chỉ dự đoán; chưa có gold xác minh |

Train/validation không có đầu vào thiếu/rỗng hoặc cặp Q/C trùng nhau giữa
hai split. Test có 110 cặp dư, dùng chung 449 ngữ cảnh và 2 cặp Q/C với train.
Chi tiết cùng bằng chứng tái lập nằm trong [EDA.md](EDA.md) và
[manifest EDA](../results/metrics/eda/eda_manifest.json).

Chỉ dùng `question` và `context` làm đặc trưng. Một từ vựng dùng chung được
fit trên các văn bản train, transform riêng Q/C rồi ghép sparse. ID, title,
answers và plausible_answers không đi vào classifier. Đặc trưng quan hệ
gồm 11 thống kê độ dài, overlap, cosine toàn đoạn và cosine câu gần nhất;
scaler và IDF chỉ học từ train.

21 cấu hình giữ nguyên split, seed 42 và có mốc đối chiếu rõ ràng.
Macro-F1 là tiêu chí chọn chính, sau đó F1 lớp 1 và Recall lớp 1. Ngưỡng
được chọn bằng grid trên validation, sau đó lưu cùng pipeline. Hai probe
chỉ Q hoặc chỉ C dùng chẩn đoán và không được chọn làm mô hình chính.
Chi tiết tại [EXPERIMENTS.md](EXPERIMENTS.md).

## 4. Kết quả và diễn giải đối chứng

### Thuật toán trên cùng đặc trưng, ngưỡng mặc định

| Thuật toán | Accuracy | Macro-F1 | F1 lớp 1 |
|---|---:|---:|---:|
| MultinomialNB | 69,43% | 41,06% | 0,17% |
| Logistic Regression | 68,30% | 44,85% | 8,89% |
| Linear SVM | 63,63% | 50,09% | 24,08% |

NB có Accuracy cao nhưng gần như không phát hiện lớp 1 ở ngưỡng mặc định.
SVM phát hiện lớp 1 tốt hơn trong so sánh này, đi kèm Accuracy thấp hơn.
Không dùng Accuracy đơn lẻ để chọn phương pháp cho bài toán thiếu bằng chứng.

### Tác động cấu hình ở ngưỡng mặc định

| Cấu hình | Macro-F1 | Mốc đối chiếu | Chênh lệch (điểm %) |
|---|---:|---|---:|
| normalized unigram Logistic Regression | 44,85% | Mốc gốc | — |
| raw | 44,77% | Mốc gốc | -0,08 |
| lowercase | 44,98% | Mốc gốc | +0,13 |
| segmented | 44,57% | Mốc gốc | -0,28 |
| segmented + lowercase | 44,80% | segmented | +0,23 |
| BoW | 49,08% | Mốc gốc | +4,23 |
| word 1–2 gram | 44,14% | Mốc gốc | -0,71 |
| char 3–5 gram | 43,90% | Mốc gốc | -0,95 |
| Thêm quan hệ | 48,69% | Mốc gốc | +3,84 |
| class_weight=balanced | 49,89% | Mốc gốc | +5,04 |

Tách từ/lowercase không tạo cải thiện lớn trong thiết lập này. Không kết luận
chúng vô ích nói chung: hiệu quả phụ thuộc mô hình và biểu diễn. BoW tốt hơn
ở ngưỡng mặc định, nhưng sau chọn ngưỡng có Macro-F1 50,24%, thấp hơn TF-IDF
baseline 51,75%. Vì vậy kết luận về biểu diễn phải ghi rõ ngưỡng so sánh.

Logistic Regression C=10 có Macro-F1 mặc định 50,07%, nhưng sau chọn ngưỡng
đạt 51,28%, vẫn thấp hơn baseline đã chọn ngưỡng. Với NB, alpha=0,1 đạt
48,60% sau chọn ngưỡng, so với 47,24% ở alpha=1; alpha=10 đạt 41,02%.
Các giá trị này chỉ là so sánh validation, chưa kèm kiểm định độ bất định.

### Mô hình chọn và đánh đổi ngưỡng

| Cấu hình | Accuracy | Macro-F1 | Recall lớp 1 | F1 lớp 1 |
|---|---:|---:|---:|---:|
| Baseline, ngưỡng 0,5 | 68,30% | 44,85% | 5,08% | 8,89% |
| Baseline, chọn ngưỡng | 59,65% | 51,75% | 31,52% | 32,23% |
| Quan hệ, ngưỡng 0,5 | 67,99% | 48,69% | 10,94% | 17,22% |
| Quan hệ, ngưỡng 0,375 | 62,14% | 56,15% | 41,34% | 39,93% |

`relation_logreg` ở ngưỡng 0,375 được chọn. So với baseline đã chọn ngưỡng,
Macro-F1 tăng 4,39 điểm %. So với baseline cũ ngưỡng 0,5, FN giảm từ 1.102
xuống 681 và FP tăng từ 107 lên 763. Đây là đánh đổi cụ thể, không phải
cải thiện mọi chỉ số. Biến thể quan hệ + balanced có Recall 47,55% nhưng
Macro-F1 55,81%, nên không thắng theo quy tắc lựa chọn đã định.

## 5. Phân tích lỗi theo nhóm

[Bảng thống kê](../results/metrics/analysis/validation_slices.csv) được tạo
từ dự đoán full đã đối chiếu văn bản, nhãn thật và source_row với validation.
Mỗi chiều phân nhóm phủ đủ 3.814 mẫu, gồm tổng cộng 681 FN và 763 FP.

| Nhóm độ dài context | Số mẫu | Mẫu lớp 1 | FN | Recall lớp 1 |
|---|---:|---:|---:|---:|
| 0–500 ký tự | 52 | 12 | 8 | 33,33% |
| 501–1.000 ký tự | 3.071 | 924 | 533 | 42,32% |
| Trên 1.000 ký tự | 691 | 225 | 140 | 37,78% |

Nhóm ngắn chỉ có 12 mẫu lớp 1 nên ước lượng còn bất ổn. Không kết luận
độ dài gây lỗi từ tương quan này. Với quy tắc nhận dạng câu hỏi theo từ khóa,
nhóm cách thức có Recall 29,81% (104 mẫu lớp 1, 73 FN), nhóm thời gian có
Recall 30,19% (53 mẫu lớp 1, 37 FN). Đây là các nhóm đáng đọc kỹ khi cải tiến.

Quy tắc nhận dạng là quy tắc từ vựng theo thứ tự ưu tiên trong `src/analysis.py`;
mỗi câu hỏi thuộc đúng một nhóm. Chúng không phải chú thích ngữ nghĩa hoặc
phân loại nguyên nhân lỗi. Các ví dụ FN/FP đã diễn giải thủ công và truy vết
được nằm trong [EXPERIMENTS.md](EXPERIMENTS.md).

## 6. Hạn chế và trạng thái nghiệm thu

- Cùng validation được dùng để chọn mô hình/ngưỡng; điểm sau lựa chọn có thể lạc quan.
- Chưa có gold test xác minh nên chưa có ước lượng cuối cùng độc lập.
- Đặc trưng chủ yếu dựa trên từ vựng và tương đồng, chưa kiểm tra quan hệ ngữ nghĩa đầy đủ.
- Xác suất chưa được kiểm định calibration; SVM chỉ có margin.
- Phân tích lỗi theo nhóm chưa có khoảng tin cậy; các nhóm ít mẫu cần thận trọng.
- Train/test có phần giao ngữ cảnh và cặp Q/C, cần công bố giới hạn khi có gold test.

| Yêu cầu PRD | Trạng thái |
|---|---|
| FR-01 đến FR-07 | Đã có mã, notebook, cấu hình và kết quả tương ứng |
| FR-08: validation và phân tích lỗi | Đã triển khai |
| FR-08: đánh giá test cuối cùng | Chờ gold test xác minh |
| FR-09: CLI/API/demo | Đã triển khai, kiểm thử giao diện bằng AppTest |

Để hoàn tất đánh giá độc lập: chốt artifact/ngưỡng, lấy gold từ nguồn có thẩm
quyền, căn chỉnh Q/C và vị trí hàng, đánh giá một lần ở thư mục mới, công bố
metrics cùng hash dữ liệu/mô hình và giới hạn giao nhau. Nếu chưa lấy được
gold, phải bàn giao với trạng thái FR-08 chưa hoàn tất; không lấy điểm
validation hoặc nhãn dự đoán thay cho test gold.

## 7. Tái lập

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) ghi môi trường, lệnh chạy, kiểm thử
và cách sửa `.venv`. [ablation.csv](../results/metrics/analysis/ablation.csv)
giữ toàn bộ so sánh số liệu, bao gồm cả ngưỡng mặc định và sau chọn ngưỡng.
Manifest phân tích ghi hash dữ liệu, dự đoán, báo cáo nguồn và mã phân tích.
