# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604117
- **Họ và tên:** Nguyễn Văn Minh
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ tăng ảo, không phản ánh khả năng tổng quát thật. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng, Recall ban ngày giảm. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lượng thông tin gần với 24 khung (thực chất là số cảnh đứng sau chúng), không phải 360 mẫu độc lập. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Cách thứ hai: thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (Targeted DR) cho Recall đêm mưa tốt hơn rõ rệt. Nhiễu rất rộng gần như không cải thiện, thậm chí làm giảm F1 ban ngày. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Theo dõi `day_clear_recall` trên tập kiểm định thật, đi kèm `day_clear_f1` làm chỉ số bảo vệ chính, với ngưỡng tụt tối đa `max_day_drop = 0.04` (4 điểm phần trăm). |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 95,00%, đêm mưa `night_rain` = 55,00%, `macro_recall` = 86,67%.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 90,91%, độ thổi phồng `optimism_gap` = +35,91 điểm phần trăm.
- Recall tổng thể gộp các ca dương tính từ mọi lát cắt, nên nhóm có nhiều ca dương tính như `day_clear` chi phối kết quả. Trên tập chia theo cảnh, Recall tổng vẫn đạt 87,91% dù `night_rain` chỉ đạt 55,00%. Chia theo khung còn đưa các khung cùng cảnh vào cả train và validation: chúng chia sẻ nền `scene_bg` với một ít nhiễu (`data/generate.py`), nên mô hình có thể dựa vào ngữ cảnh đã gặp thay vì tổng quát sang cảnh mưa mới. Cả 432 khung validation của bản chia theo khung thuộc cảnh trùng với train, và Recall đêm mưa tăng ảo lên 90,91% (`results/fig_cp1_slices.png`).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Qua cổng Label Trust: 456/640 (71,25%). |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 184 (61 / 61 / 62) | Precision mẫu sạch trên tập kiểm tay = 100% (42/42 mẫu được giữ). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 134 (22 rò rỉ, 112 gần trùng) | Còn 322 mẫu; chọn 140 mẫu theo ngân sách. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,27 | So với 852 lượt danh nghĩa. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 24,22%, khoảng cách chuẩn L2 `mean_l2_gap` = 9,457637.

| Cấu hình | Recall đêm mưa | Recall ban ngày |
|---|---:|---:|
| `real_only` | 55,00% | 95,00% |
| `raw_sim` | 45,00% | 52,22% |
| `wide_dr` | 78,33% | 93,89% |
| `targeted_dr` | 96,67% | 92,22% |

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,20; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0` điểm phần trăm): 0,30; 0,45; 0,65; 0,85.
- Ngưỡng quyết định sau hiệu chuẩn `calibrated_threshold` = 0,65 (FPR ban ngày = 2,78%), sai số hiệu chuẩn `ECE` = 0,039799.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): Recall đêm mưa = 55,00%, F1 ban ngày = 96,61%.
  - Trộn bừa chưa lọc (`α = 0,30`): Recall đêm mưa = 45,00%, F1 ban ngày = 71,71%.
  - `det-v2` đã lọc + Targeted DR tại `α*`, trước hiệu chuẩn ngưỡng: Recall đêm mưa = 95,00%, F1 ban ngày = 93,11%. Sau hiệu chuẩn ngưỡng (`candidate_v2.json`): Recall đêm mưa = 91,67%, F1 ban ngày = 92,44%.
- Đường `corrupted_synth_test_recall` không phải thước đo phát hành: 240/300 mẫu của tập kiểm tra này lấy từ chính nguồn tổng hợp đưa vào huấn luyện khi `α > 0`. Nó vừa ưu tiên phân phối dữ liệu sinh vừa tái sử dụng mẫu huấn luyện. Chẳng hạn, đường này đạt 98,75% tại `α = 0,65`, nhưng tỷ lệ đó bị loại vì F1 ban ngày trên tập thật chỉ còn 88,22%, dưới mức tối thiểu 92,61%. Quyết định phải dựa trên tập thật chia theo cảnh.
- **B1 — `optimism_gap` (`starter/audit.py`):** phép trừ cũ đổi dấu của chênh lệch, khiến Recall tăng ảo được báo thành chênh lệch âm.
- **B2 — `box_area` (`starter/label_trust.py`):** nhân hai cạnh âm có thể cho diện tích dương dù hộp không hợp lệ; IoU và quyết định lọc nhãn vì thế có thể sai.
- **B3 — `channel_mean_std` (`starter/sim_adapt.py`):** gộp mọi kênh thành một trung bình và độ lệch chuẩn khiến bước thích nghi miền không hiệu chỉnh đúng dịch tâm và thang đo riêng từng kênh.
- **B4 — `expected_calibration_error` (`starter/mixing.py`):** cho các bin không rỗng trọng số như nhau làm bin ít mẫu ảnh hưởng quá mức; test cho ECE sai 0,55 thay vì 0,23. Điều này làm sai chỉ số báo cáo, không trực tiếp đổi ngưỡng trong pipeline này vì ngưỡng được quét theo F1 đêm mưa và FPR ban ngày.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

### Đối chiếu 5 dự đoán

| # | Kết quả đo | Đối chiếu |
|---|---|---|
| 1 | Recall đêm mưa 55,00% khi chia theo cảnh, 90,91% khi chia theo khung. | Khớp: mức tăng 35,91 điểm phần trăm đi kèm rò rỉ cảnh, không chứng minh khả năng tổng quát sang cảnh mới. |
| 2 | Trộn chưa lọc: Recall đêm mưa 55,00% → 45,00%; Recall ban ngày 95,00% → 71,11%. | Khớp về chiều giảm ban ngày, lệch ở nhóm đêm mưa. Đối chứng trộn cả dữ liệu sinh chưa lọc nhãn lẫn sim chưa thích nghi miền, nên không tách được tác động của từng nguồn. |
| 3 | ESS khi oversample ×15: 215,27 trên 852 lượt danh nghĩa của cả tập huấn luyện. | Khớp: lặp dữ liệu thay đổi trọng số nhưng không tạo thêm khung độc lập. |
| 4 | Recall đêm mưa: chỉ dùng dữ liệu thật 55,00%, Wide DR 78,33%, Targeted DR 96,67%. | Targeted DR tốt hơn như dự đoán, nhưng Wide DR cũng cải thiện rõ, trái với dự đoán rằng nó gần như không giúp. |
| 5 | Với `α = 0,85`, Recall và F1 ban ngày còn 84,44% và 82,61%, so với 95,00% và 96,61% ở baseline. | Cả hai chỉ số đều cảnh báo suy giảm nhóm ban ngày; `α = 0,85` bị loại. |

Tôi đã đánh giá quá cao lợi ích của việc tăng lượng dữ liệu đêm mưa. Nguồn tổng hợp có thể đưa thêm nhiễu nhãn và bản gần trùng, còn sim thô bị lệch miền. Đối chứng chưa tách riêng các nguyên nhân đó, nhưng đủ để bác bỏ giả định rằng cứ trộn thêm là Recall đêm mưa sẽ tăng.

### Kiểm định trước khi phát hành `det-v2` ở Day 28

1. Giữ riêng tập log thật theo `scene_id`, chưa dùng để chọn `α` hoặc ngưỡng. Kiểm tra cảnh trùng và mẫu tổng hợp gần trùng trước khi chấm; báo khoảng tin cậy bằng bootstrap theo cảnh (ít nhất 1.000 lần lặp).
2. Áp dụng cổng phát hành riêng cho Recall đêm mưa và F1/Recall ban ngày, đồng thời báo precision và FPR ban ngày. Phải kiểm lại cổng ở ngưỡng thực tế: trên validation hiện tại, tại ngưỡng 0,65, F1 và Recall ban ngày đã giảm lần lượt 4,17 và 6,67 điểm phần trăm so với baseline. Không nên coi ứng viên đã qua cổng 4 điểm phần trăm chỉ vì tỷ lệ `α*` đạt ở bước quét trước hiệu chuẩn.
3. Kiểm tra độ ổn định của ngưỡng qua ít nhất 5 cách chia theo cảnh trong dữ liệu phát triển; chốt ngưỡng trước khi chấm trên tập giữ riêng. Đo ECE trên dữ liệu thật và thêm cảnh mưa ban ngày hoặc mức che khuất mới để kiểm tra ngoài phân phối.
4. Phát lại log và chạy kiểm định vòng kín trước khi triển khai. Sau đó chạy song song `det-v2` và `v1` ở chế độ chỉ ghi log, không điều khiển robot; so sánh lỗi theo điều kiện thời tiết trước khi bật `det-v2`.
