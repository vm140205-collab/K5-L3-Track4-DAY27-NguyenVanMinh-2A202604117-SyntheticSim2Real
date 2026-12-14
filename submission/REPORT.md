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
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): _(điền)_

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
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? _(điền)_
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? _(điền)_

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): _(điền)_
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: _(điền)_
