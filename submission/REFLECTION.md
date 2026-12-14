# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng: ChatGPT qua trợ lý lập trình Pi.
- Mục đích sử dụng: trợ lý đặt câu hỏi theo checkpoint, giải thích cách đọc lỗi pytest, gợi ý cú pháp NumPy, áp dụng các đoạn mã tôi gửi và chạy lệnh kiểm thử. Trợ lý cũng chép số đo từ JSON kết quả, ghi lại các dự đoán và nhận xét tôi cung cấp, rồi đối chiếu các nhận xét với mã nguồn và kết quả chạy.

## 2. Kiểm chứng độc lập

- Tôi đối chiếu bằng tay ví dụ 8 mẫu của CP1: có 3 dương tính đúng trong 6 mẫu dương, nên Recall tổng bằng 0,50. Hai lát cắt có mẫu có Recall 1,00 và 0,25; bỏ qua lát cắt rỗng thì macro Recall bằng 0,625. Các giá trị này khớp với test công khai. Trợ lý chạy bộ test đầy đủ (25/25 đạt) và chạy pipeline để đối chiếu số liệu trong báo cáo; tôi không tự chạy lại các lệnh đó.
