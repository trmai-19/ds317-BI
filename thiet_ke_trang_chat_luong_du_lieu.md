# Thiết kế trang Chất lượng dữ liệu OULAD

Trang **Chất lượng dữ liệu** cho thấy điểm thay đổi thế nào sau làm sạch, quy tắc nào còn tỷ lệ vi phạm cao và điểm trước/sau thay đổi ra sao qua các kỳ mở.

## Bố cục

| Khu vực | Nội dung |
|---|---|
| Đầu trang | Tiêu đề, mục đích đối chiếu và bộ lọc chung. |
| Sáu thẻ | Đầy đủ, Duy nhất, Hợp lệ, Nhất quán, Kịp thời và Chính xác. Mỗi thẻ dùng `rule_mean` và có điểm Trước, điểm Sau, chênh lệch theo điểm phần trăm và độ phủ hai phía. |
| Biểu đồ | So sánh sáu khía cạnh, vi phạm còn lại sau làm sạch và xu hướng theo kỳ mở. |

Dùng nền lavender nhạt và các khung trắng mờ như trang Tổng quan. Trong biểu đồ đường, **Trước làm sạch** dùng nét đứt màu tím than và điểm tròn rỗng, **Sau làm sạch** dùng nét liền tím sáng và điểm hình thoi.

## Slicer và phạm vi áp dụng

| Slicer | Mặc định | Áp dụng |
|---|---|---|
| **Bảng nguồn** | Tất cả bảng | Áp dụng cho sáu thẻ và cả ba biểu đồ. |
| **Kỳ mở** | Tất cả kỳ mở | Lọc sáu thẻ, biểu đồ so sánh và biểu đồ vi phạm còn lại. Biểu đồ xu hướng giữ các kỳ có mã thời gian và đánh dấu kỳ đang chọn. |
| **Khía cạnh theo kỳ** | Duy nhất khi đo được | Chọn khía cạnh trong biểu đồ xu hướng. Danh sách giới hạn ở khía cạnh có điểm theo kỳ với bảng đang chọn. |

Khi phạm vi lọc thiếu dữ liệu, biểu đồ hiện thông báo tương ứng.

## Biểu đồ và cách đọc

| Biểu đồ | Loại | Ý nghĩa |
|---|---|---|
| **So sánh sáu khía cạnh** | Thanh ngang cặp Trước/Sau theo khía cạnh | Tỷ lệ điểm trên thang 0–100%. Tooltip cho biết độ phủ và số quy tắc có điểm. Dùng thẻ chênh lệch để đọc các mức thay đổi nhỏ gần 100%. |
| **Vi phạm còn lại sau làm sạch** | Tối đa sáu thanh ngang, xếp theo tỷ lệ vi phạm giảm dần | Mỗi thanh lấy số vi phạm sau làm sạch chia số đơn vị đã đo của quy tắc đó. Tooltip hiển thị tên đầy đủ, bảng nguồn, số vi phạm và mẫu số. |
| **Diễn biến qua các kỳ mở** | Hai đường có điểm đánh dấu | So sánh điểm trước/sau qua các kỳ được ghi nhận trong báo cáo. Kỳ thiếu phép đo để trống. |

Khi thiếu nguồn tham chiếu độc lập, thẻ **Chính xác** dùng trung bình đều các phép đối chiếu nội bộ có điểm trong phạm vi chọn. Ba phép đối chiếu xét lịch sử học, bằng chứng bài nộp và kết quả chuyển điểm. **Kịp thời** xét đăng ký trước hoặc vào ngày khai giảng (ngày 0) và bài nộp trước hoặc vào hạn theo lịch đánh giá.

## Nguồn số liệu

| Tệp | Sử dụng |
|---|---|
| `scorecard_comparison.csv` | Sáu thẻ và điểm gộp toàn bộ kỳ mở. Accuracy theo đối chiếu nội bộ có `accuracy_basis=internal_reference`. |
| `scorecard_comparison_by_presentation.csv` | Sáu thẻ khi lọc kỳ và biểu đồ xu hướng. |
| `comparison.csv` và `comparison_by_presentation.csv` | Số vi phạm và số đơn vị đã đo của các quy tắc chính. |
| `internal_reference_comparison.csv` và `internal_reference_comparison_by_presentation.csv` | Số liệu từng phép đối chiếu. Dashboard dùng các tệp này để tính Accuracy khi đọc báo cáo cũ. |

App đọc cùng bộ CSV trong `data/quality/` ở cả máy local và bản deploy. Script đo trước/sau tự cập nhật thư mục này khi hoàn tất. Xem [lệnh đo lại](README.md).
