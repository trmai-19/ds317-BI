# Thiết kế trang Chất lượng dữ liệu OULAD

Trang **CLDL** giúp trả lời ba câu hỏi. Chất lượng thay đổi thế nào sau clean? Quy tắc nào giải thích thay đổi? Phép đo nào còn vi phạm hoặc thiếu căn cứ? Thanh **DS317** bên trái có bốn tab **OVERVIEW**, **CLDL**, **Đánh giá mô hình** và **Dự đoán & cảnh báo**.

## Bố cục

| Khu vực | Nội dung |
|---|---|
| Đầu trang | Tiêu đề, mục đích đối chiếu và bộ lọc chung. |
| Sáu thẻ | Đầy đủ, Duy nhất, Hợp lệ, Nhất quán, Kịp thời và Chính xác. Mỗi thẻ dùng `rule_mean` và có điểm Trước, điểm Sau, chênh lệch theo điểm phần trăm và độ phủ hai phía. |
| Biểu đồ | So sánh sáu khía cạnh, biến động theo quy tắc và xu hướng theo kỳ mở. |
| Điểm theo bảng và kỳ mở | Bảng `grain_mean` trước/sau, chênh lệch và số dòng đo được trên tổng số dòng. |
| Chi tiết | Hai tab **Chi tiết quy tắc** và **Nhật ký can thiệp**. |

Dùng nền xanh ngọc nhạt và các khung trắng mờ như OVERVIEW. Màu **hồng** chỉ Trước clean, màu **xanh ngọc** chỉ Sau clean. Chú giải và chữ Trước/Sau luôn đi cùng màu.

## Slicer và phạm vi áp dụng

| Slicer | Mặc định | Áp dụng |
|---|---|---|
| **Bảng nguồn** | Tất cả bảng | Sáu thẻ, biểu đồ so sánh và xu hướng, bảng `grain_mean`, bảng chi tiết và nhật ký can thiệp. |
| **Kỳ mở** | Tất cả kỳ mở | Sáu thẻ, biểu đồ so sánh, bảng `grain_mean` và bảng chi tiết. Biểu đồ xu hướng giữ các kỳ có mã thời gian để so sánh và đánh dấu kỳ đang chọn. |
| **Bộ lọc của Biến động theo quy tắc** | Chênh lệch điểm, tất cả kỳ, bảng và khía cạnh | Chỉ dùng cho biểu đồ này. Kỳ, bảng và khía cạnh được chọn từ các quy tắc có số liệu phù hợp với chế độ đang xem. |
| **Khía cạnh theo kỳ** | Duy nhất khi đo được | Chọn khía cạnh trong biểu đồ xu hướng. Danh sách giới hạn ở khía cạnh có điểm theo kỳ với bảng đang chọn. |
| **Bộ lọc của Điểm theo bảng và kỳ mở** | Tất cả khía cạnh, gộp tất cả kỳ | Chọn khía cạnh trong bảng `grain_mean`. Khi phạm vi chung là tất cả kỳ, có thể tách điểm theo từng kỳ mở. |
| **Khía cạnh, Bộ quy tắc và Trạng thái** | Tất cả khía cạnh, quy tắc chính, tất cả trạng thái | Chỉ dùng trong tab Chi tiết quy tắc. Có chế độ xem quy tắc chẩn đoán, đổi điểm, còn vi phạm hoặc chưa đủ điểm. |

Nhật ký clean được lập theo bảng cho cả lần chạy. Kỳ mở chỉ áp dụng cho báo cáo đo CLDL. Khi phạm vi lọc không có dữ liệu, trang hiện trạng thái trống.

## Biểu đồ và cách đọc

| Biểu đồ | Loại | Ý nghĩa |
|---|---|---|
| **So sánh sáu khía cạnh** | Thanh ngang cặp Trước/Sau theo khía cạnh | Tỷ lệ điểm trên thang 0–100%. Tooltip cho biết độ phủ và số quy tắc có điểm. Dùng thẻ chênh lệch để đọc các mức thay đổi nhỏ gần 100%. |
| **Biến động theo quy tắc** | Thanh ngang chênh lệch điểm hoặc thanh ngang cặp số vi phạm | Chế độ mặc định lấy tối đa sáu quy tắc chính có chênh lệch lớn nhất. Chế độ vi phạm lấy nhóm còn nhiều vi phạm nhất ở vế Sau. Khung dùng bộ lọc riêng, độc lập với phạm vi điểm chung. Tooltip có tên quy tắc và bảng nguồn. |
| **Diễn biến qua các kỳ mở** | Hai đường có điểm đánh dấu | So sánh điểm trước/sau qua các kỳ được ghi nhận trong báo cáo. Kỳ thiếu phép đo để trống. |

## Bảng chi tiết

- **Chi tiết quy tắc** hiển thị bảng, khía cạnh, điểm, chênh lệch, số vi phạm, số đo được và độ phủ của cả hai phía. Các ô điểm sau, chênh lệch và độ phủ sau dùng màu lạnh nếu tăng, màu nóng nếu giảm. Độ đậm thể hiện độ lớn thay đổi trong bảng đang xem. Chọn một quy tắc để xem thêm đơn vị, căn cứ đo, tổng số thuộc phạm vi, số chưa đo được và số đạt.
- **Nhật ký can thiệp** hiển thị số dòng trước/sau, dòng trùng bị loại, số ô được chuẩn hóa dấu `?`, số IMD được chuẩn hóa và tổng click VLE bị tác động. Bảng bên dưới liệt kê thay đổi theo cột hoặc toàn dòng.
- Khi thiếu nguồn tham chiếu độc lập, thẻ **Chính xác** dùng trung bình đều các phép đối chiếu nội bộ có điểm trong phạm vi chọn. Ba phép đối chiếu xét lịch sử học, bằng chứng bài nộp và kết quả chuyển điểm. Điểm này áp dụng ở cấp quy tắc. **Kịp thời** xét đăng ký trước hoặc vào ngày khai giảng (ngày 0) và bài nộp trước hoặc vào hạn theo lịch đánh giá. Chênh lệch điểm quy tắc lấy từ `score_delta_pp`. Chênh lệch `grain_mean` lấy từ `grain_mean_delta_pp`.

## Nguồn số liệu

| Tệp | Sử dụng |
|---|---|
| `scorecard_comparison.csv` | Sáu thẻ và điểm toàn bộ kỳ mở. Accuracy theo đối chiếu nội bộ có `accuracy_basis=internal_reference`. Cột `grain_mean` áp dụng ở cấp bảng. |
| `scorecard_comparison_by_presentation.csv` | Sáu thẻ khi lọc kỳ, biểu đồ xu hướng và `grain_mean` theo bảng–kỳ. |
| `comparison.csv` và `comparison_by_presentation.csv` | Biểu đồ quy tắc, bảng trước/sau và mẫu số từng phép đo. |
| `internal_reference_comparison.csv` và `internal_reference_comparison_by_presentation.csv` | Số liệu từng phép đối chiếu. Dashboard dùng các tệp này để tính Accuracy khi đọc báo cáo cũ. |
| `table_stats.csv` và `clean_actions.csv` | Nhật ký xử lý thực tế ở bước clean. |

App đọc cùng bộ CSV trong `data/quality/` ở cả máy local và bản deploy. Script đo trước/sau tự cập nhật thư mục này khi hoàn tất. Xem [lệnh đo lại](README.md).
