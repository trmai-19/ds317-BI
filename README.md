# OULAD BI

Menu **DS317** bên trái có bốn tab. **OVERVIEW** mô tả kết quả học tập lịch sử OULAD 2013–2014 từ một fact lượt học và năm bảng chiều. **CLDL** trình bày sáu khía cạnh chất lượng, số liệu trước/sau, chi tiết quy tắc và nhật ký làm sạch. **Đánh giá mô hình** có hai phần về hiệu năng thực nghiệm và SHAP. **Dự đoán & cảnh báo** hỗ trợ rà soát nguy cơ Fail và Withdrawn theo từng lượt học. Xem [thiết kế trang CLDL](thiet_ke_trang_chat_luong_du_lieu.md).

## Chạy trên máy

Mở terminal ở thư mục `demo_BI` và dùng Python 3.12. Bộ Parquet đã có trong `data/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Triển khai trên Streamlit Community Cloud

Đặt **nội dung thư mục `demo_BI`** ở gốc repo GitHub để `streamlit_app.py`, `requirements.txt`, `.streamlit/` và `data/` cùng có mặt khi build. Trong Community Cloud, chọn repo, branch, tệp `streamlit_app.py` và Python 3.12. Git bỏ qua môi trường ảo và tệp cấu hình bí mật. [Tổ chức tệp cho Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Hướng dẫn deploy](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

| Trang | Tệp dữ liệu đi kèm |
|---|---|
| OVERVIEW | `data/current.json` và các Parquet của snapshot trong `data/snapshots/`. |
| CLDL | Các CSV kết quả đo và nhật ký clean trong `data/quality/`. |
| Đánh giá mô hình | Bảng điểm và 36 ma trận Dev/Test của ANN-LSTM v1 trong `data/model_evaluation/`. Các điểm của mô hình còn lại dùng số liệu đã công bố trong báo cáo DS317 v3. |
| Dự đoán & cảnh báo | Dự báo chính thức và đặc trưng ngày 27 của 9.213 lượt Test trong `data/predictions/`. |

Phần SHAP hiện chờ tệp kết quả. Workflow deploy chỉ đọc các bản xuất đã đóng gói.

## Tạo lại dữ liệu

Chạy từ `demo_BI` với thư mục chứa 7 CSV gốc OULAD. Lệnh mặc định lấy `../DATA_OULAD`. Tham số `--source` cho phép chọn thư mục khác.

```powershell
.\.venv\Scripts\python.exe build_data.py --source ../DATA_OULAD
```

`build_overview.sql` tổng hợp log VLE và bài nộp riêng về lượt học, sau đó mới ghép vào `fact_enrollment`. Log VLE trùng toàn dòng trong ngày 0–6 được gộp trước khi tính click. Ngày có click được tính theo ngày có ít nhất một click dương. Độ đo nộp đúng hạn dùng bài có cả ngày nộp và hạn nộp, loại kết quả chuyển từ kỳ trước. Tệp `data/current.json` trỏ đến snapshot đã xuất đủ sáu bảng.

## Cập nhật báo cáo CLDL

Trang CLDL luôn đọc bộ CSV ở `demo_BI/data/quality/`. Chạy lệnh dưới đây từ thư mục DS317 mỗi khi muốn đo lại. Script thay báo cáo đang hiển thị sau khi đã xuất đủ kết quả trước/sau, điểm Accuracy theo tham chiếu nội bộ và nhật ký clean có sẵn. Tải lại tab CLDL để xem lần đo mới.

```powershell
.\demo_BI\.venv\Scripts\python.exe .\web_BI\cldl_measure.py .\DATA_OULAD --after .\DATA_OULAD_CLEAN
```

Bản deploy dùng CSV đã cập nhật khi tệp đó được đưa lên repo. Có thể thêm một thư mục đầu ra mới sau `DATA_OULAD` nếu cần lưu kèm một bản báo cáo riêng.

## Bổ sung kết quả đánh giá mô hình

`data/model_evaluation/report_metrics.csv` ghi Macro-F1 của 144 cấu hình trên Dev và Test theo phụ lục A của tài liệu tổng hợp kết quả DS317 v3. `metrics.csv` bổ sung metric đầy đủ cho 36 dòng ANN-LSTM v1 lấy từ nhánh `ANN-LSTM-v1/results/` của dự án thực nghiệm. `confusion_matrices.json` chứa ma trận của cùng 36 cấu hình Dev/Test. Cột `source` trong `metrics.csv` ghi nguồn mỗi dòng. Ô thiếu số liệu được hiển thị `N/A`.

| Tệp | Định dạng app đọc |
|---|---|
| `metrics.csv` | Bảng điểm app ưu tiên đọc. Giữ các cột từ `report_metrics.csv` và có thể thêm `source`. Khóa gồm `model`, `feature_set`, `strategy`, `split` (`dev` hoặc `test`). Lưu tỷ lệ trên thang 0–1, MCC trên thang −1 đến 1, ô thiếu để trống. |
| `details/<model>/<feature_set>/<strategy>/<split>.json` | Đối tượng có `matrix` gồm 4 hàng nhãn thật và 4 cột nhãn dự báo. Thứ tự cả hai trục là Pass, Distinction, Fail, Withdrawn. |
| `shap/<model>/<feature_set>/<strategy>/<class>.json` | Kết quả SHAP trên Test 2014J cho một lớp. Đối tượng có `unit`, `background` và `samples`. Mỗi lượt có `case_id` đã ẩn danh, `base_value`, `output_value` và `features`. Mỗi đặc trưng có `name`, `value` và `shap_value`. Có thể thêm `true_label`, `predicted_label` cho từng lượt. |

### Xuất SHAP từ checkpoint ANN-LSTM v1

Chạy PowerShell trong `demo_BI`, dùng môi trường Python của lần chạy mô hình. Trình xuất đối chiếu checkpoint với pipeline đã lưu và phát lại dự báo Test trước khi tính SHAP cho bốn lớp. Mặc định giải thích logit của 80 lượt Test, dùng 24 lượt Train + Dev làm tập nền, với seed 42 và hai vòng hoán vị. Dashboard đọc bốn JSON đã xuất từ `data/model_evaluation/shap/ANN-LSTM v1/F2_gomcum_phanvi/S1/`.

```powershell
$annPython = 'D:\Thuc-nghiem-v3\ANN-LSTM-v1\.venv\Scripts\python.exe'
& $annPython -m pip install 'shap==0.54.1' 'numpy==2.4.3'
& $annPython -X utf8 -B .\export_ann_lstm_shap.py --experiment-root 'D:\Thuc-nghiem-v3' --device auto
```

## Bổ sung dự báo cho trang Dự đoán & cảnh báo

`data/predictions/test_predictions.csv` là bản sao từ lần chạy chính thức **ANN-LSTM v1 · F2_gomcum_phanvi · S1 · seed 42**. CSV cần năm cột `code_module`, `code_presentation`, `id_student`, `p_Fail`, `p_Withdrawn`. Mỗi hàng là một lượt học. Hai xác suất dùng thang 0–1. Trang tính `p_Fail + p_Withdrawn` và dùng ngưỡng mô phỏng 50% theo mặc định. Khi thiếu CSV, KPI hiển thị `N/A` và các khung biểu đồ chờ số liệu.

`data/predictions/alert_features.csv` chứa các cột `clicks_week_1` đến `clicks_week_4`, `days_since_last_vle`, `n_assessments_due_by_day27` và `n_missed_due_by_day27` của cùng 9.213 lượt, trích từ `F2_gomcum_phanvi_test.csv` có SHA-256 khớp metadata lần chạy. Mã hiển thị của lượt được tạo bằng `prediction_data.display_id` từ khóa `(code_module, code_presentation, id_student)`. Để nối SHAP với một lượt, dùng đúng mã này trong trường `case_id` của tệp SHAP tương ứng.

## Đối chiếu nhanh

- Toàn bộ OULAD có **32.593 lượt**, **52,80% không hoàn thành**, **21,64% Fail**, **31,16% Withdrawn** và **79,28% tương tác tuần đầu**.
- Chọn `CCC` và `2014J` sẽ có **2.498 lượt**, **406 Fail**, **1.077 Withdrawn** và **59,37% không hoàn thành**.
- `overview.py` tính KPI theo slicer. `quality_data.py` đọc báo cáo đo. `quality_page.py` và `quality_charts.py` dựng trang CLDL. `streamlit_app.py` là điểm vào và khai báo menu.

## Nguồn dữ liệu

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2015). *Open University Learning Analytics dataset*. UCI Machine Learning Repository, [DOI 10.24432/C5KK69](https://doi.org/10.24432/C5KK69), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Snapshot trong repo là bản biến đổi từ 7 CSV gốc, với khóa BI thay cho mã sinh viên nguồn và dữ liệu VLE, bài nộp được tổng hợp ở mức lượt học.
