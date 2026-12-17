# OULAD BI

Menu **DS317** bên trái có năm tab. **Tổng quan** mô tả kết quả học tập lịch sử OULAD 2013–2014 từ một bảng lượt học và năm bảng chiều. **Chất lượng dữ liệu** so sánh điểm trước và sau làm sạch trên sáu khía cạnh, xếp hạng vi phạm còn lại và theo dõi xu hướng qua các kỳ mở. **Đánh giá mô hình** có các tab hiệu năng, tổng hợp toàn bộ thực nghiệm và giải thích bằng SHAP. **Demo** mở trang Dự báo sớm & hỗ trợ học tập, tạo đặc trưng từ bảy CSV OULAD gốc, chạy ANN-LSTM hoặc LightGBM theo lựa chọn và đưa ra danh sách lượt cần cố vấn rà soát. **Sai sót & hạn chế** đối chiếu 9.213 lượt Test của hai mô hình với nhãn thực tế và đánh giá khả năng ưu tiên hỗ trợ. Xem [thiết kế trang CLDL](thiet_ke_trang_chat_luong_du_lieu.md).

## Chạy trên máy

Mở terminal ở thư mục `demo_BI` và dùng Python 3.12. Bộ Parquet đã có trong `data/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Triển khai trên Streamlit Community Cloud

Đưa **toàn bộ nội dung `demo_BI`** lên repo GitHub, gồm `streamlit_app.py`, `requirements.txt`, `packages.txt`, `.streamlit/`, `data/`, `ann_lstm/` và `lgbm/`. Trong Community Cloud, chọn repo, branch, tệp `streamlit_app.py` và Python 3.12. Máy chủ cài các gói từ `requirements.txt`, gồm PyTorch CPU, LightGBM và imbalanced-learn, cùng thư viện OpenMP khai báo trong `packages.txt`. [Tổ chức tệp cho Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Hướng dẫn deploy](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

| Trang | Tệp dữ liệu đi kèm |
|---|---|
| Tổng quan | `data/current.json` và các tệp Parquet trong `data/snapshots/`. |
| CLDL | Các CSV kết quả đo và đối chiếu trong `data/quality/`. |
| Đánh giá mô hình | 288 dòng điểm Dev/Test, 282 ma trận nhầm lẫn và các tệp SHAP đã xuất trong `data/model_evaluation/`. |
| Demo | Mã và artifact đã huấn luyện trong `ann_lstm/` và `lgbm/`, chỉ số Test trong `data/model_evaluation/`. Người dùng tải dữ liệu gốc lên qua giao diện. |
| Sai sót & hạn chế | `data/predictions/test_predictions.csv`, `lightgbm_test_predictions.csv`, `error_profile_features.csv` và các SHAP đã xuất trong `data/model_evaluation/shap/`. |

Bản deploy dùng các tệp đóng gói trong `data/` cho các trang thống kê. SHAP trên tập Test có cho LR, DT, LSVC, LGBM, RF, TabM, ANN-LSTM và EDuHINet.

### Nguồn phân tích sai sót

Trang Sai sót & hạn chế sử dụng kết quả Test F2-GP/S1, seed 42 của ANN-LSTM và LightGBM trong `BAN_GIAO_DL` và `BAN_GIAO_ML`. Hai tệp dự báo gốc có mã SHA-256 trùng `completion.json` của lần thực nghiệm chính thức. Tệp `error_profile_features.csv` trích các cột học tập từ ba tệp F2-GP Train, Dev, Test của `BAN_GIAO_DATA_RETRAIN_TEST`; khóa lượt học dùng mã băm giống các bản SHAP. Trang kiểm tra toàn vẹn nội dung với ký tự xuống dòng LF, đối chiếu ma trận nhầm lẫn, Accuracy, Macro-F1, khóa và nhãn thực tế, đồng thời xác thực tổng SHAP và đầu ra từng ca với xác suất Test. SHAP chỉ hiển thị cho lượt đã được giải thích trong bộ xuất chính thức. PSI dùng Train + Dev làm tham chiếu, so với Test, và khoảng tin cậy Macro-F1 được ước lượng bằng bootstrap 1.000 lần theo sinh viên trên dự báo đã lưu. Các biểu đồ đọc bộ dữ liệu đã đóng gói và không khởi chạy mô hình.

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

`metrics.csv` giữ nguyên độ chính xác của các điểm trong `TONG_HOP/all_metrics.csv` của bộ bàn giao thực nghiệm DS317. Bảng gồm 8 mô hình, 6 bộ đặc trưng và 3 cách cân bằng lớp, mỗi cấu hình có điểm Dev và Test ở seed 42. Hai bảng tổng hợp lấy trung bình và điểm cao nhất từ cùng bộ kết quả.

Gói có 282 ma trận đã đối chiếu với điểm bàn giao, gồm 270 ma trận xuất sẵn, 10 ma trận tổng hợp từ nhãn dự đoán gốc và 2 ma trận từ bản sao lưu RF đã đối chiếu. Sáu cấu hình–tập RF thiếu ma trận vẫn hiển thị Precision, Recall, F1 và số lượt của bốn lớp từ bảng điểm gốc.

| Tệp | Định dạng app đọc |
|---|---|
| `metrics.csv` | Điểm chính và số liệu theo lớp. Khóa gồm `model`, `feature_set`, `strategy`, `split` (`dev` hoặc `test`). `source` ghi tên gói bàn giao. Lưu tỷ lệ trên thang 0–1, MCC trên thang −1 đến 1 và số lượt theo lớp dưới dạng số nguyên. |
| `report_summary.json` | Hai bảng tổng hợp điểm theo mô hình và cách cân bằng lớp trên bộ 288 dòng. |
| `confusion_matrices.json` | Khóa `model/feature_set/strategy/split` trỏ tới `matrix` và mô tả `source`. Cả hai trục theo thứ tự Pass, Distinction, Fail, Withdrawn. |
| `report_metrics.csv` | Bảng Macro-F1 theo phụ lục A của báo cáo DS317 v3, dùng dự phòng khi thiếu `metrics.csv`. |
| `details/<model>/<feature_set>/<strategy>/<split>.json` | Đối tượng có `matrix` gồm 4 hàng nhãn thật và 4 cột nhãn dự báo. Thứ tự cả hai trục là Pass, Distinction, Fail, Withdrawn. |
| `shap/<model>/<feature_set>/<strategy>/<class>.json` | Kết quả SHAP trên Test 2014J cho một lớp. Đối tượng có `unit`, `background` và `samples`. Mỗi lượt có `case_id` đã ẩn danh, `base_value`, `output_value` và `features`. Mỗi đặc trưng có `name`, `value` và `shap_value`. Có thể thêm `true_label`, `predicted_label` cho từng lượt. |

### Xuất SHAP từ checkpoint ANN-LSTM

Chạy PowerShell trong `demo_BI`, dùng môi trường Python của lần chạy mô hình. Trình xuất đối chiếu checkpoint với pipeline đã lưu và phát lại dự báo Test trước khi tính SHAP cho bốn lớp. Mặc định giải thích logit của 80 lượt Test, dùng 24 lượt Train + Dev làm tập nền, với seed 42 và hai vòng hoán vị. Dashboard đọc bốn JSON đã xuất từ `data/model_evaluation/shap/ANN-LSTM v1/F2_gomcum_phanvi/S1/`.

```powershell
$annPython = 'D:\Thuc-nghiem-v3\ANN-LSTM-v1\.venv\Scripts\python.exe'
& $annPython -m pip install 'shap==0.54.1' 'numpy==2.4.3'
& $annPython -X utf8 -B .\export_ann_lstm_shap.py --experiment-root 'D:\Thuc-nghiem-v3' --device auto
```

### Xuất SHAP cho LR, DT, LSVC, LGBM, RF, TabM và EDuHINet

Chạy `export_model_shap.py` một lần cho mỗi mô hình trong môi trường Python của runtime tương ứng. Cài `shap==0.54.1` bên cạnh các gói của runtime trong bộ bàn giao. TabM và EDuHINet cần PyTorch phù hợp với thiết bị của lần chạy gốc. Runtime RF và EDuHINet dùng `imbalanced-learn==0.14.1`, các runtime còn lại trong nhóm này dùng `0.14.2`.

Trong tab **Giải thích bằng SHAP**, người xem chọn mô hình. Trang ưu tiên cấu hình có Macro-F1 Test cao nhất trong `report_summary.json`. Nếu cấu hình đó chưa có đủ bốn tệp SHAP, trang hiển thị cấu hình có điểm Test cao nhất trong các bản đã xuất và ghi rõ F/S đang xem. Trang có xếp hạng độ quan trọng, phân bố đóng góp, heatmap trung bình độ lớn SHAP theo lớp và biểu đồ phụ thuộc của đặc trưng số quan trọng nhất có biến thiên. Hai biểu đồ sau trình bày riêng kết quả của bốn lớp.

| Mô hình | Runtime dưới `src/runtimes/` | Cấu hình có Macro-F1 Test cao nhất |
|---|---|---|
| LR | `BAN_GIAO_BASELINE` → `Baseline` | F2-P / S1 |
| DT | `BAN_GIAO_BASELINE` → `Baseline` | F1 / S1 |
| LSVC | `BAN_GIAO_ML` → `Linear_Boosting` | F0 / S1 |
| LGBM | `BAN_GIAO_ML` → `Linear_Boosting` | F2-GP / S1 |
| RF | `BAN_GIAO_ML` → `RF` | F2-P / S2 |
| TabM | `BAN_GIAO_DL` → `TabM` | F2-B / S1 |
| EDuHINet | `BAN_GIAO_DL` → `EDuHINet` | F2-GP / S1 |

Ví dụ chạy từ `demo_BI` sau khi đã chọn môi trường của LR. Đổi `--model` và môi trường tương ứng cho các lần tiếp theo.

```powershell
python -X utf8 -B .\export_model_shap.py --experiment-root 'D:\Tong_hop_ket_qua_thuc_nghiem' --model LR --refit-missing
```

`--artifact-dir` chỉ đến thư mục chứa `pipeline.joblib` gốc nếu tệp đã được lưu ở chỗ khác. Khi thiếu pipeline, `--refit-missing` dùng tham số và số epoch đã chốt để fit lại trên Train + Dev. Riêng RF F2-P/S2 lấy tham số từ trial 19 trong bảng trial và đối chiếu với dự đoán Dev đã khóa. Script so sánh nhãn và toàn bộ xác suất Test gốc, hoặc điểm quyết định đối với LSVC, trước khi ghi SHAP. Nếu phép đối chiếu thất bại, script báo lỗi và giữ các tệp đã xuất trước đó. Với mô hình sâu, dùng `--device cuda` khi lần chạy gốc dùng CUDA.

Mỗi lần xuất bốn JSON vào `data/model_evaluation/shap/<model>/<feature>/<strategy>/`, với tên thư mục `EDuHINet adapted` cho EDuHINet. Mặc định lấy 80 lượt Test, 24 lượt nền Train + Dev và hai vòng hoán vị. Có thể chỉnh bằng `--samples`, `--background` và `--permutations`. Bỏ cờ `--feature` và `--strategy` khi xuất dữ liệu cho dashboard để script tự chọn đúng cấu hình.

## Chạy demo Dự báo sớm & hỗ trợ học tập

Mở tab **Demo**. Tải lên một ZIP chứa bảy CSV gốc, hoặc chọn cả bảy CSV `courses.csv`, `studentInfo.csv`, `studentRegistration.csv`, `vle.csv`, `studentVle.csv`, `assessments.csv` và `studentAssessment.csv`. Chọn ANN-LSTM hoặc LightGBM rồi bấm **Chạy dự báo** để xem bốn kết quả dự báo, phân bố điểm nguy cơ và danh sách hỗ trợ.

| Mô hình | Cấu hình tốt nhất (seed 42) | Macro-F1 Test |
|---|---|---:|
| ANN-LSTM | F2-GP / S1 | 41,93% |
| LightGBM | F2-GP / S1 | 41,09% |

Giới hạn tải lên là 1.024 MiB mỗi tệp, tổng dung lượng bảy CSV tối đa 2.048 MiB. Khởi động Streamlit từ thư mục `demo_BI` để sử dụng cấu hình trong `.streamlit/config.toml`.

Mục **Chỉ số kiểm thử** hiển thị điểm tham chiếu của 9.213 lượt. Khi dữ liệu tải lên có `final_result` hợp lệ trong tập Test, mục này hiển thị thêm chỉ số tính từ dự báo vừa sinh, cùng số lượt có nhãn dùng để tính.

### Luồng xử lý

1. Nạp và làm sạch dữ liệu theo quy trình đặc trưng của thực nghiệm. App ghép hồ sơ, đăng ký và học phần để xác định lượt còn học ở cuối ngày 27, đọc log theo lô và khử trùng toàn dòng.
2. Tạo `F0` gồm thông tin hồ sơ, các đặc trưng tương tác VLE cơ sở và chín đặc trưng tương tác bổ sung của V3.
3. Tạo `F1` bằng cách mở rộng F0 với các đặc trưng bài nộp và hạn bài đã quan sát đến cuối ngày 27, gồm bốn đặc trưng hạn bài bổ sung.
4. Tạo `F2_base` bằng cách bổ sung nhóm tiến độ nộp bài và nhóm nhịp độ tương tác vào F1.
5. App gọi `transform` trên `F2_gomcum_phanvi.joblib` đã fit trên Train + Dev đi kèm mô hình được chọn để tạo `F2-GP`.
6. Chia F2-GP theo quy tắc cố định của thực nghiệm. **Train** gồm `2013B` và `2013J`, **Dev** gồm `2014B`, **Test** gồm `2014J`. Bước tiếp theo dùng tập Test vừa tạo.
7. Chạy pipeline của mô hình được chọn. ANN-LSTM gọi `prep.arrays` của `pipeline.joblib` rồi nạp `checkpoint.pt`. LightGBM gọi `predict_ml` trong `lgbm/src/engines.py` của thực nghiệm V3, dùng `pipeline.joblib` chứa cả tiền xử lý đã fit và bộ phân loại LightGBM. Hai pipeline đều giữ tham số của lần huấn luyện S1. App dùng `final_result` để tính chỉ số trên các lượt Test có nhãn.
8. Biểu đồ và bảng lấy kết quả từ lần dự báo vừa chạy. Điểm nguy cơ bằng tổng xác suất Không đạt và Rút học phần. Quy tắc ưu tiên rà soát dùng mốc 50%. Danh sách có 20 lượt mỗi trang, dùng mã hiển thị ngắn theo thứ tự lượt học trong dữ liệu của lần chạy. Bấm vào một ô của lượt học để xem kết quả mô hình và số liệu học tập đã ghi nhận.

Thanh tiến trình cập nhật theo các bước thực tế do tiến trình xử lý thông báo, với độ dài thanh tính theo số bước đã hoàn thành.

Bước clean bổ sung phục vụ trang **Chất lượng dữ liệu** có luồng riêng. `data/predictions/test_predictions.csv` giữ kết quả chính thức để đối chiếu và xuất SHAP.

### Gói dự báo đi kèm app

`ann_lstm/src/` chứa các mô-đun thực nghiệm để dựng ANN-LSTM và các builder đặc trưng V3 dùng chung. `ann_lstm/artifacts/` chứa `checkpoint.pt`, `pipeline.joblib` và `F2_gomcum_phanvi.joblib` của bộ bàn giao.

`lgbm/src/` chứa `common.py`, `engines.py` và `pa2_preprocessing.py` từ runtime LightGBM của thực nghiệm V3. `lgbm/artifacts/` chứa `pipeline.joblib`, bản xuất riêng `preprocessor.joblib` và pipeline tạo đặc trưng `F2_gomcum_phanvi.joblib` từ BAN_GIAO_DASHBOARD. Hàm dự báo gốc dùng `pipeline.joblib` để áp dụng tiền xử lý và mô hình trong cùng pipeline.

App kiểm tra dấu vân tay của các artifact được nạp và chạy mô hình trong một tiến trình dùng cùng Python với Streamlit. CSV tải lên được đặt trong thư mục tạm của lần dự báo.

## Đối chiếu nhanh

- Toàn bộ OULAD có **32.593 lượt**, **52,80% không hoàn thành**, **21,64% Fail**, **31,16% Withdrawn** và **79,28% tương tác tuần đầu**.
- Chọn `CCC` và `2014J` sẽ có **2.498 lượt**, **406 Fail**, **1.077 Withdrawn** và **59,37% không hoàn thành**.
- `overview.py` tính KPI theo slicer. `quality_data.py` đọc báo cáo đo. `quality_page.py` và `quality_charts.py` dựng trang CLDL. `streamlit_app.py` là điểm vào và khai báo menu.

## Nguồn dữ liệu

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2015). *Open University Learning Analytics dataset*. UCI Machine Learning Repository, [DOI 10.24432/C5KK69](https://doi.org/10.24432/C5KK69), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Snapshot trong repo là bản biến đổi từ 7 CSV gốc, với khóa BI thay cho mã sinh viên nguồn và dữ liệu VLE, bài nộp được tổng hợp ở mức lượt học.
