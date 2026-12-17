"""Vietnamese labels for values shown in the dashboard."""

import re


MODEL_LABELS = {
    "ANN-LSTM v1": "ANN-LSTM",
    "ANN-LSTM-v1": "ANN-LSTM",
    "EDuHINet adapted": "EDuHINet",
}
EDUCATION_LABELS = {
    "A Level or Equivalent": "A Level hoặc tương đương",
    "HE Qualification": "Bằng giáo dục đại học",
    "Lower Than A Level": "Dưới A Level",
    "No Formal quals": "Chưa có bằng cấp chính thức",
    "Post Graduate Qualification": "Bằng sau đại học",
}
AGE_LABELS = {"0-35": "0–35 tuổi", "35-55": "35–55 tuổi", "55<=": "Từ 55 tuổi"}
REGION_LABELS = {
    "East Anglian Region": "Vùng Đông Anglia", "East Midlands Region": "Vùng Đông Midlands",
    "London Region": "Vùng London", "North Region": "Vùng Bắc Anh", "North Western Region": "Vùng Tây Bắc Anh",
    "Scotland": "Scotland", "South East Region": "Vùng Đông Nam Anh", "South Region": "Vùng Nam Anh",
    "South West Region": "Vùng Tây Nam Anh", "Wales": "Xứ Wales", "West Midlands Region": "Vùng Tây Midlands",
    "Yorkshire Region": "Vùng Yorkshire",
}
ACTIVITY_LABELS = {
    "dataplus": "DataPlus", "dualpane": "giao diện hai khung", "externalquiz": "bài trắc nghiệm bên ngoài",
    "forumng": "diễn đàn", "glossary": "bảng thuật ngữ", "homepage": "trang chủ",
    "htmlactivity": "hoạt động HTML", "oucollaborate": "phòng cộng tác OU", "oucontent": "nội dung OU",
    "ouelluminate": "lớp trực tuyến OU", "ouwiki": "wiki OU", "page": "trang nội dung",
    "questionnaire": "bảng hỏi", "quiz": "bài trắc nghiệm", "resource": "tệp tài liệu",
    "sharedsubpage": "trang con dùng chung", "subpage": "trang con", "url": "liên kết",
}
FEATURE_LABELS = {
    "num_of_prev_attempts": "Số lần học trước",
    "studied_credits": "Số tín chỉ đang học",
    "date_registration": "Ngày đăng ký",
    "module_presentation_length": "Thời lượng kỳ mở",
    "total_clicks": "Tổng lượt nhấp",
    "active_days": "Số ngày có tương tác",
    "active_weeks": "Số tuần có tương tác",
    "unique_sites": "Số tài nguyên đã tương tác",
    "clicks_week_std": "Độ lệch chuẩn lượt nhấp theo tuần",
    "n_submissions_by_day27": "Số lượt nộp bài đến ngày 27",
    "n_unique_assessments_submitted": "Số bài khác nhau đã nộp",
    "n_tma_submitted": "Số bài TMA đã nộp",
    "n_cma_submitted": "Số bài CMA đã nộp",
    "n_banked_submissions": "Số bài được chuyển điểm",
    "days_since_last_submission": "Số ngày kể từ bài nộp gần nhất",
    "n_assessments_due_before_registration": "Số bài đến hạn trước khi đăng ký",
    "n_assessments_due_by_day27": "Số bài đến hạn tính đến ngày 27",
    "n_due_submitted_by_day27": "Số bài đến hạn đã nộp đến ngày 27",
    "n_missed_due_by_day27": "Số bài đến hạn còn thiếu ngày 27",
    "submission_rate_due_by_day27": "Tỷ lệ đã nộp trong số bài đến hạn",
    "n_late_submissions_by_day27": "Số bài nộp trễ đến ngày 27",
    "late_rate_due_by_day27": "Tỷ lệ bài nộp trễ đến ngày 27",
    "mean_submission_earliness": "Số ngày nộp sớm trung bình",
    "days_since_last_vle": "Số ngày kể từ lần tương tác VLE gần nhất",
    "active_rate_last_7d": "Tỷ lệ ngày có tương tác trong 7 ngày gần nhất",
    "active_rate_change_7d": "Thay đổi tỷ lệ tương tác giữa hai tuần cuối",
    "max_gap_between_active_days": "Khoảng nghỉ dài nhất giữa các ngày tương tác",
    "log_click_change_w4_w3": "Thay đổi log lượt nhấp giữa tuần 4 và tuần 3",
    "practice_active_rate_last14": "Tỷ lệ ngày làm trắc nghiệm trong 14 ngày gần nhất",
    "practice_active_rate_change_7d": "Thay đổi tỷ lệ làm trắc nghiệm giữa hai tuần cuối",
    "days_since_last_forum": "Số ngày kể từ lần tương tác diễn đàn gần nhất",
    "new_site_share_last7": "Tỷ trọng tài nguyên mới trong 7 ngày gần nhất",
    "days_since_latest_required_due": "Số ngày kể từ hạn nộp gần nhất",
    "oldest_unsubmitted_due_age": "Số ngày quá hạn của bài thiếu lâu nhất",
    "vle_change_around_due": "Thay đổi tương tác VLE quanh hạn nộp",
    "recent_vle_x_no_due": "Tương tác gần đây khi chưa có bài đến hạn",
    "module_active_rate_last_7d_percentile": "Phân vị tương tác 7 ngày theo học phần",
    "has_vle_interaction": "Có tương tác trên VLE",
    "has_assessment_due_before_registration": "Có bài đến hạn trước khi đăng ký",
    "has_submission_by_day27": "Có bài đã nộp đến ngày 27",
    "has_assessment_opportunity_by_day27": "Có bài đến hạn trong thời gian theo dõi",
    "code_module": "Mã học phần", "region": "Vùng", "highest_education": "Học vấn đầu vào",
    "imd_band": "Mức IMD", "age_band": "Nhóm tuổi",
    "assessment_progress_group": "Nhóm tiến độ nộp bài", "vle_timing_group": "Nhóm thời điểm tương tác VLE",
}
FEATURE_VALUE_LABELS = {
    "region": REGION_LABELS, "highest_education": EDUCATION_LABELS, "age_band": AGE_LABELS,
    "assessment_progress_group": {
        "all_submitted_on_time": "Nộp đủ và đúng hạn", "all_submitted_some_late": "Nộp đủ, có bài trễ",
        "missed_any": "Còn bài thiếu", "no_due": "Chưa có bài đến hạn",
    },
    "vle_timing_group": {
        "balanced_halves": "Phân bố đều", "early_heavy": "Tập trung đầu kỳ", "late_heavy": "Tập trung cuối giai đoạn",
        "low_signal": "Ít tương tác", "no_log": "Chưa ghi nhận tương tác",
    },
}
SPLIT_LABELS = {"Train": "tập huấn luyện", "Dev": "tập hiệu chỉnh", "Test": "tập kiểm tra", "seed": "hạt giống ngẫu nhiên"}


def model_label(name):
    return MODEL_LABELS.get(name, name)


def feature_label(name):
    if name.startswith("clicks_week_"):
        return f"Lượt nhấp tuần {name.removeprefix('clicks_week_')}"
    if name.startswith("clicks_type_"):
        activity = name.removeprefix("clicks_type_")
        return f"Lượt nhấp · {ACTIVITY_LABELS.get(activity, activity)}"
    if name.startswith("vle_cluster_distance_"):
        return f"Khoảng cách đến cụm VLE {name.removeprefix('vle_cluster_distance_')}"
    return FEATURE_LABELS.get(name, name)


def feature_value_label(name, value):
    if value is None:
        return "—"
    return str(FEATURE_VALUE_LABELS.get(name, {}).get(value, value))


def split_text(value):
    return re.sub(r"\b(?:Train|Dev|Test|seed)\b", lambda match: SPLIT_LABELS[match[0]], value)
