"""Forecast end-of-course outcomes and prioritize enrollments for support."""

import csv
from hashlib import blake2s
from html import escape
from inspect import signature

import pandas as pd
import streamlit as st

import prediction_charts as charts
from model_evaluation_data import FEATURES, load_report
from overview import ROOT, count_text, percent_text
from prediction_data import OUTCOMES, RAW_FILES
from prediction_runtime import MAX_UPLOAD_MIB, MODEL_CONFIGS, ForecastError, raw_uploads, run_forecast


ALERT_THRESHOLD = 0.50
RESULT_STATE = "early_forecast_result"
PAGE_STATE = "alerts_page"
PAGE_SIZE = 20
PIPELINE_STAGES = (
    ("load", "Nạp dữ liệu"),
    ("clean", "Làm sạch"),
    ("f0", "Tạo F0"),
    ("f1", "Tạo F1"),
    ("f2", "Tạo F2-base"),
    ("variant", "Tạo bộ đặc trưng"),
    ("split", "Chia Train/Dev/Test"),
    ("transform", "Tiền xử lý Test"),
    ("predict", "Dự báo"),
    ("summarize", "Tổng hợp kết quả"),
)
TEST_METRICS = (
    ("Macro-F1", "macro_f1", "macro_f1"),
    ("Accuracy", "accuracy", "accuracy"),
    ("Recall Không đạt", "recall_fail", "recall_Fail"),
    ("Recall Rút học phần", "recall_withdrawn", "recall_Withdrawn"),
)


def cards(items):
    rendered = []
    for title, value, caption, style in items:
        detail = f'<div class="overview-kpi-caption">{escape(caption)}</div>' if caption else ""
        rendered.append(f"""
          <article class="overview-kpi {style}">
            <div class="overview-kpi-label">{escape(title)}</div>
            <div class="overview-kpi-value">{escape(value)}</div>
            {detail}
          </article>
        """)
    st.html('<section class="overview-kpi-grid alerts-kpis">' + "".join(rendered) + "</section>")


def test_metrics(result):
    model_name = result["model"]
    config = MODEL_CONFIGS[model_name]
    test_case = (config.report_name, config.feature_set, config.strategy, "test")
    with st.expander(f"Chỉ số kiểm thử · {model_name} · 2014J", expanded=True):
        try:
            published, _, _, _ = load_report()
            scores = published[test_case]
        except (OSError, ValueError, KeyError, csv.Error):
            st.warning("Chưa đọc được chỉ số trong báo cáo thực nghiệm.")
            scores = {}
        rows = pd.DataFrame({
            "Chỉ số": [title for title, _, _ in TEST_METRICS],
            "Báo cáo Test (9.213 lượt)": [percent_text(scores.get(field)) for _, field, _ in TEST_METRICS],
        })
        if (replay := result["test"]) is not None:
            rows[f"Lần chạy này ({count_text(replay['rows'])} lượt có nhãn)"] = [
                percent_text(replay["metrics"][field]) for _, _, field in TEST_METRICS
            ]
        st.table(rows, hide_index=True)


def clear_forecast():
    st.session_state.pop(RESULT_STATE, None)
    reset_queue_page()


def reset_queue_page():
    st.session_state[PAGE_STATE] = 1


def forecast_setup():
    st.markdown("### Thông tin đầu vào")
    model_name = st.radio("Mô hình dự báo", tuple(MODEL_CONFIGS), horizontal=True,
                          key="early_forecast_model", on_change=clear_forecast)
    config = MODEL_CONFIGS[model_name]
    st.table(pd.DataFrame([
        ("Mức dự báo", "Từng lượt học (sinh viên × học phần × kỳ mở)"),
        ("Cutoff", "Đầu ngày 28, quan sát dữ liệu đến hết ngày 27"),
        ("Kết quả dự báo", "Đạt, Đạt xuất sắc, Không đạt, Rút học phần"),
        ("Cấu hình mô hình", f"{model_name} · {FEATURES[config.feature_set]} · {config.strategy}"),
        ("Tập dự báo", "Test · 2014J"),
    ], columns=["Thông tin", "Thiết lập"]), hide_index=True)
    return model_name


def pipeline_progress(slot, model_name, stage=None, *, failed=False):
    config = MODEL_CONFIGS[model_name]
    labels = dict(PIPELINE_STAGES)
    labels["variant"] = f"Tạo {FEATURES[config.feature_set]}"
    if model_name == "LightGBM":
        labels["transform"] = "Chuẩn bị Test"
        labels["predict"] = "Tiền xử lý và dự báo LightGBM"
    else:
        labels["predict"] = "Dự báo ANN-LSTM"
    stages = tuple(labels.items())
    total = len(stages)
    completed = total if stage is None else next(
        index for index, (key, _) in enumerate(stages) if key == stage
    )
    if stage is None:
        text = "Hoàn tất dự báo"
    elif failed:
        text = f"Dừng ở bước {completed + 1}/{total} · {stages[completed][1]}"
    else:
        text = f"Bước {completed + 1}/{total} · {stages[completed][1]}"

    steps = []
    for index, (_, label) in enumerate(stages):
        state = "done" if index < completed else "pending"
        if index == completed:
            state = "failed" if failed else "active"
        prefix = "✓ " if state == "done" else ""
        steps.append(f'<span class="forecast-step {state}">{prefix}{escape(label)}</span>')
    with slot.container():
        st.progress(completed / total, text=text)
        st.html('<div class="forecast-steps">' + "".join(steps) + '</div>')


def upload():
    with st.container(key="alerts_upload"):
        st.markdown("### Tải dữ liệu")
        upload_limit = (
            {"max_upload_size": MAX_UPLOAD_MIB}
            if "max_upload_size" in signature(st.file_uploader).parameters else {}
        )
        files = st.file_uploader("7 tệp CSV hoặc 1 tệp ZIP", type=["csv", "zip"],
                                 accept_multiple_files=True, key="early_forecast_upload",
                                 on_change=clear_forecast, **upload_limit)
        try:
            tables, archive = raw_uploads(files)
        except ForecastError as error:
            st.error(str(error))
            return None
        missing = [name for name in RAW_FILES if name not in tables] if archive is None else []
        if files and missing:
            st.caption("Còn thiếu " + ", ".join(missing) + ".")
        model_name = None
        if not missing:
            st.divider()
            model_name = forecast_setup()
        start = st.button("Chạy dự báo", type="primary", disabled=bool(missing))
        progress_slot = st.empty()
        if start:
            clear_forecast()
            active_stage = "load"

            def update_progress(stage):
                nonlocal active_stage
                active_stage = stage
                pipeline_progress(progress_slot, model_name, stage)

            try:
                st.session_state[RESULT_STATE] = run_forecast(
                    tables, archive=archive, model_name=model_name, report_progress=update_progress,
                )
            except (ForecastError, OSError) as error:
                pipeline_progress(progress_slot, model_name, active_stage, failed=True)
                st.error(str(error))
        result = st.session_state.get(RESULT_STATE) if not missing else None
        if result is None or result.get("model") != model_name:
            return None
        pipeline_progress(progress_slot, model_name)
        return result


def with_priority(row, number):
    fail, withdrawn = (row["probabilities"][label] for label in ("Fail", "Withdrawn"))
    risk = min(1.0, fail + withdrawn)
    return {**row, "case_code": f"LH-{number:04d}", "risk": risk, "priority": risk >= ALERT_THRESHOLD}


def priority_label(row):
    return "Ưu tiên rà soát" if row["priority"] else "Theo dõi"


def filter_by_module(rows):
    modules = sorted({row["module"] for row in rows})
    if st.session_state.get("alerts_module") not in (None, *modules):
        st.session_state["alerts_module"] = None
    module = st.selectbox("Học phần", (None, *modules), key="alerts_module", width=260,
                          format_func=lambda value: value or "Tất cả học phần", on_change=reset_queue_page)
    return [row for row in rows if module is None or row["module"] == module]


def plot(figure, key):
    st.plotly_chart(figure, key=key, width="stretch", theme=None,
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def results_charts(scored):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="alerts_outcomes"):
        st.markdown("#### Kết quả cuối kỳ được dự báo")
        plot(charts.predicted_outcomes(scored), "alerts_outcomes_plot")
    with right, st.container(key="alerts_distribution"):
        st.markdown("#### Nguy cơ không hoàn thành")
        plot(charts.score_histogram(scored, ALERT_THRESHOLD), "alerts_histogram")


def case_detail(case):
    title = f"Chi tiết {case['case_code']} · {case['module']}"
    with st.container(key="alerts_case_detail"):
        st.html(f"<h4>{escape(title)}</h4>")
        features = case["features"]
        left, right = st.columns(2)
        with left:
            st.markdown("##### Kết quả mô hình")
            st.table(pd.DataFrame([
                ("Kết quả cuối kỳ dự báo", OUTCOMES[case["label"]]),
                ("Nguy cơ không hoàn thành", percent_text(case["risk"])),
                (f"Mức ưu tiên (ngưỡng {ALERT_THRESHOLD:.0%})", priority_label(case)),
            ], columns=["Chỉ số", "Kết quả"]), hide_index=True)
            with st.container(key="alerts_probability_panel", border=True):
                st.markdown("##### Xác suất của từng kết quả")
                plot(charts.outcome_probabilities(case["probabilities"]), "alerts_case_probabilities")
        with right:
            st.markdown("##### Dữ liệu học tập đã ghi nhận")
            observed = [
                ("Bài đến hạn", features["n_assessments_due_by_day27"]),
                ("Bài đến hạn còn thiếu", features["n_missed_due_by_day27"]),
                ("Số ngày từ lần tương tác gần nhất", features["days_since_last_vle"]),
            ]
            st.table(pd.DataFrame([
                (label, count_text(value) if value is not None else "Chưa ghi nhận")
                for label, value in observed
            ], columns=["Chỉ số", "Giá trị"]), hide_index=True)
            with st.container(key="alerts_clicks_panel", border=True):
                st.markdown("##### Lượt nhấp theo tuần")
                plot(charts.weekly_clicks(features), "alerts_case_clicks")


def move_queue_page(step):
    st.session_state[PAGE_STATE] += step


def page_navigation(page, last_page, start, stop, total):
    summary, previous, current, following = st.columns([3, 1, 0.9, 1], vertical_alignment="center")
    with summary:
        st.caption(f"{count_text(start + 1)}–{count_text(stop)} / {count_text(total)} lượt · Trang {page}/{last_page}")
    with previous:
        st.button("‹ Trước", key="alerts_prev_page", disabled=page == 1,
                  on_click=move_queue_page, args=(-1,), width="stretch")
    with current:
        st.number_input("Trang", min_value=1, max_value=last_page, step=1, key=PAGE_STATE,
                        disabled=last_page == 1, label_visibility="collapsed")
    with following:
        st.button("Sau ›", key="alerts_next_page", disabled=page == last_page,
                  on_click=move_queue_page, args=(1,), width="stretch")


def queue(scored):
    with st.container(key="alerts_queue"):
        st.markdown("#### Danh sách lượt học")
        only_priority = st.toggle("Chỉ hiện lượt cần hỗ trợ", value=True, key="alerts_only_priority",
                                  on_change=reset_queue_page)
        rows = sorted((row for row in scored if row["priority"] or not only_priority),
                      key=lambda row: (-row["risk"], row["case_id"]))
        if not rows:
            st.info("Chưa có lượt cần ưu tiên trong phạm vi đã chọn.")
            return
        last_page = (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE
        page = min(max(st.session_state.get(PAGE_STATE, 1), 1), last_page)
        st.session_state[PAGE_STATE] = page
        start = (page - 1) * PAGE_SIZE
        stop = min(start + PAGE_SIZE, len(rows))
        page_rows = rows[start:stop]
        page_navigation(page, last_page, start, stop, len(rows))

        entries = [{
            "Lượt học": row["case_code"], "Học phần": row["module"],
            "Kết quả dự báo": OUTCOMES[row["label"]],
            "Xác suất không đạt": row["probabilities"]["Fail"],
            "Xác suất rút học phần": row["probabilities"]["Withdrawn"],
            "Điểm nguy cơ": row["risk"], "Mức ưu tiên": priority_label(row),
        } for row in page_rows]
        page_id = blake2s("|".join(row["case_id"] for row in page_rows).encode(), digest_size=8).hexdigest()
        st.caption("Bấm vào một ô của lượt học để xem chi tiết.")
        event = st.dataframe(
            pd.DataFrame(entries), hide_index=True, width="stretch", height="content", row_height=35,
            key=f"alerts_cases_{page_id}", on_select="rerun", selection_mode="single-cell",
            column_config={
                "Xác suất không đạt": st.column_config.NumberColumn(format="percent"),
                "Xác suất rút học phần": st.column_config.NumberColumn(format="percent"),
                "Điểm nguy cơ": st.column_config.NumberColumn(format="percent",
                                                              help="Tổng hai xác suất rủi ro."),
            },
        )
        if event.selection.cells:
            position, _ = event.selection.cells[0]
            if 0 <= position < len(page_rows):
                case_detail(page_rows[position])


def render():
    st.html(ROOT / "prediction_page.css")
    st.html("""
      <header class="overview-hero">
        <div class="overview-hero-copy">
          <h1>Dự báo sớm &amp; hỗ trợ học tập</h1>
        </div>
      </header>
    """)
    result = upload()
    if result is None:
        return

    st.markdown(f"### Kết quả dự báo · {result['model']}")
    rows = [with_priority(row, number) for number, row in enumerate(result["rows"], start=1)]
    scored = filter_by_module(rows)
    alerts = sum(row["priority"] for row in scored)
    cards((
        ("Lượt đã dự báo", count_text(len(scored)), "", ""),
        ("Lượt cần hỗ trợ", count_text(alerts), f"{percent_text(alerts / len(scored))} số lượt đã dự báo",
         "overview-kpi-engagement"),
    ))
    results_charts(scored)
    queue(scored)
    test_metrics(result)
