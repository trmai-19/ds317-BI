"""Streamlit entrypoint and navigation for OULAD BI."""

from html import escape

import streamlit as st

import charts
import model_evaluation
import prediction_page
import quality_page
from overview import (
    ACTIVITY_MEASURES, FILTER_COLUMNS, OUTCOME_GROUPS, ROOT, count_text, filter_catalog,
    load_overview, percent_text, rate, snapshot_directory,
)

EDUCATION_LABELS = {
    "A Level or Equivalent": "A Level hoặc tương đương",
    "HE Qualification": "Bằng giáo dục đại học",
    "Lower Than A Level": "Dưới A Level",
    "No Formal quals": "Chưa có bằng cấp chính thức",
    "Post Graduate Qualification": "Bằng sau đại học",
}
AGE_LABELS = {"0-35": "0–35 tuổi", "35-55": "35–55 tuổi", "55<=": "Từ 55 tuổi"}
ATTEMPT_LABELS = {0: "0 lần", 1: "1 lần", 2: "Từ 2 lần"}


@st.cache_data(show_spinner=False, max_entries=8)
def cached_catalog(snapshot):
    return filter_catalog(snapshot)


# Cache the query itself so changes to its result structure invalidate old entries.
cached_overview = st.cache_data(show_spinner=False, max_entries=96)(load_overview)


def reset_filters():
    for key in FILTER_COLUMNS:
        st.session_state[key] = []


def show_filters(catalog):
    periods = sorted({period for period, _ in catalog["offerings"]})
    with st.container(key="overview_filters", gap="small"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("#### Bộ lọc")
            st.button("Đặt lại bộ lọc", key="reset_overview", on_click=reset_filters, type="tertiary")

        first, second, third = st.columns(3)
        with first:
            selected_periods = st.multiselect("Kỳ mở", periods, key="periods", placeholder="Tất cả kỳ mở")
        module_options = sorted({module for period, module in catalog["offerings"]
                                 if not selected_periods or period in selected_periods})
        current_modules = st.session_state.get("modules", [])
        selected_modules = [module for module in current_modules if module in module_options]
        if selected_modules != current_modules:
            st.session_state["modules"] = selected_modules
        with second:
            st.multiselect("Học phần", module_options, key="modules", placeholder="Tất cả học phần")
        with third:
            st.multiselect("Nhóm tuổi", catalog["age"], key="age", placeholder="Tất cả nhóm tuổi",
                           format_func=lambda value: AGE_LABELS.get(value, value))

        with st.expander("Bộ lọc bổ sung"):
            region, education, imd, attempts = st.columns(4)
            with region:
                st.multiselect("Vùng", catalog["regions"], key="regions", placeholder="Tất cả vùng")
            with education:
                st.multiselect("Học vấn đầu vào", catalog["education"], key="education",
                               placeholder="Tất cả mức học vấn",
                               format_func=lambda value: EDUCATION_LABELS.get(value, value))
            with imd:
                st.multiselect("Mức IMD", catalog["imd"], key="imd", placeholder="Tất cả mức IMD",
                               help="Nhóm chỉ số thiếu thốn đa chiều theo nơi sinh sống trong OULAD.")
            with attempts:
                st.multiselect("Số lần học trước", list(ATTEMPT_LABELS), key="attempts",
                               placeholder="Tất cả lượt học", format_func=ATTEMPT_LABELS.get)
    selections = {key: tuple(sorted(st.session_state.get(key, []))) for key in FILTER_COLUMNS}
    return selections, selected_periods or periods


def card(label, value, caption, tone=""):
    return (
        f'<article class="overview-kpi {tone}"><div class="overview-kpi-label">{escape(label)}</div>'
        f'<div class="overview-kpi-value">{escape(value)}</div>'
        f'<div class="overview-kpi-caption">{escape(caption)}</div></article>'
    )


def show_kpis(metrics):
    total = metrics["n"]
    cards = [card("Lượt học", count_text(total), f"{count_text(metrics['students'])} sinh viên duy nhất")]
    for label, key, tone in (
        ("Không hoàn thành", "non_completion", "overview-kpi-primary"),
        ("Tỷ lệ Fail", "fail", "overview-kpi-fail"),
        ("Tỷ lệ Withdrawn", "withdrawn", "overview-kpi-withdrawn"),
    ):
        cards.append(card(label, percent_text(rate(metrics[key], total)),
                          f"{count_text(metrics[key])} / {count_text(total)} lượt" if total else "Mẫu số bằng 0", tone))
    active, eligible = metrics["week_active"], metrics["week_eligible"]
    cards.append(card("Tương tác tuần đầu", percent_text(rate(active, eligible)),
                      f"{count_text(active)} / {count_text(eligible)} lượt đủ điều kiện"
                      if eligible else "Không có lượt đủ điều kiện", "overview-kpi-engagement"))
    st.html('<section class="overview-kpi-grid" aria-label="Chỉ số tổng quan">' + "".join(cards) + "</section>")


def show_chart(key, figure, empty_message="Không có dữ liệu trong phạm vi đã chọn."):
    if figure is None:
        st.info(empty_message)
    else:
        st.plotly_chart(figure, key=f"chart_{key}", theme=None, width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def chart_header(label, options, key):
    with st.container(key=f"chart_head_{key}", horizontal=True, vertical_alignment="top", gap="small"):
        heading = st.empty()
        selected = st.selectbox(label, options, key=key, label_visibility="collapsed", width=174)
    return selected, heading


def show_outcomes(report, periods):
    with st.container(key="outcome_charts_row"):
        left, right = st.columns(2, gap="medium")
        with left, st.container(key="module_outcomes"):
            group, heading = chart_header("Phân nhóm kết quả", list(OUTCOME_GROUPS), "outcome_grouping")
            labels = {"Học vấn": EDUCATION_LABELS, "Nhóm tuổi": AGE_LABELS}.get(group, {})
            rows = [{**row, "label": labels.get(row["label"], row["label"])} for row in report["grouped"][group]]
            heading.html(charts.chart_heading("Không hoàn thành theo nhóm",
                                              "Fail và Withdrawn trên tổng lượt có kết quả của từng nhóm."))
            show_chart("module_outcomes", charts.by_group(rows) if rows else None)
        with right, st.container(key="period_outcomes"):
            mode, heading = chart_header("Phạm vi thời gian",
                                         ("Xu hướng qua các kỳ mở", "Thời điểm đăng ký và rút học"), "timeline_mode")
            if mode == "Xu hướng qua các kỳ mở":
                rows = report["periods"]
                caption = "Cột là số lượt học (trái). Đường là tỷ lệ không hoàn thành (phải)."
                figure = charts.by_period(rows, periods) if rows else None
            else:
                caption = "Ngày tính từ lúc bắt đầu kỳ. Nhóm rút học lấy từ nhãn Withdrawn."
                figure = charts.by_relative_time(report["timing"]) if report["metrics"]["n"] else None
            heading.html(charts.chart_heading("Diễn biến theo thời gian", caption))
            show_chart("period_outcomes", figure)


def show_behaviors(report):
    with st.container(key="behavior_charts_row"):
        left, right = st.columns(2, gap="medium")
        with left, st.container(key="activity_week"):
            measure, heading = chart_header("Độ đo tương tác", list(ACTIVITY_MEASURES), "activity_measure")
            rows = report["activities"][measure]
            heading.html(charts.chart_heading("Tương tác tuần đầu và kết quả",
                                              "Cơ cấu kết quả cuối kỳ theo các nhóm tương tác trong ngày 0–6."))
            figure = charts.by_week_activity(rows, ACTIVITY_MEASURES[measure][2]) if rows else None
            show_chart("activity_week", figure, "Không có lượt học đủ điều kiện đo tương tác tuần đầu.")
        with right, st.container(key="submitted_deadline"):
            mode, heading = chart_header("Độ đo bài nộp", ("Tỷ lệ nộp đúng hạn", "Khối lượng bài nộp"),
                                         "submission_measure")
            if mode == "Tỷ lệ nộp đúng hạn":
                caption = "Tính trên bài có ngày nộp và hạn nộp, bỏ kết quả chuyển kỳ."
                rows = [row for row in report["submissions"] if row["n"] > 0]
                figure = charts.by_deadline(rows) if rows else None
            else:
                caption = "Số bài TMA, CMA và Exam đã nộp, bỏ kết quả chuyển kỳ."
                rows = [row for row in report["submissions"] if row["tma"] + row["cma"] + row["exam"] > 0]
                figure = charts.by_submission_type(rows) if rows else None
            heading.html(charts.chart_heading("Hành vi nộp bài theo kết quả", caption))
            show_chart("submitted_deadline", figure, "Không có bài nộp phù hợp trong phạm vi đã chọn.")


def render_overview():
    st.html("""
      <header class="overview-hero">
        <div class="overview-hero-copy">
          <h1>OVERVIEW</h1>
          <p>Khám phá kết quả học phần, tương tác VLE và hành vi nộp bài.</p>
        </div>
        <div class="overview-dataset"><strong>OULAD</strong><span>Dữ liệu lịch sử 2013–2014</span></div>
      </header>
    """)

    try:
        snapshot = snapshot_directory()
        if not snapshot.is_dir():
            raise FileNotFoundError(snapshot)
    except (OSError, KeyError, ValueError):
        st.error("Không tìm thấy bộ dữ liệu Tổng quan. Chạy `python build_data.py` để tạo dữ liệu.")
        st.stop()

    catalog = cached_catalog(snapshot)
    filters, axis_periods = show_filters(catalog)
    report = cached_overview(snapshot, filters)
    if report["metrics"]["n"] == 0:
        st.warning("Không có lượt học trong phạm vi đã chọn.")
    show_kpis(report["metrics"])
    show_outcomes(report, axis_periods)
    show_behaviors(report)
    with st.container(key="overview_footer"):
        st.caption("KPI kết quả dùng lượt học làm mẫu số. KPI tương tác dùng lượt đủ điều kiện trong ngày 0–6. "
                   "Nguồn [Open University Learning Analytics Dataset](https://doi.org/10.24432/C5KK69) · CC BY 4.0.")


def main():
    st.set_page_config(page_title="DS317", layout="wide", initial_sidebar_state="expanded")
    st.html(ROOT / "overview.css")
    overview = st.Page(render_overview, title="OVERVIEW", default=True)
    quality = st.Page(quality_page.render, title="CLDL", url_path="cldl")
    evaluation = st.Page(model_evaluation.render, title="Đánh giá mô hình", url_path="danh-gia-mo-hinh")
    predictions = st.Page(prediction_page.render, title="Dự đoán & cảnh báo", url_path="du-doan")
    pages = (overview, quality, evaluation, predictions)
    active_page = st.navigation(pages, position="hidden")
    with st.sidebar:
        st.html('<div class="sidebar-brand">DS317</div>')
        with st.container(key="sidebar_links", gap="small"):
            for page in pages:
                st.page_link(page, width="stretch")
    active_page.run()


if __name__ == "__main__":
    main()
