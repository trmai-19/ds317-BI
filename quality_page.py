"""Streamlit page for the before/after OULAD data-quality report."""

from html import escape
from time import sleep

import streamlit as st

import quality_charts as charts
from charts import chart_heading
from overview import MISSING_VALUE
from quality_data import (
    ALL_PERIODS, ALL_TABLES, DIMENSIONS, ROOT, TABLES, ReportChangedError, load_reports, report_inputs, scope_rows,
)

read_quality = st.cache_data(show_spinner=False, max_entries=8)(load_reports)


def current_report():
    for attempt in range(3):
        try:
            source, inputs = report_inputs()
            return source, read_quality(inputs)
        except (FileNotFoundError, ReportChangedError):
            if attempt == 2:
                raise
            sleep(.05)


def reset_filters():
    st.session_state["dq_table"] = ALL_TABLES
    st.session_state["dq_period"] = ALL_PERIODS


def filters(reports):
    periods = sorted({row["presentation"] for row in reports["scorecard_period"]})
    with st.container(key="dq_filters", gap="small"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown("#### Phạm vi điểm CLDL")
            st.button("Đặt lại bộ lọc", key="dq_reset", type="tertiary", on_click=reset_filters)
        left, right = st.columns(2)
        with left:
            table = st.selectbox("Bảng nguồn", (ALL_TABLES, *TABLES), key="dq_table",
                                 format_func=lambda value: "Tất cả bảng" if value == ALL_TABLES else value)
        with right:
            period = st.selectbox("Kỳ mở", (ALL_PERIODS, *periods), key="dq_period",
                                  format_func=lambda value: "Tất cả kỳ mở" if value == ALL_PERIODS else value)
    return table, period


def score_cards(rows):
    found = {row["dimension"]: row for row in rows}
    cards = []
    for dimension, title in DIMENSIONS.items():
        row = found.get(dimension, {})
        before, after, delta = (row.get(key) for key in ("before_score", "after_score", "score_delta_pp"))
        change_class = "dq-change-positive" if delta and delta > 0 else "dq-change-negative" if delta else ""
        if delta is not None:
            change = charts.delta_label(delta)
        elif dimension == "Accuracy" and before is None and after is None:
            change = "Chưa có điểm đối chiếu trong phạm vi này"
        elif not (row.get("before_rules_defined") or row.get("after_rules_defined")):
            change = "Chưa có quy tắc chính cho phạm vi này"
        elif row.get("comparison_state") == "different_measured_rule_sets":
            change = "Hai phía khác tập quy tắc có điểm"
        else:
            change = "Chưa đủ căn cứ để đo hoặc đối chiếu"
        coverages = (row.get("before_coverage"), row.get("after_coverage"))
        coverage = "Độ phủ " + " → ".join(map(charts.measurement_label, coverages)) if any(
            value is not None for value in coverages
        ) else ""
        scope = ""
        if dimension == "Timeliness":
            scope = "Đăng ký đến ngày khai giảng (ngày 0) · Nộp bài đến hạn theo lịch đánh giá."
        elif row.get("accuracy_basis") == "internal_reference":
            scope = "Điểm theo tham chiếu nội bộ OULAD."
        cards.append(f"""
            <article class="dq-score">
              <div class="dq-score-label">{escape(title)}</div>
              <div class="dq-score-values">
                <div><span>Trước</span><strong class="dq-before">{charts.measurement_label(before)}</strong></div>
                <div><span>Sau</span><strong class="dq-after">{charts.measurement_label(after)}</strong></div>
              </div>
              <div class="dq-score-caption"><strong class="{change_class}">{escape(change)}</strong>
              <span>{escape(coverage)}</span></div>
              {f'<p class="dq-score-scope">{escape(scope)}</p>' if scope else ''}
            </article>
        """)
    st.html('<section class="dq-score-grid" aria-label="Sáu khía cạnh chất lượng dữ liệu">' + "".join(cards) + "</section>")


def plot(key, chart, empty_message):
    if chart is None:
        st.info(empty_message)
    else:
        st.plotly_chart(chart, key=key, theme=None, width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def visualizations(scores, rules, period_scores, table, period):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="dq_scores_plot"):
        st.html(chart_heading("So sánh sáu khía cạnh", "Điểm trung bình theo quy tắc trước và sau làm sạch."))
        ordered = sorted(scores, key=lambda row: tuple(DIMENSIONS).index(row["dimension"]))
        figure = charts.score_comparison(ordered) if any(
            row["before_score"] is not None or row["after_score"] is not None for row in ordered
        ) else None
        plot("dq_score_comparison", figure, "Không có điểm trong phạm vi đã chọn.")

    with right, st.container(key="dq_rules_plot"):
        st.html(chart_heading("Vi phạm còn lại sau làm sạch",
                              "Tối đa 6 quy tắc chính có tỷ lệ vi phạm cao nhất trên số đơn vị đã đo."))
        measured_rules = [row for row in rules if row["main"] and row["after_eligible"]
                          and row["after_violations"] is not None]
        empty_message = ("Các quy tắc chính đã đo trong phạm vi này đều đạt." if measured_rules
                         else "Chưa có quy tắc chính đo được trong phạm vi này.")
        plot("dq_remaining_violations", charts.remaining_violations(measured_rules), empty_message)

    with st.container(key="dq_trend_plot"):
        rows = sorted((row for row in period_scores if row["table"] == table
                       and row["presentation"].endswith(("B", "J"))), key=lambda row: row["presentation"])
        measured = {row["dimension"] for row in rows if row["before_score"] is not None or row["after_score"] is not None}
        order = ("Uniqueness", *(dimension for dimension in DIMENSIONS if dimension != "Uniqueness"))
        options = tuple(dimension for dimension in order if dimension in measured)
        with st.container(key="chart_head_dq_trend_dimension", horizontal=True, vertical_alignment="top"):
            st.html(chart_heading("Diễn biến qua các kỳ mở",
                                  "Giữ các kỳ có mã thời gian để đối chiếu. Điểm lớn hơn đánh dấu kỳ đang chọn."))
            if options:
                if st.session_state.get("dq_trend_dimension", options[0]) not in options:
                    st.session_state["dq_trend_dimension"] = options[0]
                dimension = st.selectbox("Khía cạnh theo kỳ", options, key="dq_trend_dimension", width=174,
                                         label_visibility="collapsed", format_func=DIMENSIONS.__getitem__)
            else:
                dimension = None
        selected = [row for row in rows if row["dimension"] == dimension]
        trend = charts.period_trend(selected, period) if selected else None
        plot("dq_period_trend", trend, "Không có điểm theo kỳ cho khía cạnh và bảng này.")


def render():
    st.html(ROOT / "quality.css")
    st.html("""
      <header class="overview-hero dq-hero">
        <div class="overview-hero-copy">
          <h1>Chất lượng dữ liệu</h1>
          <p>Đối chiếu điểm, độ phủ và vi phạm trước và sau khi làm sạch OULAD.</p>
        </div>
        <div class="overview-dataset"><strong>OULAD</strong><span>7 bảng nguồn · 6 khía cạnh</span></div>
      </header>
    """)
    try:
        _, reports = current_report()
    except (OSError, ValueError) as error:
        st.error(f"Không đọc được báo cáo CLDL. Kiểm tra các CSV kết quả đo. {error}")
        return

    table, period = filters(reports)
    suffix = "" if period == ALL_PERIODS else "_period"
    scores = scope_rows(reports[f"scorecard{suffix}"], table, period, scorecard=True)
    rules = scope_rows(reports[f"rules{suffix}"], table, period)
    score_cards(scores)
    visualizations(scores, rules, reports["scorecard_period"], table, period)
