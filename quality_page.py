"""Streamlit page for the before/after OULAD data-quality report."""

from html import escape
from time import sleep

import pandas as pd
import streamlit as st

import quality_charts as charts
from charts import chart_heading
from overview import count_text
from quality_data import (
    ALL_PERIODS, ALL_TABLES, DIMENSIONS, ROOT, TABLES, ReportChangedError, load_reports, report_inputs, scope_rows,
)

ALL_DIMENSIONS = "ALL_DIMENSIONS"
BASES = {"rule": "Quy tắc dữ liệu", "internal_reference": "Tham chiếu nội bộ",
         "diagnostic": "Chẩn đoán", "operational": "Mốc nghiệp vụ"}
UNITS = {"row": "Dòng", "cell": "Ô", "offering_assessment_group": "Nhóm bài đánh giá"}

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
    st.caption("Điểm thẻ dùng `rule_mean`, trung bình đều các quy tắc có điểm trong từng phạm vi. "
               "Độ phủ là số phép đo thực hiện được chia số phép đo thuộc phạm vi. "
               "Phép đo nộp đúng hạn loại bài chuyển điểm và bài thi thiếu hạn.")


def plot(key, chart, empty_message):
    if chart is None:
        st.info(empty_message)
    else:
        st.plotly_chart(chart, key=key, theme=None, width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def available_select(label, options, key, all_value, all_label, *, format_func=str):
    choices = (all_value, *options)
    if st.session_state.get(key, all_value) not in choices:
        st.session_state[key] = all_value
    return st.selectbox(label, choices, key=key,
                        format_func=lambda value: all_label if value == all_value else format_func(value))


def movers_chart(reports):
    with st.container(key="chart_head_dq_movers", horizontal=True, vertical_alignment="top"):
        heading = st.empty()
        with st.popover("Bộ lọc", help="Chỉ áp dụng cho biểu đồ Biến động theo quy tắc."):
            mode = st.selectbox("Chế độ", ("Chênh lệch điểm", "Vi phạm còn lại"), key="dq_rule_chart_mode")
            show_delta = mode == "Chênh lệch điểm"
            field = "score_delta_pp" if show_delta else "after_violations"
            period_rows = [row for row in reports["rules_period"] if row["main"] and row[field]]
            periods = sorted({row["presentation"] for row in period_rows})
            selected_period = available_select("Kỳ mở", periods, "dq_movers_period", ALL_PERIODS, "Tất cả kỳ mở")
            if selected_period == ALL_PERIODS:
                rows = [row for row in reports["rules"] if row["main"] and row[field]]
            else:
                rows = [row for row in period_rows if row["presentation"] == selected_period]

            tables = sorted({row["table"] for row in rows})
            selected_table = available_select("Bảng nguồn", tables, "dq_movers_table", ALL_TABLES, "Tất cả bảng")
            rows = [row for row in rows if selected_table in (ALL_TABLES, row["table"])]
            dimensions = tuple(dimension for dimension in DIMENSIONS if any(row["dimension"] == dimension for row in rows))
            selected_dimension = available_select("Khía cạnh", dimensions, "dq_movers_dimension",
                                                  ALL_DIMENSIONS, "Tất cả khía cạnh", format_func=DIMENSIONS.__getitem__)
            rows = [row for row in rows if selected_dimension in (ALL_DIMENSIONS, row["dimension"])]
    summary = "Chênh lệch điểm" if show_delta else "Vi phạm còn lại"
    scope = (f"{summary} · {('Tất cả kỳ mở' if selected_period == ALL_PERIODS else selected_period)} · "
             f"{('Tất cả bảng' if selected_table == ALL_TABLES else selected_table)} · "
             f"{DIMENSIONS.get(selected_dimension, 'Tất cả khía cạnh')}")
    heading.html(chart_heading("Biến động theo quy tắc", scope))
    plot("dq_rule_changes", charts.rule_chart(rows, show_delta=show_delta),
         "Không có quy tắc chính phù hợp trong phạm vi của biểu đồ.")


def visualizations(scores, reports, table, period):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="dq_scores_plot"):
        st.html(chart_heading("So sánh sáu khía cạnh", "Điểm rule_mean trước và sau clean trong phạm vi đang chọn."))
        ordered = sorted(scores, key=lambda row: tuple(DIMENSIONS).index(row["dimension"]))
        figure = charts.score_comparison(ordered) if any(
            row["before_score"] is not None or row["after_score"] is not None for row in ordered
        ) else None
        plot("dq_score_comparison", figure, "Không có điểm trong phạm vi đã chọn.")

    with right, st.container(key="dq_rules_plot"):
        movers_chart(reports)

    with st.container(key="dq_trend_plot"):
        rows = sorted((row for row in reports["scorecard_period"] if row["table"] == table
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


def grain_counts_label(row, stage):
    measured, total = row[f"{stage}_grains_measured"], row[f"{stage}_grains_total"]
    if measured is None or total is None:
        return "N/A"
    return f"{count_text(measured)} / {count_text(total)}"


def grain_details(reports, table, period):
    dimensions = tuple(dimension for dimension in DIMENSIONS if dimension != "Accuracy")
    with st.container(key="dq_grain_panel"):
        with st.container(key="chart_head_dq_grains", horizontal=True, vertical_alignment="top"):
            st.html(chart_heading("Điểm theo bảng và kỳ mở", "grain_mean lấy trung bình điểm trên các dòng đo được. "
                                  "Chính xác theo tham chiếu nội bộ được tổng hợp ở cấp quy tắc."))
            with st.popover("Bộ lọc", help="Chỉ áp dụng cho bảng grain_mean."):
                dimension = available_select("Khía cạnh", dimensions, "dq_grain_dimension", ALL_DIMENSIONS,
                                             "Tất cả khía cạnh", format_func=DIMENSIONS.__getitem__)
                split_periods = period == ALL_PERIODS and st.checkbox("Tách theo từng kỳ mở", key="dq_grain_split")

        source = "scorecard_period" if split_periods or period != ALL_PERIODS else "scorecard"
        rows = [row for row in reports[source]
                if row["table"] != ALL_TABLES and table in (ALL_TABLES, row["table"])
                and (split_periods or row["presentation"] == period)
                and row["dimension"] in dimensions
                and dimension in (ALL_DIMENSIONS, row["dimension"])]
        if not rows:
            st.info("Không có điểm cấp bảng trong phạm vi đang chọn.")
            return

        order = tuple(DIMENSIONS)
        rows.sort(key=lambda row: (row["table"], row["presentation"], order.index(row["dimension"])))
        st.dataframe([{
            "Bảng": row["table"],
            "Kỳ mở": "Tất cả kỳ mở" if row["presentation"] == ALL_PERIODS else row["presentation"],
            "Khía cạnh": DIMENSIONS[row["dimension"]],
            "Trước": charts.measurement_label(row["before_grain_mean"]),
            "Sau": charts.measurement_label(row["after_grain_mean"]),
            "Chênh lệch": charts.delta_label(row["grain_mean_delta_pp"]),
            "Dòng đo / tổng trước": grain_counts_label(row, "before"),
            "Dòng đo / tổng sau": grain_counts_label(row, "after"),
        } for row in rows], hide_index=True, width="stretch", height=330)


def rule_status(row):
    if row["comparison_state"] == "different_measured_rule_sets":
        return "Khác tập quy tắc có điểm"
    delta = row["score_delta_pp"]
    if delta is None:
        return "Chưa đủ điểm đối chiếu"
    return "Cải thiện" if delta > 0 else "Giảm điểm" if delta < 0 else "Không đổi"


def heat_style(change, scale):
    if change in (None, 0):
        return ""
    target, ink = ((105, 196, 211), "#174a58") if change > 0 else ((244, 153, 111), "#702c1d")
    strength = 0.23 + 0.62 * min(abs(change) / scale, 1)
    color = ", ".join(str(round(255 + (channel - 255) * strength)) for channel in target)
    return f"background-color: rgb({color}); color: {ink}; font-weight: 600"


def heatmap_table(records, rules):
    table = pd.DataFrame(records)

    def colors(frame):
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        score_change = [row["score_delta_pp"] for row in rules]
        coverage_change = [100 * (row["after_coverage"] - row["before_coverage"])
                           if row["after_coverage"] is not None and row["before_coverage"] is not None else None
                           for row in rules]
        for columns, changes in ((('Sau', 'Chênh lệch'), score_change), (('Độ phủ sau',), coverage_change)):
            scale = max((abs(change) for change in changes if change), default=1)
            cells = [heat_style(change, scale) for change in changes]
            for column in columns:
                styles[column] = cells
        return styles

    return table.style.apply(colors, axis=None)


def rule_details(rows):
    left, middle, right = st.columns(3)
    with left:
        options = tuple(dimension for dimension in DIMENSIONS if any(row["dimension"] == dimension for row in rows))
        dimension = available_select("Khía cạnh", options, "dq_detail_dimension", ALL_DIMENSIONS,
                                     "Tất cả khía cạnh", format_func=DIMENSIONS.__getitem__)
    with middle:
        rule_set = st.selectbox("Bộ quy tắc", ("Quy tắc chính", "Tất cả quy tắc", "Quy tắc chẩn đoán"), key="dq_rule_set")
    with right:
        state = st.selectbox("Trạng thái", ("Tất cả trạng thái", "Có thay đổi", "Còn vi phạm", "Chưa đủ điểm"),
                             key="dq_rule_state")
    rows = [row for row in rows if dimension in (ALL_DIMENSIONS, row["dimension"])]
    if rule_set != "Tất cả quy tắc":
        rows = [row for row in rows if row["main"] == (rule_set == "Quy tắc chính")]
    if state == "Có thay đổi":
        rows = [row for row in rows if row["score_delta_pp"]]
    elif state == "Còn vi phạm":
        rows = [row for row in rows if row["after_violations"]]
    elif state == "Chưa đủ điểm":
        rows = [row for row in rows if row["comparison_state"] != "comparable"]
    if not rows:
        st.info("Không có quy tắc phù hợp với bộ lọc.")
        return

    rows = sorted(rows, key=lambda row: (not bool(row["score_delta_pp"]), -abs(row["score_delta_pp"] or 0),
                                         -(row["after_violations"] or 0), row["rule_id"]))
    display = [{
        "Quy tắc": row["rule"], "Bảng": row["table"],
        "Khía cạnh": "Chính xác (nội bộ)" if row["basis"] == "internal_reference" else DIMENSIONS[row["dimension"]],
        "Trước": charts.measurement_label(row["before_score"]), "Sau": charts.measurement_label(row["after_score"]),
        "Chênh lệch": charts.delta_label(row["score_delta_pp"]),
        "Lỗi trước": row["before_violations"], "Lỗi sau": row["after_violations"],
        "Đã đo trước": row["before_eligible"], "Đã đo sau": row["after_eligible"],
        "Độ phủ trước": charts.measurement_label(row["before_coverage"]),
        "Độ phủ sau": charts.measurement_label(row["after_coverage"]), "Trạng thái": rule_status(row),
    } for row in rows]
    st.html(f"""
        <div class="dq-heat-legend" aria-label="Chú giải màu thay đổi trong bảng">
          <span>{count_text(len(rows))} quy tắc</span>
          <span><i class="dq-heat-up"></i> Điểm hoặc độ phủ tăng</span>
          <span><i class="dq-heat-down"></i> Điểm hoặc độ phủ giảm</span>
          <span>Màu đậm hơn khi thay đổi lớn hơn</span>
        </div>
    """)
    st.dataframe(heatmap_table(display, rows), hide_index=True, width="stretch", height=360)
    by_rule = {row["rule_id"]: row for row in rows}
    if st.session_state.get("dq_rule_detail") not in by_rule:
        st.session_state["dq_rule_detail"] = None
    selected = st.selectbox("Xem mẫu số và căn cứ của quy tắc", tuple(by_rule), index=None,
                            key="dq_rule_detail", placeholder="Chọn một quy tắc",
                            format_func=lambda key: f"{by_rule[key]['table']} · {by_rule[key]['rule']}")
    if selected is not None:
        show_rule_counts(by_rule[selected])


def show_rule_counts(row):
    st.caption(f"Đơn vị {UNITS.get(row['unit'], row['unit'])} · Căn cứ {BASES.get(row['basis'], row['basis'])}")
    measures = {"units": "Tổng đơn vị", "applicable": "Thuộc phạm vi", "eligible": "Đã đo",
                "unmeasured": "Thuộc phạm vi nhưng chưa đo được", "passed": "Đạt", "violations": "Vi phạm"}
    st.dataframe([{"Độ đo": label, "Trước": row[f"before_{field}"], "Sau": row[f"after_{field}"]}
                  for field, label in measures.items()], hide_index=True, width="stretch")


def clean_audit(reports, table):
    stats = [row for row in reports.get("clean_tables", []) if table in (ALL_TABLES, row["table"])]
    actions = [row for row in reports.get("clean_actions", []) if table in (ALL_TABLES, row["table"])]
    st.caption("Nhật ký ghi theo bảng cho cả lần clean và áp dụng bộ lọc Bảng nguồn.")
    if not stats:
        st.info("Chưa có nhật ký can thiệp cho phạm vi này.")
        return
    st.dataframe([{
        "Bảng": row["table"], "Dòng trước": row["rows_before"], "Dòng sau": row["rows_after"],
        "Dòng trùng đã loại": row["exact_duplicate_rows_removed"], "Ô đổi dấu ?": row["question_mark_cells"],
        "IMD đã chuẩn hóa": row["imd_values_standardized"], "Click trước": row["clicks_before"],
        "Click sau": row["clicks_after"], "Click đã loại": row["clicks_removed"],
    } for row in stats], hide_index=True, width="stretch")
    action_names = {"question_mark_to_empty": "Đổi dấu ? thành ô trống",
                    "normalize_10_20_percent": "Chuẩn hóa IMD 10–20%",
                    "remove_exact_duplicate_row": "Loại dòng trùng toàn bộ trường"}
    if actions:
        st.dataframe([{"Bảng": row["table"], "Cột": row["column"] or "Toàn dòng",
                       "Can thiệp": action_names.get(row["action"], row["action"]), "Số tác động": row["affected"]}
                      for row in actions], hide_index=True, width="stretch")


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
        source, reports = current_report()
    except (OSError, ValueError) as error:
        st.error(f"Không đọc được báo cáo CLDL. Kiểm tra các CSV kết quả đo. {error}")
        return

    table, period = filters(reports)
    suffix = "" if period == ALL_PERIODS else "_period"
    scores = scope_rows(reports[f"scorecard{suffix}"], table, period, scorecard=True)
    rules = scope_rows(reports[f"rules{suffix}"], table, period)
    references = scope_rows(reports.get(f"references{suffix}", ()), table, period)
    if any(row.get("accuracy_basis") == "internal_reference" for row in scores):
        rules.extend({**row, "dimension": "Accuracy", "main": True}
                     for row in references if row["basis"] == "internal_reference")
    score_cards(scores)
    visualizations(scores, reports, table, period)
    grain_details(reports, table, period)

    with st.container(key="dq_details"):
        rule_tab, audit_tab = st.tabs(("Chi tiết quy tắc", "Nhật ký can thiệp"))
        with rule_tab:
            rule_details(rules)
        with audit_tab:
            clean_audit(reports, table)
    st.caption(f"Nguồn số liệu · {source}. N/A là phạm vi chưa có quy tắc chính hoặc thiếu căn cứ để đo hay đối chiếu.")
