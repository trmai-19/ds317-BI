"""Dashboard for reviewing predicted Fail and Withdrawn enrollments."""

import csv
from collections import Counter
from decimal import Decimal
from html import escape

import pandas as pd
import streamlit as st

import prediction_charts as charts
from charts import chart_heading
from model_evaluation_data import DEFAULT_FEATURE, shap_result
from overview import ROOT, count_text, percent_text
from prediction_data import DIRECTIONS, PREDICTIONS_FILE, WEEK_FIELDS, detail_features, load_predictions


MODEL = "ANN-LSTM v1"
STRATEGY = "S1"
QUEUE_COLUMNS = ("Mã lượt", "Học phần", "Kỳ mở", "Nguy cơ (%)", "Fail (%)", "Withdrawn (%)", "Hướng cảnh báo")


def filters(predictions):
    rows = predictions or []
    periods = sorted({row["period"] for row in rows})
    with st.container(key="alerts_filters"):
        first, second, third = st.columns((1, 1, 1.5))
        with first:
            period = st.selectbox("Kỳ mở", (None, *periods), key="alerts_period",
                                  format_func=lambda value: value or "Tất cả kỳ mở", disabled=not periods)
        period_rows = [row for row in rows if period is None or row["period"] == period]
        modules = sorted({row["module"] for row in period_rows})
        if st.session_state.get("alerts_module") not in (None, *modules):
            st.session_state["alerts_module"] = None
        with second:
            module = st.selectbox("Học phần", (None, *modules), key="alerts_module",
                                  format_func=lambda value: value or "Tất cả học phần", disabled=not modules)
        with third:
            threshold = st.slider("Ngưỡng cảnh báo mô phỏng (%)", 0, 100, 50, key="alerts_threshold")
    return [row for row in period_rows if module is None or row["module"] == module], Decimal(threshold) / 100


def kpis(scope, scored, alerts, *, available):
    direction_counts = Counter(row["direction"] for row in alerts)
    rate = percent_text(len(alerts) / len(scored)) + " trên số lượt đã chấm" if scored else "Tỷ lệ N/A"
    items = (
        ("Lượt đã chấm điểm", len(scored), f"{count_text(len(scope))} lượt trong phạm vi lọc", ""),
        ("Lượt cần rà soát", len(alerts), rate, "overview-kpi-engagement"),
        ("Fail", direction_counts[DIRECTIONS[0]], "Cảnh báo có p_Fail > p_Withdrawn", "overview-kpi-fail"),
        ("Withdrawn", direction_counts[DIRECTIONS[1]], "Cảnh báo có p_Withdrawn > p_Fail", "overview-kpi-withdrawn"),
    )
    cards = []
    for title, value, caption, style in items:
        cards.append(f"""
          <article class="overview-kpi {style}">
            <div class="overview-kpi-label">{escape(title)}</div>
            <div class="overview-kpi-value">{count_text(value) if available else 'N/A'}</div>
            <div class="overview-kpi-caption">{escape(caption if available else 'Chờ điểm dự báo')}</div>
          </article>
        """)
    st.html('<section class="overview-kpi-grid alerts-kpis" aria-label="Chỉ số cảnh báo">' + "".join(cards) + "</section>")
    if direction_counts[DIRECTIONS[2]]:
        st.caption(f"{count_text(direction_counts[DIRECTIONS[2]])} lượt cần rà soát có hai điểm bằng nhau.")


def plot(figure, key):
    st.plotly_chart(figure, key=key, width="stretch", theme=None,
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def chart_empty(message):
    st.html(f'<div class="alerts-chart-empty">{escape(message)}</div>')


def visualizations(scored, alerts, threshold, empty_message):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="alerts_modules"):
        with st.container(key="chart_head_alerts_modules", horizontal=True, vertical_alignment="top"):
            st.html(chart_heading("Cảnh báo theo học phần", "Tỷ lệ tính trên số lượt đã chấm của từng học phần."))
            unit = st.selectbox("Đơn vị biểu đồ", ("Số lượt", "Tỷ lệ"), key="alerts_module_unit",
                                label_visibility="collapsed", width=132, disabled=not scored)
        if scored:
            plot(charts.by_module(scored, alerts, show_rate=unit == "Tỷ lệ"), "alerts_by_module")
        else:
            chart_empty(empty_message)
    with right, st.container(key="alerts_distribution"):
        st.html(chart_heading("Phân bố điểm nguy cơ", f"Vạch hồng đánh dấu ngưỡng {percent_text(threshold)}."))
        if scored:
            plot(charts.score_histogram(scored, threshold), "alerts_histogram")
        else:
            chart_empty(empty_message)
    with st.container(key="alerts_scatter"):
        st.html(chart_heading("Điểm Fail và Withdrawn", "Đường hồng là ngưỡng cảnh báo. Đường xanh đánh dấu hai điểm bằng nhau."))
        if scored:
            plot(charts.risk_scatter(scored, threshold), "alerts_risk_scatter")
        else:
            chart_empty(empty_message)


def case_shap(case):
    if case["period"] != "2014J":
        return
    matching = {}
    for label in ("Fail", "Withdrawn"):
        result = shap_result(MODEL, DEFAULT_FEATURE, STRATEGY, label)
        if result:
            sample = next((row for row in result["samples"] if row["case_id"] == case["case_id"]), None)
            if sample:
                matching[label] = (result["unit"], sample["features"])
    if not matching:
        st.caption("Chưa có kết quả SHAP khớp với lượt này.")
        return

    label = st.selectbox("Lớp giải thích bằng SHAP", tuple(matching), key="alerts_shap_class")
    unit, features = matching[label]
    top = sorted(features, key=lambda feature: -abs(feature["shap_value"]))[:5]
    st.caption(f"Đóng góp vào đầu ra lớp {label} · Đơn vị {unit}")
    st.dataframe([{"Đặc trưng": row["name"], "Đóng góp SHAP": row["shap_value"]} for row in top],
                 hide_index=True, width="stretch")


def case_detail(case):
    st.markdown(f"#### {case['case_id']} · {escape(case['module'])} / {escape(case['period'])}")
    try:
        features = detail_features(case)
    except (OSError, UnicodeError, csv.Error) as error:
        st.warning(f"Không đọc được đặc trưng của lượt học. {error}")
    else:
        if any(features[field] is not None for field in WEEK_FIELDS):
            plot(charts.weekly_clicks(features), "alerts_case_clicks")
        last_vle = features["days_since_last_vle"]
        due = features["n_assessments_due_by_day27"]
        missed = features["n_missed_due_by_day27"]
        last_text = "N/A" if last_vle is None else f"{count_text(last_vle)} ngày"
        missed_text = "Chưa có bài đến hạn" if due == 0 else "N/A" if missed is None else f"{count_text(missed)} bài"
        st.caption(f"Từ lần tương tác VLE gần nhất · {last_text} | Bài đến hạn còn thiếu · {missed_text}")
    try:
        case_shap(case)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(f"Không đọc được giải thích SHAP của lượt học. {error}")


def queue(alerts, *, available, scored):
    with st.container(key="alerts_queue"):
        with st.container(key="chart_head_alerts_queue", horizontal=True, vertical_alignment="top"):
            st.html(chart_heading("Danh sách lượt cần rà soát", "Sắp từ điểm nguy cơ cao nhất."))
            direction = st.selectbox("Hướng cảnh báo", (None, *DIRECTIONS), key="alerts_direction", width=175,
                                     format_func=lambda value: value or "Tất cả hướng", disabled=not alerts)
        rows = sorted((row for row in alerts if direction in (None, row["direction"])),
                      key=lambda row: (-row["risk"], row["case_id"]))
        entries = [{
            "Mã lượt": row["case_id"], "Học phần": row["module"], "Kỳ mở": row["period"],
            "Nguy cơ (%)": round(float(row["risk"] * 100), 2), "Fail (%)": round(float(row["fail"] * 100), 2),
            "Withdrawn (%)": round(float(row["withdrawn"] * 100), 2), "Hướng cảnh báo": row["direction"],
        } for row in rows]
        st.dataframe(pd.DataFrame(entries, columns=QUEUE_COLUMNS), hide_index=True,
                     width="stretch", height=320 if entries else "auto")
        if not rows:
            if available and scored:
                st.caption("Không có lượt đạt ngưỡng theo hướng cảnh báo đã chọn.")
            return

        by_id = {row["case_id"]: row for row in rows}
        if st.session_state.get("alerts_case") not in by_id:
            st.session_state["alerts_case"] = None
        selected = st.selectbox("Xem chi tiết lượt học", tuple(by_id), key="alerts_case", index=None,
                                placeholder="Chọn mã lượt")
        if selected is not None:
            case_detail(by_id[selected])


def render():
    st.html(ROOT / "prediction_page.css")
    st.html("""
      <header class="overview-hero">
        <div class="overview-hero-copy">
          <h1>Dự đoán &amp; cảnh báo</h1>
          <p>Rà soát các lượt học có nguy cơ không hoàn thành học phần ở đầu ngày 28.</p>
        </div>
        <div class="overview-dataset"><strong>Fail + Withdrawn</strong><span>ANN-LSTM v1 · F2-GP / S1</span></div>
      </header>
    """)
    try:
        predictions = load_predictions()
    except (OSError, ValueError, csv.Error) as error:
        predictions = None
        st.error(f"Không đọc được {PREDICTIONS_FILE.name}. {error}")
    else:
        if predictions is None:
            st.info("Đang chờ kết quả dự báo. Đặt `test_predictions.csv` vào `data/predictions/` để xem số liệu.")

    scope, threshold = filters(predictions)
    scored = [row for row in scope if row["risk"] is not None]
    alerts = [row for row in scored if row["risk"] >= threshold]
    kpis(scope, scored, alerts, available=predictions is not None)
    st.caption("Điểm nguy cơ = p_Fail + p_Withdrawn. Một lượt đạt ngưỡng khi điểm nguy cơ lớn hơn hoặc bằng ngưỡng.")
    empty_message = "Chờ kết quả dự báo" if predictions is None else "Phạm vi này chưa có lượt được chấm điểm"
    visualizations(scored, alerts, threshold, empty_message)
    queue(alerts, available=predictions is not None, scored=scored)
