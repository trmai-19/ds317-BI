"""Explain the observed errors of the two deployed classifiers."""

from hashlib import blake2s
from html import escape
from unicodedata import combining, normalize

import pandas as pd
import streamlit as st

import error_analysis_charts as charts
from charts import chart_heading
from error_analysis_data import (alert_counts, bootstrap_macro_f1, drift_scores, error_groups, error_pairs,
                                 load_analysis, profile_summary)
from model_evaluation_data import FEATURES
from overview import ROOT, count_text, percent_text, rate
from prediction_data import ALERT_THRESHOLD, OUTCOMES
from prediction_runtime import MODEL_CONFIGS


read_analysis = st.cache_data(show_spinner=False)(load_analysis)
read_bootstrap = st.cache_data(show_spinner=False)(bootstrap_macro_f1)
PAGE_SIZE = 20
PAGE_KEY = "error_cases_page"
SELECTION_KEY = "error_cases_revision"


def plot(figure, key):
    st.plotly_chart(figure, key=key, width="stretch", theme=None,
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def cards(items, *, compact=False):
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
    layout = "error-kpis error-case-kpis" if compact else "error-kpis"
    st.html(f'<section class="overview-kpi-grid {layout}">' + "".join(rendered) + "</section>")


def key_metrics(frame, test):
    counts = alert_counts(frame)
    errors = int((~frame["correct"]).sum())
    cards((
        ("Macro-F1 trên Test", percent_text(test["macro_f1"]), "Trung bình F1 của 4 lớp", "overview-kpi-primary"),
        ("Lượt dự báo sai", count_text(errors), percent_text(rate(errors, len(frame))) + " tập Test", ""),
        ("Bỏ sót nguy cơ", count_text(counts["fn"]),
         percent_text(rate(counts["fn"], counts["tp"] + counts["fn"])) + f" lượt có nguy cơ · ngưỡng {ALERT_THRESHOLD:.0%}", "overview-kpi-fail"),
        ("Cảnh báo nhầm", count_text(counts["fp"]),
         percent_text(rate(counts["fp"], counts["fp"] + counts["tn"])) + f" lượt không có nguy cơ · ngưỡng {ALERT_THRESHOLD:.0%}", "overview-kpi-withdrawn"),
    ))


def macro_analysis(selected):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="error_class_f1", height="stretch"):
        st.html(chart_heading("Lớp nào làm giảm Macro-F1",
                              "Đường nét đứt là Macro-F1. Mỗi lớp có trọng số như nhau."))
        plot(charts.class_f1(selected["class_scores"], selected["test"]["macro_f1"]), "error_class_f1_plot")
    with right, st.container(key="error_balance", height="stretch"):
        st.html(chart_heading("Ảnh hưởng của cân bằng lớp",
                              "So sánh ba chiến lược S0, S1, S2 trên cùng bộ đặc trưng F2-GP."))
        plot(charts.balance_comparison(selected["balance"]), "error_balance_plot")


def reset_selection():
    st.session_state[SELECTION_KEY] = st.session_state.get(SELECTION_KEY, 0) + 1


def reset_cases():
    st.session_state[PAGE_KEY] = 1
    reset_selection()


def move_page(step):
    st.session_state[PAGE_KEY] += step
    reset_selection()


def search_text(value):
    return "".join(char for char in normalize("NFD", value.casefold()) if not combining(char)).replace("đ", "d")


def select_pair(pairs):
    options = [(row["actual"], row["predicted"]) for row in pairs]
    by_pair = {(row["actual"], row["predicted"]): row for row in pairs}
    if st.session_state.get("error_selected_pair") not in options:
        st.session_state["error_selected_pair"] = ("Fail", "Pass") if ("Fail", "Pass") in options else options[0]
    pair = st.selectbox(
        "Nhóm dự báo sai", options, key="error_selected_pair", on_change=reset_cases,
        format_func=lambda value: f"{charts.group_name(*value)} · {count_text(by_pair[value]['count'])} lượt",
        width=430, label_visibility="collapsed",
    )
    return pair


def group_analysis(frame, groups):
    summary = profile_summary(frame, groups)
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="error_profile", height="stretch"):
        st.html(chart_heading("Hồ sơ đặc trưng của ba nhóm",
                              "Ô hiển thị trung vị hoặc tỷ lệ, màu biểu diễn độ lệch chuẩn hóa so với tập Test."))
        plot(charts.group_profile(summary, groups), "error_profile_plot")
    with right, st.container(key="error_group_distribution", height="stretch"):
        with st.container(key="chart_head_error_distribution", horizontal=True, vertical_alignment="top"):
            st.html(chart_heading("Sự chồng lấn hành vi học tập", "So sánh phân phối của nhóm sai với hai nhóm đúng."))
            field = st.selectbox("Đặc trưng", ("total_clicks", "active_days", "clicks_week_4",
                                             "active_rate_last_7d", "days_since_last_vle",
                                             "module_active_rate_last_7d_percentile"),
                                 format_func=charts.measure_label, key="error_distribution_measure",
                                 label_visibility="collapsed", width=195)
        plot(charts.group_distribution(groups, field), "error_group_distribution_plot")
    return summary


def page_navigation(page, total_pages, start, stop, total):
    with st.container(key="error_case_navigation", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center", gap="small"):
        st.markdown(f"**{count_text(start + 1)}–{count_text(stop)} / {count_text(total)} lượt**"
                    " · Tick ô đầu hàng để xem.", width="content")
        with st.container(key="error_case_pager", horizontal=True, width="content",
                          vertical_alignment="center", gap="small"):
            st.button("‹", key="error_cases_previous", help="Trang trước", disabled=page == 1,
                      on_click=move_page, args=(-1,), width=38)
            st.markdown("Trang", width="content")
            st.number_input("Trang", min_value=1, max_value=total_pages, step=1, key=PAGE_KEY,
                            disabled=total_pages == 1, label_visibility="collapsed", width=74, on_change=reset_selection)
            st.markdown(f"/ {count_text(total_pages)}", width="content")
            st.button("›", key="error_cases_next", help="Trang sau", disabled=page == total_pages,
                      on_click=move_page, args=(1,), width=38)


def feature_table(case, summary, groups):
    rows = []
    for row in summary:
        field = row["field"]
        if field == "missed_rate":
            value = "Chưa có bài đến hạn" if case["n_assessments_due_by_day27"] == 0 else (
                "Có" if case["n_missed_due_by_day27"] > 0 else "Không")
        else:
            observed = case[field]
            value = charts.measure_text(field, None if pd.isna(observed) else observed)
        rows.append((charts.measure_label(field), value,
                     charts.measure_text(field, row["cells"][0]["value"]),
                     charts.measure_text(field, row["cells"][2]["value"])))
    st.table(pd.DataFrame(rows, columns=["Đặc trưng", "Lượt đang xem", charts.group_name(*groups[0][:2]),
                                         charts.group_name(*groups[2][:2])]), hide_index=True)


def case_detail(case, groups, summary, shap):
    title = f"Chi tiết ca sai {case['case_code']} · Học phần {case['code_module']}"
    st.dialog(title, width="large", on_dismiss=reset_selection)(case_content)(case, groups, summary, shap)


def case_content(case, groups, summary, shap):
    actual, predicted = case["y_true"], case["y_pred"]
    with st.container(key="error_case_detail", gap="small"):
        cards((
            ("Kết quả thực tế", OUTCOMES[actual], "", "overview-kpi-engagement"),
            ("Kết quả dự báo", OUTCOMES[predicted], "", "overview-kpi-fail"),
            ("Xác suất lớp thực tế", percent_text(case[f"p_{actual}"]), "", ""),
            ("Xác suất lớp dự báo", percent_text(case[f"p_{predicted}"]), "", "overview-kpi-primary"),
        ), compact=True)
        samples = shap["samples"][case["case_id"]]
        left, right = st.columns(2, gap="medium")
        with left, st.container(key="error_shap_predicted", height="stretch"):
            st.markdown(f"#### Vì sao dự báo {OUTCOMES[predicted]}")
            plot(charts.local_waterfall(samples[predicted], shap["unit"]), "error_case_shap_pred")
        with right, st.container(key="error_shap_actual", height="stretch"):
            st.markdown(f"#### Giải thích lớp thực tế {OUTCOMES[actual]}")
            plot(charts.local_waterfall(samples[actual], shap["unit"]), "error_case_shap_true")
        st.markdown("#### Đối chiếu dữ liệu học tập")
        feature_table(case, summary, groups)


def error_cases(groups, summary, shap):
    errors = groups[1][2]
    rows = errors[errors["has_shap"]]
    with st.container(key="error_cases"):
        with st.container(key="error_cases_toolbar", horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", gap="small"):
            st.markdown("### Ca dự báo sai", width="content")
            with st.container(key="error_cases_controls", horizontal=True, width="content",
                              vertical_alignment="center", gap="small"):
                query = st.text_input("Tìm kiếm ca sai", placeholder="Mã lượt học hoặc học phần",
                                      label_visibility="collapsed", icon=":material/search:", width=300,
                                      key="error_cases_search", on_change=reset_cases).strip()
        if rows.empty:
            st.info("Nhóm lỗi này chưa có ca SHAP đã xuất.")
            return
        if query:
            term = search_text(query)
            rows = rows[rows.apply(lambda row: term in search_text(f"{row['case_code']} {row['code_module']}"), axis=1)]
        rows = rows.sort_values(["confidence", "case_code"], ascending=[False, True])
        if rows.empty:
            st.info("Không tìm thấy lượt học phù hợp.")
            return
        last_page = (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE
        page = min(max(st.session_state.get(PAGE_KEY, 1), 1), last_page)
        st.session_state[PAGE_KEY] = page
        start, stop = (page - 1) * PAGE_SIZE, min(page * PAGE_SIZE, len(rows))
        visible = rows.iloc[start:stop]
        page_navigation(page, last_page, start, stop, len(rows))
        actual, predicted = groups[1][:2]
        pred_col, true_col = f"Xác suất {OUTCOMES[predicted]}", f"Xác suất {OUTCOMES[actual]}"
        entries = pd.DataFrame({
            "Lượt học": visible["case_code"], "Học phần": visible["code_module"],
            pred_col: visible[f"p_{predicted}"], true_col: visible[f"p_{actual}"],
            "Lượt nhấp": visible["total_clicks"], "Ngày tương tác": visible["active_days"],
        }).reset_index(drop=True)
        fingerprint = blake2s("|".join(visible["case_id"]).encode(), digest_size=8).hexdigest()
        event = st.dataframe(entries, hide_index=True, width="stretch", height="content", row_height=35,
                             selection_mode="single-row", on_select="rerun",
                             key=f"error_cases_{fingerprint}_{st.session_state.get(SELECTION_KEY, 0)}",
                             column_config={pred_col: st.column_config.NumberColumn(format="percent"),
                                            true_col: st.column_config.NumberColumn(format="percent")})
        if event.selection.rows and 0 <= event.selection.rows[0] < len(visible):
            case_detail(visible.iloc[event.selection.rows[0]].to_dict(), groups, summary, shap)


def limitations_charts(selected, reference, config):
    frame = selected["rows"]
    with st.expander("Giới hạn dữ liệu và độ ổn định", expanded=False):
        lower, upper = read_bootstrap(frame)
        no_due = int(frame["n_assessments_due_by_day27"].eq(0).sum())
        cards((
            ("Khoảng tin cậy 95% Macro-F1", f"{percent_text(lower)} – {percent_text(upper)}",
             "Bootstrap 1.000 lượt lấy mẫu lại theo sinh viên, trên dự báo Test đã lưu", "overview-kpi-primary"),
            ("Chưa có bài đến hạn tại ngày 27", count_text(no_due),
             percent_text(rate(no_due, len(frame))) + " tập Test", ""),
        ), compact=True)
        left, right = st.columns(2, gap="medium")
        with left, st.container(key="error_feature_comparison", height="stretch"):
            st.html(chart_heading("Đặc trưng bổ sung và Macro-F1", f"Các bộ F tại cùng chiến lược {config.strategy}."))
            plot(charts.feature_comparison(selected["variants"], config.feature_set), "error_feature_comparison_plot")
        with right, st.container(key="error_drift", height="stretch"):
            st.html(chart_heading("Thay đổi phân phối đặc trưng", "PSI giữa Train + Dev và Test. Đường nét đứt ở 0,1 và 0,25."))
            plot(charts.drift_chart(drift_scores(reference, frame)), "error_drift_plot")


def render():
    st.html(ROOT / "error_analysis.css")
    st.html("""
      <header class="overview-hero">
        <div class="overview-hero-copy">
          <h1>Sai sót &amp; hạn chế</h1>
          <p>Phân tích nhóm dự báo sai và giải thích từng lượt học bằng SHAP.</p>
        </div>
      </header>
    """)
    try:
        results, reference = read_analysis()
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Không thể đọc hoặc đối chiếu kết quả thực nghiệm. {error}")
        return

    with st.container(key="error_filter", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        model = st.radio("Mô hình", tuple(MODEL_CONFIGS), horizontal=True,
                         key="error_analysis_model", on_change=reset_cases)
        config = MODEL_CONFIGS[model]
        st.markdown(f"**{FEATURES[config.feature_set]} / {config.strategy}** · {count_text(len(results[model]['rows']))} lượt Test",
                    width="content")
    selected = results[model]
    frame = selected["rows"]
    key_metrics(frame, selected["test"])
    macro_analysis(selected)

    st.markdown("### Phân tích nhóm lỗi")
    actual, predicted = select_pair(error_pairs(selected["matrix"]))
    groups = error_groups(frame, actual, predicted)
    summary = group_analysis(frame, groups)
    error_cases(groups, summary, selected["shap"])
    limitations_charts(selected, reference, config)
