"""Model evaluation page for the DS317 OULAD experiment."""

from html import escape

import streamlit as st

import model_evaluation_charts as charts
from charts import chart_heading
from model_evaluation_data import (
    CLASSES, DEFAULT_FEATURE, FEATURES, METRICS, MODELS, SPLITS, STRATEGIES, class_metrics, confusion_matrix,
    load_report, shap_result,
)
from overview import ROOT, count_text, percent_text


FINAL_MODEL = "ANN-LSTM v1"
SHAP_METHODS = {
    "LR": ("LinearExplainer", "Giải thích logit của lớp chọn trên dữ liệu đã qua tiền xử lý."),
    "LSVC": ("LinearExplainer", "Giải thích điểm decision_function của lớp chọn."),
    "DT": ("TreeExplainer", "Giải thích đóng góp của các biến vào xác suất lớp từ cây quyết định."),
    "RF": ("TreeExplainer", "Giải thích đóng góp của các biến vào xác suất lớp từ rừng cây."),
    "LGBM": ("TreeExplainer", "Giải thích điểm thô theo lớp của mô hình boosting."),
    "TabM": ("PermutationExplainer", "Giải thích xác suất lớp trung bình sau softmax của các thành viên."),
    FINAL_MODEL: ("PermutationExplainer", "Giải thích logit theo lớp, gồm bốn tuần click và các biến còn lại."),
    "EDuHINet adapted": ("PermutationExplainer", "Giải thích logit theo lớp qua chuỗi bốn tuần và nhánh đặc trưng còn lại."),
}


def score_text(value, metric="macro_f1"):
    if value is None:
        return "N/A"
    return f"{value:.4f}".replace(".", ",") if metric == "mcc" else percent_text(value)


def plot(fig, key):
    st.plotly_chart(fig, key=key, theme=None, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def model_picker(key):
    return st.selectbox("Mô hình chi tiết", MODELS, index=MODELS.index(FINAL_MODEL), key=key)


def configuration_pickers(feature_slot, strategy_slot, prefix):
    with feature_slot:
        feature = st.selectbox("Bộ đặc trưng", tuple(FEATURES), index=tuple(FEATURES).index(DEFAULT_FEATURE),
                               key=f"{prefix}_feature")
    with strategy_slot:
        strategy = st.selectbox("Cân bằng lớp", tuple(STRATEGIES), index=1,
                                format_func=STRATEGIES.__getitem__, key=f"{prefix}_strategy")
    return feature, strategy


def score_comparison(scores, model, feature, strategy, split):
    compared = {name: scores.get((name, feature, strategy, split), {}) for name in MODELS}
    metrics = tuple(metric for metric in METRICS if all(row.get(metric) is not None for row in compared.values()))
    controls = metrics if len(metrics) > 1 else ()
    if controls and st.session_state.get("eval_comparison_metric") not in controls:
        st.session_state["eval_comparison_metric"] = controls[0]
    with st.container(key="chart_head_eval_rank", horizontal=True, vertical_alignment="top"):
        st.html(chart_heading("So sánh mô hình", "Màu đậm đánh dấu mô hình đang mở ở phần chi tiết."))
        metric = (st.selectbox("Chỉ số so sánh", controls, format_func=METRICS.__getitem__,
                               label_visibility="collapsed", key="eval_comparison_metric")
                  if controls else "macro_f1")
    rows = [(name, row[metric]) for name, row in compared.items() if row.get(metric) is not None]
    if rows:
        plot(charts.ranking(rows, METRICS[metric], model, percent=metric != "mcc"), "eval_rank")
    else:
        st.info("Chưa có điểm cho cấu hình đang chọn.")


def experiment_summary(report):
    with st.expander("Tổng hợp toàn bộ thực nghiệm", expanded=False):
        st.caption("Số liệu công bố trong báo cáo. Mỗi trung bình có trọng số đều theo cấu hình ở seed 42.")
        st.dataframe([{
            "Mô hình": row["model"], "Macro-F1 Dev TB (18 ô)": score_text(row["dev_average"]),
            "Macro-F1 Test TB (18 ô)": score_text(row["test_average"]),
            "Macro-F1 Test TB (S1)": score_text(row["test_s1_average"]),
            "S1 có Macro-F1 > 40%": row["s1_above_40"],
            "Ô Test đạt đỉnh": f"{FEATURES[row['peak_feature_set']]} / {row['peak_strategy']}",
            "Macro-F1 tại đỉnh": score_text(row["peak_macro_f1"]),
            "Risk Recall tại đỉnh": score_text(row["peak_risk_recall"]),
        } for row in report["model_summary"]], width="stretch", hide_index=True)
        st.markdown("**Trung bình theo cách cân bằng lớp**")
        st.dataframe([{
            "Cân bằng lớp": STRATEGIES[row["strategy"]], "Macro-F1 Dev": score_text(row["dev_macro_f1"]),
            "Macro-F1 Test": score_text(row["test_macro_f1"]), "Accuracy Test": score_text(row["test_accuracy"]),
            "Risk Recall Test": score_text(row["test_risk_recall"]),
        } for row in report["balance_summary"]], width="stretch", hide_index=True)


def detail_scores(row):
    blocks = []
    for index, metric in enumerate(tuple(METRICS)[:4]):
        accent = ("", "", "overview-kpi-fail", "overview-kpi-withdrawn")[index]
        blocks.append(f"""
            <div class="overview-kpi {accent}">
              <div class="overview-kpi-label">{escape(METRICS[metric])}</div>
              <div class="overview-kpi-value">{score_text(row.get(metric), metric)}</div>
            </div>
        """)
    st.html('<div class="overview-kpi-grid eval-kpis">' + "".join(blocks) + "</div>")
    st.caption(f"Accuracy {score_text(row.get('accuracy'))} · MCC {score_text(row.get('mcc'), 'mcc')}. "
               "Risk Recall là trung bình Recall Fail và Recall Withdrawn trên bốn lớp.")


def model_detail(scores, report, model, feature, strategy, split):
    case = (model, feature, strategy, split)
    st.markdown(f"#### {model} · {FEATURES[feature]} / {strategy} · {SPLITS[split]}")
    detail_scores(scores.get(case, {}))
    try:
        matrix, source = confusion_matrix(case, report["documented_detail"])
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(f"Không đọc được ma trận nhầm lẫn. {error}")
        return

    if matrix is None:
        st.info("Chưa có ma trận nhầm lẫn cho cấu hình này trong gói báo cáo hiện tại.")
        return

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="eval_matrix"):
        with st.container(key="chart_head_eval_matrix", horizontal=True, vertical_alignment="top"):
            st.html(chart_heading("Ma trận nhầm lẫn", "Hàng là nhãn thật. Cột là nhãn dự báo."))
            display = st.selectbox("Đơn vị ma trận", ("Số lượt", "% theo hàng"),
                                   label_visibility="collapsed", key="eval_matrix_units", width=145)
        plot(charts.confusion_heatmap(matrix, normalized=display == "% theo hàng"), "eval_confusion")
    with right, st.container(key="eval_classes"):
        st.html(chart_heading("Hiệu năng theo từng lớp", "Di chuột để xem số lượt thật của từng lớp."))
        plot(charts.class_comparison(class_metrics(matrix)), "eval_class_scores")
    st.caption(f"Nguồn ma trận · {source} · {count_text(sum(map(sum, matrix)))} lượt.")


def performance_tab():
    try:
        scores, report, source, sources = load_report()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Không đọc được bảng điểm thực nghiệm. {error}")
        return

    with st.container(key="eval_filters"):
        split_slot, feature_slot, strategy_slot, model_slot = st.columns(4)
        with split_slot:
            split = st.selectbox("Tập đánh giá", tuple(SPLITS), format_func=SPLITS.__getitem__, key="eval_split")
        feature, strategy = configuration_pickers(feature_slot, strategy_slot, "eval")
        with model_slot:
            model = model_picker("eval_model")
    if source == "report_metrics.csv":
        st.caption("Nguồn · Tổng hợp và phân tích kết quả DS317 v3. Phụ lục A có Macro-F1 của 144 cấu hình trên cả Dev và Test. "
                   "Các ô N/A là chỉ số chưa được công bố cho cấu hình đang xem.")
    elif sources:
        st.caption("Nguồn · " + " · ".join(f"{name} ({count_text(count)} dòng)" for name, count in sorted(sources.items())))
    else:
        st.caption(f"Nguồn bảng điểm chi tiết · {source}.")

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="eval_ranking"):
        score_comparison(scores, model, feature, strategy, split)
    with right, st.container(key="eval_heatmap"):
        st.html(chart_heading("Macro-F1 theo bộ đặc trưng", f"{SPLITS[split]} · {STRATEGIES[strategy]} · Cả sáu bộ F"))
        fig = charts.feature_heatmap(scores, strategy, split)
        if fig is None:
            st.info("Chưa có Macro-F1 trong phạm vi này.")
        else:
            plot(fig, "eval_features")
        st.caption("F2-B · Cơ sở, F2-G · Gom cụm, F2-P · Phân vị, F2-GP · Gom cụm và phân vị.")
    experiment_summary(report)
    model_detail(scores, report, model, feature, strategy, split)
    st.caption("Dev dùng để chọn siêu tham số. Test chấm mô hình fit lại trên Train+Dev. Đỉnh Test là kết quả quan sát trong ma trận thực nghiệm.")


def shap_global(result):
    ranked = charts.top_features(result["samples"])
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="eval_shap_rank"):
        st.html(chart_heading("Đặc trưng quan trọng", "Xếp theo trung bình độ lớn SHAP trên các lượt được giải thích."))
        plot(charts.ranking(ranked, "Trung bình |SHAP|", None, percent=False), "eval_shap_importance")
    with right, st.container(key="eval_shap_swarm"):
        st.html(chart_heading("Phân bố đóng góp", "Giá trị âm hạ điểm lớp đang chọn. Giá trị dương nâng điểm lớp đó."))
        plot(charts.shap_distribution(result["samples"], ranked), "eval_shap_distribution")


def shap_local(result):
    with st.container(key="eval_shap_case"):
        st.html(chart_heading("Giải thích từng lượt", "Tổng các đóng góp đưa điểm nền tới đầu ra của mô hình."))
        cases = {sample["case_id"]: sample for sample in result["samples"]}
        selected = st.selectbox("Chọn lượt đã ẩn danh", tuple(cases), key="eval_shap_case_id")
        sample = cases[selected]
        if sample.get("true_label") and sample.get("predicted_label"):
            st.caption(f"Nhãn thật {sample['true_label']} · Nhãn dự báo {sample['predicted_label']}")
        plot(charts.shap_waterfall(sample), "eval_shap_waterfall")


def shap_tab():
    with st.container(key="eval_shap_filters"):
        model_slot, feature_slot, strategy_slot, label_slot = st.columns(4)
        with model_slot:
            model = model_picker("eval_shap_model")
        feature, strategy = configuration_pickers(feature_slot, strategy_slot, "eval_shap")
        with label_slot:
            label = st.selectbox("Lớp đầu ra", CLASSES, index=CLASSES.index("Fail"), key="eval_shap_label")
    method, description = SHAP_METHODS[model]
    st.caption(f"Test 2014J · {model} · {method}. {description}")
    try:
        result = shap_result(model, feature, strategy, label)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Không đọc được kết quả SHAP. {error}")
        return

    if result is None:
        with st.container(key="eval_shap_empty"):
            st.html(chart_heading("Giải thích toàn cục và từng lượt", "Chờ tệp SHAP của mô hình, cấu hình và lớp đang chọn."))
            st.caption("Kết quả sẽ hiện mức độ quan trọng của đặc trưng, chiều đóng góp và biểu đồ waterfall cho từng lượt.")
        return

    sample_scope = result.get("sample_selection") or f"{count_text(len(result['samples']))} lượt được giải thích"
    st.caption(f"{sample_scope} · Đơn vị {result['unit']} · Tập nền {result['background']}")
    shap_global(result)
    shap_local(result)


def render():
    st.html(ROOT / "model_evaluation.css")
    st.html("""
      <header class="overview-hero">
        <div class="overview-hero-copy">
          <h1>Đánh giá mô hình</h1>
          <p>Dự báo kết quả của một lượt học vào đầu ngày 28 từ dữ liệu quan sát đến hết ngày 27.</p>
        </div>
        <div class="overview-dataset"><strong>144 cấu hình</strong><span>8 mô hình · 4 lớp kết quả</span></div>
      </header>
    """)
    performance, shap = st.tabs(("Hiệu năng & so sánh thực nghiệm", "Giải thích bằng SHAP"))
    with performance:
        performance_tab()
    with shap:
        shap_tab()
