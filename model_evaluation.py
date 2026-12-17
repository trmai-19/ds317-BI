"""Model evaluation page for the DS317 OULAD experiment."""

from html import escape

import pandas as pd
import streamlit as st

import model_evaluation_charts as charts
from charts import INK, chart_heading
from display_labels import feature_label, model_label
from model_evaluation_data import (
    DEFAULT_FEATURE, FEATURES, METRICS, MODELS, SPLITS, STRATEGIES, available_shap_configuration,
    best_test_configuration, class_metrics, confusion_matrix, load_report, load_summary, load_shap_results,
)
from overview import MISSING_VALUE, ROOT, percent_text


FINAL_MODEL = "ANN-LSTM v1"


def score_text(value, metric="macro_f1"):
    if value is None:
        return MISSING_VALUE
    return f"{value:.4f}".replace(".", ",") if metric == "mcc" else percent_text(value)


def plot(fig, key):
    st.plotly_chart(fig, key=key, theme=None, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "responsive": True})


def model_picker(key):
    return st.selectbox("Mô hình chi tiết", MODELS, index=MODELS.index(FINAL_MODEL), key=key, format_func=model_label)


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
    rows = [(model_label(name), row[metric]) for name, row in compared.items() if row.get(metric) is not None]
    if rows:
        plot(charts.ranking(rows, METRICS[metric], model_label(model), percent=metric != "mcc",
                            height=charts.PERFORMANCE_CHART_HEIGHT), "eval_rank")
    else:
        st.info("Chưa có điểm cho cấu hình đang chọn.")


def score_heat_colors(column):
    white = (255, 255, 255)
    lavender = (204, 193, 246)
    low, high = column.min(), column.max()
    styles = []
    for value in column:
        if pd.isna(value):
            styles.append("")
            continue
        if high > low and value == high:
            styles.append("background-color: #6C4AB6; color: #ffffff; font-weight: 700")
            continue
        fraction = (value - low) / (high - low) if high > low else .5
        color = ", ".join(str(round(start + fraction * (end - start)))
                          for start, end in zip(white, lavender, strict=True))
        styles.append(f"background-color: rgb({color}); color: {INK}")
    return styles


def summary_heatmap(rows, labels, metric_keys):
    if not rows:
        st.info("Chưa có số liệu tổng hợp.")
        return
    row_label = next(iter(labels.values()))
    frame = pd.DataFrame(rows, columns=list(labels)).rename(columns=labels).set_index(row_label)
    metrics = [labels[key] for key in metric_keys]
    styled = (frame.style.apply(score_heat_colors, axis=0, subset=metrics)
              .format(score_text, subset=metrics, na_rep=MISSING_VALUE))
    st.table(styled)


def experiment_summary_tab():
    try:
        report = load_summary()
    except (OSError, ValueError) as error:
        st.error(f"Không đọc được kết quả tổng hợp. {error}")
        return

    model_labels = {
        "model": "Mô hình",
        "dev_average": "Macro-F1 trung bình · Hiệu chỉnh (18 cấu hình)",
        "test_average": "Macro-F1 trung bình · Kiểm tra (18 cấu hình)",
        "test_s1_average": "Macro-F1 trung bình · Kiểm tra (S1)",
        "peak_macro_f1": "Macro-F1 cao nhất",
        "peak_risk_recall": "Risk Recall tại cấu hình tốt nhất",
        "peak_configuration": "Cấu hình tốt nhất trên tập kiểm tra",
    }
    balance_labels = {
        "strategy": "Cân bằng lớp",
        "dev_macro_f1": "Macro-F1 · Hiệu chỉnh",
        "test_macro_f1": "Macro-F1 · Kiểm tra",
        "test_accuracy": "Accuracy · Kiểm tra",
        "test_risk_recall": "Risk Recall · Kiểm tra",
    }
    st.markdown("#### Tổng hợp theo mô hình")
    model_rows = [{**row, "model": model_label(row["model"]),
                   "peak_configuration": f"{FEATURES[row['peak_feature_set']]} / {row['peak_strategy']}"}
                  for row in report["model_summary"]]
    summary_heatmap(model_rows, model_labels,
                    ("dev_average", "test_average", "test_s1_average", "peak_macro_f1", "peak_risk_recall"))

    st.markdown("#### Trung bình theo cách cân bằng lớp")
    balance_rows = [{**row, "strategy": STRATEGIES[row["strategy"]]} for row in report["balance_summary"]]
    summary_heatmap(balance_rows, balance_labels, ("dev_macro_f1", "test_macro_f1", "test_accuracy", "test_risk_recall"))


def detail_scores(row):
    blocks = []
    accents = {"recall_fail": "overview-kpi-fail", "recall_withdrawn": "overview-kpi-withdrawn"}
    for metric, label in METRICS.items():
        blocks.append(f"""
            <div class="overview-kpi {accents.get(metric, '')}">
              <div class="overview-kpi-label">{escape(label)}</div>
              <div class="overview-kpi-value">{score_text(row.get(metric), metric)}</div>
            </div>
        """)
    st.html('<div class="overview-kpi-grid eval-kpis">' + "".join(blocks) + "</div>")


def model_detail(scores, report, model, feature, strategy, split):
    case = (model, feature, strategy, split)
    st.markdown(f"#### {model_label(model)} · {FEATURES[feature]} / {strategy} · {SPLITS[split]}")
    score = scores.get(case, {})
    detail_scores(score)
    try:
        matrix, _ = confusion_matrix(case, report.get("documented_detail"))
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(f"Không đọc được ma trận nhầm lẫn. {error}")
        matrix = None

    class_scores = class_metrics(matrix) if matrix is not None else score.get("classes", [])
    missing_matrix = "Chưa có ma trận nhầm lẫn cho cấu hình này trong dữ liệu bàn giao."
    if matrix is None and not class_scores:
        st.info(missing_matrix)
        return

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="eval_matrix"):
        if matrix is None:
            st.markdown("#### Ma trận nhầm lẫn")
            st.info(missing_matrix)
        else:
            with st.container(key="chart_head_eval_matrix", horizontal=True, vertical_alignment="top"):
                st.html(chart_heading("Ma trận nhầm lẫn", "Hàng là nhãn thực tế. Cột là nhãn dự báo."))
                display = st.selectbox("Đơn vị ma trận", ("Số lượt", "% theo hàng"),
                                       label_visibility="collapsed", key="eval_matrix_units", width=145)
            plot(charts.confusion_heatmap(matrix, normalized=display == "% theo hàng"), "eval_confusion")
    with right, st.container(key="eval_classes"):
        st.html(chart_heading("Hiệu năng theo từng lớp", "Di chuột để xem số lượt thực tế của từng lớp."))
        plot(charts.class_comparison(class_scores), "eval_class_scores")


def performance_tab():
    try:
        scores, report, _, _ = load_report()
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
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="eval_ranking", height="stretch"):
        score_comparison(scores, model, feature, strategy, split)
    with right, st.container(key="eval_heatmap", height="stretch"):
        st.html(chart_heading("Macro-F1 theo bộ đặc trưng",
                              f"{SPLITS[split]} · {STRATEGIES[strategy]} · Thang màu chung cho mọi cấu hình"))
        fig = charts.feature_heatmap(scores, strategy, split)
        if fig is None:
            st.info("Chưa có Macro-F1 trong phạm vi này.")
        else:
            plot(fig, "eval_features")
    model_detail(scores, report, model, feature, strategy, split)


def shap_global(results):
    samples = [{"features": sample["features"], "output_class": label}
               for label, result in results.items() for sample in result["samples"]]
    all_ranked = charts.top_features(samples, limit=None)
    ranked = all_ranked[:10]
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="eval_shap_rank"):
        st.html(chart_heading("Đặc trưng quan trọng", "Trung bình độ lớn SHAP trên cả bốn lớp và các lượt được giải thích."))
        labeled = [(feature_label(name), value) for name, value in ranked]
        plot(charts.ranking(labeled, "Trung bình |SHAP|", None, percent=False), "eval_shap_importance")
    with right, st.container(key="eval_shap_swarm"):
        st.html(chart_heading("Phân bố đóng góp",
                              "Màu thể hiện giá trị tương đối của đặc trưng số, từ thấp đến cao."))
        plot(charts.shap_distribution(samples, ranked), "eval_shap_distribution")

    left, right = st.columns(2, gap="medium")
    unit = next(iter(results.values()))["unit"]
    with left, st.container(key="eval_shap_class_heatmap"):
        st.html(chart_heading("Độ quan trọng theo lớp", f"Trung bình |SHAP| của từng đặc trưng. Đơn vị {unit}."))
        plot(charts.shap_class_heatmap(results, ranked), "eval_shap_class_importance")
    with right, st.container(key="eval_shap_dependence"):
        dependence = charts.shap_dependence(samples, all_ranked, unit)
        if dependence is None:
            st.markdown("#### SHAP theo giá trị đặc trưng")
            st.info("Các lượt được giải thích chưa có đặc trưng số biến thiên để vẽ biểu đồ.")
        else:
            name, figure = dependence
            st.html(chart_heading("SHAP theo giá trị đặc trưng",
                                  f"{feature_label(name)} · Đóng góp SHAP theo giá trị quan sát ở mỗi lớp."))
            plot(figure, "eval_shap_dependence_plot")


def shap_tab():
    with st.container(key="eval_shap_filters"):
        model_slot, config_slot, test_slot, dev_slot = st.columns((1.35, 1, 1, 1))
        with model_slot:
            model = model_picker("eval_shap_model")
    try:
        scores, _, _, _ = load_report()
        preferred = best_test_configuration(model)
        config = available_shap_configuration(model, preferred, scores)
        results = load_shap_results(model, *config[:2]) if config else None
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Không đọc được kết quả SHAP. {error}")
        return

    feature, strategy, test_score = config or preferred
    dev_score = scores.get((model, feature, strategy, "dev"), {}).get("macro_f1")
    for slot, title, value in (
        (config_slot, "Cấu hình F/S", f"{FEATURES[feature]} / {strategy}"),
        (test_slot, "Macro-F1 Test", score_text(test_score)),
        (dev_slot, "Macro-F1 Dev", score_text(dev_score)),
    ):
        with slot:
            st.html(f'<dl class="eval-shap-field"><dt>{escape(title)}</dt><dd>{escape(value)}</dd></dl>')

    if not results:
        with st.container(key="eval_shap_empty"):
            st.info("Chưa có đủ kết quả SHAP cho mô hình này.")
        return

    shap_global(results)


def render():
    st.html(ROOT / "model_evaluation.css")
    st.html("""
      <header class="overview-hero">
        <div class="overview-hero-copy">
          <h1>Đánh giá mô hình</h1>
          <p>Dự báo kết quả của một lượt học vào đầu ngày 28 từ dữ liệu quan sát đến hết ngày 27.</p>
        </div>
      </header>
    """)
    performance, summary, shap = st.tabs(("Hiệu năng & so sánh thực nghiệm", "Tổng hợp toàn bộ thực nghiệm",
                                          "Giải thích bằng SHAP"))
    with performance:
        performance_tab()
    with summary, st.container(key="eval_summary"):
        experiment_summary_tab()
    with shap:
        shap_tab()
