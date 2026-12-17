"""Visual diagnostics of class errors, learner profiles, and saved SHAP explanations."""

import plotly.graph_objects as go

import charts
from display_labels import feature_label, feature_value_label
from error_analysis_data import measure_values
from model_evaluation_charts import wrapped_label
from model_evaluation_data import FEATURES, STRATEGIES
from overview import count_text, percent_text
from prediction_data import OUTCOMES


HEIGHT = 350
GROUP_COLORS = (charts.PERIWINKLE, charts.FAIL, charts.BLUE_DEEP)
MEASURE_LABELS = {
    "total_clicks": "Tổng lượt nhấp",
    "active_days": "Số ngày tương tác",
    "clicks_week_4": "Lượt nhấp tuần 4",
    "active_rate_last_7d": "Tỷ lệ ngày tương tác 7 ngày cuối",
    "days_since_last_vle": "Số ngày từ tương tác gần nhất",
    "missed_rate": "Tỷ lệ thiếu bài đến hạn",
    "module_active_rate_last_7d_percentile": "Phân vị tương tác 7 ngày theo học phần",
}


def measure_label(field):
    return MEASURE_LABELS.get(field, feature_label(field))


def measure_text(field, value):
    if value is None:
        return "—"
    if field in ("active_rate_last_7d", "missed_rate", "module_active_rate_last_7d_percentile"):
        return percent_text(value)
    if float(value).is_integer():
        return count_text(int(value))
    return f"{value:,.1f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def group_name(actual, predicted):
    return f"{OUTCOMES[actual]} → {OUTCOMES[predicted]}"


def class_f1(rows, macro_f1):
    chart = charts.figure()
    labels = [OUTCOMES[row["class"]] for row in rows]
    chart.add_bar(
        x=[row["f1"] for row in rows], y=labels, orientation="h",
        marker_color=[charts.OUTCOMES[row["class"]] for row in rows],
        text=[percent_text(row["f1"]) for row in rows], textposition="outside",
        cliponaxis=False, textfont={"size": 13, "color": charts.INK},
        customdata=[[count_text(row["support"]), percent_text(row["precision"]), percent_text(row["recall"])]
                    for row in rows],
        hovertemplate="%{y}<br>F1 %{text}<br>Precision %{customdata[1]} · Recall %{customdata[2]}"
                      "<br>%{customdata[0]} lượt thực tế<extra></extra>",
    )
    chart.add_vline(x=macro_f1, line={"color": charts.VIOLET_DEEP, "width": 2, "dash": "dash"},
                    annotation_text=f"Macro-F1 {percent_text(macro_f1)}", annotation_position="top right")
    chart.update_layout(height=HEIGHT, margin={"t": 30, "r": 45, "b": 18})
    chart.update_xaxes(range=[0, 1], tickformat=".0%", title_text="F1")
    chart.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=6)
    return chart


def balance_comparison(scores):
    chart = charts.figure(legend=True)
    labels = [STRATEGIES[strategy].replace(" · ", "<br>") for strategy in scores]
    for metric, label, color in (("macro_f1", "Macro-F1", charts.FAIL), ("accuracy", "Accuracy", charts.PERIWINKLE)):
        values = [row[metric] for row in scores.values()]
        chart.add_bar(name=label, x=labels, y=values, marker_color=color,
                      text=[percent_text(value) for value in values], textposition="outside",
                      cliponaxis=False, textfont={"size": 12, "color": charts.INK},
                      hovertemplate="%{x} · " + label + " %{text}<extra></extra>")
    chart.update_layout(height=HEIGHT, barmode="group", bargap=.35,
                        legend={"x": .5, "xanchor": "center", "y": 1.04, "yanchor": "bottom"},
                        margin={"t": 36, "b": 20})
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(range=[0, max(row["accuracy"] for row in scores.values()) * 1.23], tickformat=".0%")
    return chart


def group_profile(summary, groups):
    chart = charts.figure()
    span = max(1, max(abs(cell["z"]) for row in summary for cell in row["cells"] if cell["z"] is not None))
    names = [group_name(actual, predicted) for actual, predicted, _ in groups]
    texts = [[measure_text(row["field"], cell["value"]) for cell in row["cells"]] for row in summary]
    values = [[cell["z"] for cell in row["cells"]] for row in summary]
    ticks = [measure_label(row["field"]) for row in summary]
    chart.add_heatmap(
        x=names, y=ticks, z=values, zmin=-span, zmax=span, zmid=0,
        colorscale=[[0, "#8FAFEE"], [.5, "#F6F5FD"], [1, "#A28ADF"]],
        text=texts, texttemplate="%{text}", textfont={"size": 13, "color": charts.INK},
        xgap=3, ygap=3, hoverongaps=False,
        colorbar={"title": {"text": "Chuẩn hóa", "side": "top"}, "thickness": 13,
                  "tickvals": [-span, 0, span], "ticktext": ["Thấp", "TB", "Cao"],
                  "len": .95, "outlinewidth": 0, "x": 1.02, "xanchor": "left"},
        customdata=[[[count_text(cell["n"]), text] for cell, text in zip(row["cells"], row_text, strict=True)]
                    for row, row_text in zip(summary, texts, strict=True)],
        hovertemplate="%{x}<br>%{y} · %{customdata[1]}<br>%{customdata[0]} lượt có giá trị<extra></extra>",
    )
    chart.update_layout(height=HEIGHT + 30, margin={"t": 40, "r": 80, "b": 15})
    chart.update_xaxes(side="top", showgrid=False, tickmode="array", tickvals=names,
                       ticktext=[wrapped_label(name) + f"<br>{count_text(len(group))} lượt"
                                 for name, (_, _, group) in zip(names, groups, strict=True)])
    chart.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=6,
                       tickmode="array", tickvals=ticks, ticktext=[wrapped_label(label) for label in ticks])
    return chart


def group_distribution(groups, field):
    chart = charts.figure()
    for (actual, predicted, group), color in zip(groups, GROUP_COLORS, strict=True):
        values = measure_values(group, field)
        if values.empty:
            continue
        label = group_name(actual, predicted)
        chart.add_box(
            name=wrapped_label(label) + f"<br>{count_text(len(values))} lượt",
            y=values, marker_color=color, line_width=2, boxpoints=False,
        )
    chart.update_layout(height=HEIGHT + 30, margin={"t": 25, "b": 35})
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(
        title_text=measure_label(field), rangemode="tozero",
        tickformat=".0%" if field in ("active_rate_last_7d", "module_active_rate_last_7d_percentile") else ",d",
    )
    return chart


def feature_comparison(variants, chosen):
    chart = charts.figure()
    labels = [FEATURES[feature] for feature in variants]
    values = [row["macro_f1"] for row in variants.values()]
    chart.add_bar(x=labels, y=values, marker_color=[charts.FAIL if feature == chosen else charts.PERIWINKLE
                                                  for feature in variants],
                  text=[percent_text(value) for value in values], textposition="outside",
                  cliponaxis=False, textfont={"size": 12, "color": charts.INK},
                  hovertemplate="%{x}<br>Macro-F1 %{text}<extra></extra>")
    chart.update_layout(height=HEIGHT, bargap=.32, margin={"t": 24, "b": 24})
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(range=[0, max(values) * 1.25], tickformat=".0%", title_text="Macro-F1 trên Test")
    return chart


def drift_chart(rows):
    chart = charts.figure()
    labels = [measure_label(row["field"]) for row in rows]
    values = [row["psi"] for row in rows]
    chart.add_bar(x=values, y=labels, orientation="h",
                  marker_color=[charts.FAIL if value > .25 else charts.WITHDRAWN if value >= .1 else charts.PERIWINKLE
                                for value in values],
                  text=[f"{value:.3f}".replace(".", ",") for value in values], textposition="outside",
                  cliponaxis=False, textfont={"size": 12, "color": charts.INK},
                  hovertemplate="%{y}<br>PSI %{text}<extra></extra>")
    for threshold in (.1, .25):
        chart.add_vline(x=threshold, line={"color": charts.REFERENCE, "width": 1, "dash": "dash"})
    chart.update_layout(height=HEIGHT, margin={"r": 45, "t": 25, "b": 18})
    chart.update_xaxes(range=[0, max(.32, max(values) * 1.27)], title_text="PSI")
    chart.update_yaxes(autorange="reversed", showgrid=False, tickmode="array", tickvals=labels,
                       ticktext=[wrapped_label(label) for label in labels], ticklabelstandoff=5)
    return chart


def shap_value_text(value, unit, *, signed=False):
    if unit == "xác suất":
        return f"{value * 100:{'+' if signed else ''}.2f}".replace(".", ",") + (" đpt" if signed else "%")
    return f"{value:{'+' if signed else ''}.3f}".replace(".", ",")


def local_waterfall(sample, unit):
    features = sorted(sample["features"], key=lambda item: -abs(item["shap_value"]))
    shown, remaining = features[:6], features[6:]
    names = ["Giá trị nền", *[feature_label(item["name"]) for item in shown]]
    values = [sample["base_value"], *[item["shap_value"] for item in shown]]
    details = ["Giá trị nền từ mẫu nền", *[feature_value_label(item["name"], item["value"]) for item in shown]]
    measures = ["absolute", *(["relative"] * len(shown))]
    if remaining:
        names.append(f"{len(remaining)} đặc trưng còn lại")
        values.append(sum(item["shap_value"] for item in remaining))
        details.append("Tổng SHAP của các đặc trưng còn lại")
        measures.append("relative")
    names.append("Đầu ra mô hình")
    values.append(0)
    details.append("Đầu ra của lớp đang giải thích")
    measures.append("total")
    labels = [shap_value_text(value, unit, signed=measure == "relative") for value, measure in zip(values, measures, strict=True)]
    labels[-1] = shap_value_text(sample["output_value"], unit)
    levels = [0, values[0]]
    for value in values[1:-1]:
        levels.append(levels[-1] + value)
    padding = max((max(levels) - min(levels)) * .18, .01)
    chart = charts.figure()
    chart.add_waterfall(
        orientation="h", y=list(range(len(names))), x=values, measure=measures,
        text=labels, textposition="outside", textfont={"size": 12, "color": charts.INK},
        increasing={"marker": {"color": charts.FAIL}}, decreasing={"marker": {"color": charts.PERIWINKLE}},
        totals={"marker": {"color": charts.VIOLET_DEEP}},
        connector={"line": {"color": charts.REFERENCE, "width": 1}},
        customdata=[[name, detail, value] for name, detail, value in zip(names, details, labels, strict=True)],
        hovertemplate="%{customdata[0]}<br>Giá trị %{customdata[1]}<br>Đóng góp/đầu ra %{customdata[2]}<extra></extra>",
        cliponaxis=False, showlegend=False,
    )
    chart.update_layout(height=430, margin={"l": 20, "r": 48, "t": 12, "b": 24})
    chart.update_yaxes(autorange="reversed", showgrid=False, tickmode="array", tickvals=list(range(len(names))),
                       ticktext=[wrapped_label(name) for name in names], ticklabelstandoff=6)
    chart.update_xaxes(title_text="Logit đầu ra" if unit == "logit" else "Xác suất đầu ra",
                       tickformat=".0%" if unit == "xác suất" else ".2f", zeroline=True, zerolinecolor=charts.REFERENCE,
                       range=[min(levels) - padding, max(levels) + padding])
    return chart
