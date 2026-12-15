"""Plotly views for the model evaluation and SHAP exports."""

from collections import Counter, defaultdict
from html import escape
from statistics import mean

import charts
from model_evaluation_data import CLASSES, FEATURES, MODELS
from overview import count_text, percent_text


JADE_SCALE = [(0, "#eff8f4"), (.45, "#a5d9c8"), (1, "#348874")]


def ranking(rows, label, selected_model, *, percent=True):
    ordered = sorted(rows, key=lambda row: row[1], reverse=True)
    models, values = zip(*ordered, strict=True)
    chart = charts.figure()
    chart.add_bar(y=models, x=values, orientation="h", textposition="outside", cliponaxis=False,
                  text=[percent_text(value) if percent else f"{value:.4f}" for value in values],
                  marker_color=[charts.COMPLETE if model == selected_model else charts.JADE_LIGHT for model in models],
                  hovertemplate="%{y}<br>" + label + " %{text}<extra></extra>")
    chart.update_layout(height=334, margin={"r": 43})
    chart.update_xaxes(tickformat=".0%" if percent else ".2f", rangemode="tozero",
                       showline=False, title_text=label)
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def feature_heatmap(scores, strategy, split):
    rows = [[scores.get((model, feature, strategy, split), {}).get("macro_f1") for feature in FEATURES]
            for model in MODELS]
    observed = [value for row in rows for value in row if value is not None]
    if not observed:
        return None
    chart = charts.figure()
    chart.add_heatmap(x=tuple(FEATURES.values()), y=MODELS, z=rows,
                      zmin=min(observed), zmax=max(max(observed), min(observed) + .0001),
                      text=[[percent_text(value) if value is not None else "" for value in row] for row in rows],
                      texttemplate="%{text}", textfont={"size": 10}, xgap=3, ygap=3,
                      colorscale=JADE_SCALE, showscale=False, hoverongaps=False,
                      hovertemplate="%{y} · %{x}<br>Macro-F1 %{text}<extra></extra>")
    chart.update_layout(height=334)
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def confusion_heatmap(matrix, *, normalized):
    fractions = [[count / sum(row) if sum(row) else None for count in row] for row in matrix]
    counts = [[count_text(value) for value in row] for row in matrix]
    rates = [[percent_text(value) if value is not None else "N/A" for value in row] for row in fractions]
    hover = [[[count, rate] for count, rate in zip(row_counts, row_rates, strict=True)]
             for row_counts, row_rates in zip(counts, rates, strict=True)]
    chart = charts.figure()
    chart.add_heatmap(x=CLASSES, y=CLASSES, z=fractions if normalized else matrix,
                      zmin=0, zmax=1 if normalized else None, colorscale=JADE_SCALE,
                      text=rates if normalized else counts, texttemplate="%{text}", xgap=4, ygap=4,
                      customdata=hover, showscale=False,
                      hovertemplate="Thật %{y}<br>Dự báo %{x}<br>%{customdata[0]} lượt · %{customdata[1]} theo hàng<extra></extra>")
    chart.update_layout(height=292)
    chart.update_xaxes(title_text="Nhãn dự báo", showgrid=False)
    chart.update_yaxes(title_text="Nhãn thật", autorange="reversed", showgrid=False)
    return chart


def class_comparison(rows):
    chart = charts.figure(legend=True)
    for key, label, color in (("precision", "Precision", charts.JADE_LIGHT), ("recall", "Recall", charts.FAIL),
                              ("f1", "F1", charts.COMPLETE)):
        chart.add_bar(name=label, x=CLASSES, y=[row[key] for row in rows], marker_color=color,
                      customdata=[[percent_text(row[key]), count_text(row["support"])] for row in rows],
                      hovertemplate=label + " %{customdata[0]}<br>%{x} · Support %{customdata[1]}<extra></extra>")
    chart.update_layout(barmode="group", height=292)
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(tickformat=".0%", range=[0, 1])
    return chart


def top_features(samples, limit=10):
    values = defaultdict(list)
    for sample in samples:
        for feature in sample["features"]:
            values[feature["name"]].append(abs(feature["shap_value"]))
    return sorted(((name, mean(points)) for name, points in values.items()), key=lambda row: -row[1])[:limit]


def shap_distribution(samples, ranked_features):
    chart = charts.figure()
    names = [name for name, _ in ranked_features]
    by_feature = defaultdict(list)
    for sample in samples:
        for feature in sample["features"]:
            by_feature[feature["name"]].append(feature)
    span = max((abs(item["shap_value"]) for name in names for item in by_feature[name]), default=0) or 1
    for index, name in enumerate(names):
        points = by_feature[name]
        numeric = [item["value"] for item in points if type(item.get("value")) in (int, float)]
        low, high = (min(numeric), max(numeric)) if numeric else (0, 0)
        bins = Counter()
        offsets = []
        for item in points:
            bucket = round(28 * item["shap_value"] / span)
            level = bins[bucket]
            bins[bucket] += 1
            offsets.append((1 if level % 2 else -1) * min((level + 1) // 2 * .055, .31))
        chart.add_scatter(
            x=[item["shap_value"] for item in points], y=[index + offset for offset in offsets], mode="markers",
            marker={"size": 7, "opacity": .71, "colorscale": [(0, "#308d83"), (1, charts.FAIL)],
                    "cmin": 0, "cmax": 1, "color": [
                        (item["value"] - low) / (high - low)
                        if high > low and type(item.get("value")) in (int, float) else .5 for item in points]},
            customdata=[[escape(name), escape(str(item.get("value", "N/A")))] for item in points],
            hovertemplate="%{customdata[0]} = %{customdata[1]}<br>SHAP %{x:.4f}<extra></extra>",
        )
    chart.update_layout(height=355)
    chart.update_xaxes(title_text="Giá trị SHAP", zeroline=True, zerolinecolor="#abc7ba")
    chart.update_yaxes(tickmode="array", tickvals=list(range(len(names))), ticktext=names,
                       autorange="reversed", showgrid=False)
    return chart


def shap_waterfall(sample):
    ordered = sorted(sample["features"], key=lambda item: abs(item["shap_value"]), reverse=True)
    contributions = [(item["name"], item["shap_value"]) for item in ordered[:8]]
    if len(ordered) > 8:
        contributions.append(("Các biến còn lại", sum(item["shap_value"] for item in ordered[8:])))
    residual = sample["output_value"] - sample["base_value"] - sum(value for _, value in contributions)
    if abs(residual) > .000001:
        contributions.append(("Sai số xấp xỉ", residual))
    labels = ["Điểm nền", *[name for name, _ in contributions], "Đầu ra"]
    values = [sample["base_value"], *[value for _, value in contributions], 0]
    chart = charts.figure()
    chart.add_waterfall(
        orientation="h", y=labels, x=values,
        measure=["absolute", *["relative"] * len(contributions), "total"],
        increasing={"marker": {"color": charts.FAIL}}, decreasing={"marker": {"color": charts.COMPLETE}},
        totals={"marker": {"color": "#387e6b"}}, connector={"line": {"color": "#a2bdb3"}},
    )
    chart.update_layout(height=350, waterfallgap=.31)
    chart.update_xaxes(title_text="Điểm đầu ra", zeroline=True, zerolinecolor="#abc7ba")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart
