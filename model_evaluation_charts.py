"""Plotly views for the model evaluation and SHAP exports."""

from collections import Counter, defaultdict
from html import escape
from math import ceil, floor, isfinite
from statistics import mean
from textwrap import wrap

from plotly.colors import sample_colorscale, unlabel_rgb
from plotly.subplots import make_subplots

import charts
from display_labels import feature_label, feature_value_label, model_label
from model_evaluation_data import CLASSES, FEATURES, MODELS
from overview import MISSING_VALUE, count_text, percent_text


HEATMAP_SCALE = [
    [0, "#F5F8FF"],
    [.16, charts.BLUE_LIGHT],
    [.40, charts.PERIWINKLE],
    [.60, charts.WITHDRAWN],
    [.82, charts.FAIL],
    [1, "#332064"],
]

FEATURE_HEATMAP_SCALE = [
    [0, "#F1F8FF"],
    [.46, "#D7ECFF"],
    [.62, charts.BLUE_LIGHT],
    [.72, "#A5C0FB"],
    [.81, charts.PERIWINKLE],
    [.90, "#9E86E5"],
    [1, charts.FAIL],
]
PERFORMANCE_CHART_HEIGHT = 380


def heatmap_colorbar(title, tickformat, **options):
    return {
        "title": {"text": title, "side": "top", "font": {"size": 11, "color": charts.INK}},
        "tickformat": tickformat, "tickfont": {"size": 10, "color": charts.INK},
        "thickness": 13, "len": .9, "x": 1.02, "xanchor": "left",
        "outlinewidth": 0, "ticks": "outside", "ticklen": 4,
        "tickcolor": charts.REFERENCE, "nticks": 5, **options,
    }


def cell_text_color(position, colorscale):
    rgb = unlabel_rgb(sample_colorscale(colorscale, [position])[0])
    channels = [channel / 255 for channel in rgb]
    linear = [channel / 12.92 if channel <= .04045 else ((channel + .055) / 1.055) ** 2.4
              for channel in channels]
    luminance = sum(channel * weight for channel, weight in zip(linear, (.2126, .7152, .0722), strict=True))
    return "#FFFFFF" if luminance < .18 else "#111111"


def heatmap_annotations(chart, x, y, values, labels, lower, upper, *, size=11, colorscale=HEATMAP_SCALE):
    for y_label, row, texts in zip(y, values, labels, strict=True):
        for x_label, value, text in zip(x, row, texts, strict=True):
            if not text:
                continue
            color = charts.MUTED
            if value is not None:
                position = min(1, max(0, (float(value) - lower) / (upper - lower)))
                color = cell_text_color(position, colorscale)
            chart.add_annotation(x=x_label, y=y_label, text=text, showarrow=False,
                                 font={"size": size, "color": color})


def wrapped_label(label):
    return "<br>".join(escape(line) for line in wrap(label, width=31, max_lines=2, placeholder="…"))


def ranking(rows, label, selected_model, *, percent=True, height=355):
    ordered = sorted(rows, key=lambda row: row[1], reverse=True)
    models, values = zip(*ordered, strict=True)
    colors = charts.FAIL if selected_model is None else [
        charts.FAIL if model == selected_model else charts.LAVENDER_LIGHT for model in models
    ]
    chart = charts.figure()
    chart.add_bar(y=models, x=values, orientation="h", textposition="outside", cliponaxis=False,
                  text=[percent_text(value) if percent else f"{value:.4f}" for value in values],
                  marker_color=colors,
                  hovertemplate="%{y}<br>" + label + " %{text}<extra></extra>")
    chart.update_layout(height=height, margin={"r": 43})
    chart.update_xaxes(tickformat=".0%" if percent else ".2f", rangemode="tozero",
                       showline=False, title_text=label)
    chart.update_yaxes(autorange="reversed", showgrid=False, tickmode="array", tickvals=models,
                       ticktext=[wrapped_label(model) for model in models])
    return chart


def feature_heatmap(scores, strategy, split):
    rows = [[scores.get((model, feature, strategy, split), {}).get("macro_f1") for feature in FEATURES]
            for model in MODELS]
    observed = [value for row in rows for value in row if value is not None]
    if not observed:
        return None
    all_scores = [row["macro_f1"] for row in scores.values() if row.get("macro_f1") is not None]
    lower = floor(min(all_scores) * 100) / 100
    upper = max(ceil(max(all_scores) * 100) / 100, lower + .01)
    x = tuple(FEATURES.values())
    y = [model_label(model) for model in MODELS]
    text = [[percent_text(value) if value is not None else "" for value in row] for row in rows]
    chart = charts.figure()
    chart.add_heatmap(x=x, y=y, z=rows, zmin=lower, zmax=upper,
                      text=text, xgap=3, ygap=3,
                      colorscale=FEATURE_HEATMAP_SCALE, showscale=True, hoverongaps=False,
                      colorbar=heatmap_colorbar("Macro-F1", ".0%"),
                      hovertemplate="%{y} · %{x}<br>Macro-F1 %{text}<extra></extra>")
    heatmap_annotations(chart, x, y, rows, text, lower, upper, colorscale=FEATURE_HEATMAP_SCALE)
    chart.update_layout(height=PERFORMANCE_CHART_HEIGHT, margin={"l": 24, "t": 24, "r": 90, "b": 9})
    chart.update_xaxes(side="top", showgrid=False)
    chart.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=6)
    return chart


def confusion_heatmap(matrix, *, normalized):
    fractions = [[count / sum(row) if sum(row) else None for count in row] for row in matrix]
    counts = [[count_text(value) for value in row] for row in matrix]
    rates = [[percent_text(value) if value is not None else MISSING_VALUE for value in row] for row in fractions]
    hover = [[[count, rate] for count, rate in zip(row_counts, row_rates, strict=True)]
             for row_counts, row_rates in zip(counts, rates, strict=True)]
    values = fractions if normalized else matrix
    text = rates if normalized else counts
    upper = 1 if normalized else max(1, max(max(row) for row in matrix))
    colorbar = (heatmap_colorbar("% theo hàng", ".0%", tickvals=[0, .25, .5, .75, 1])
                if normalized else heatmap_colorbar("Số lượt", ",d"))
    chart = charts.figure()
    chart.add_heatmap(x=CLASSES, y=CLASSES, z=values,
                      zmin=0, zmax=upper, colorscale=HEATMAP_SCALE,
                      text=text, xgap=1, ygap=1,
                      customdata=hover, showscale=True, hoverongaps=False, colorbar=colorbar,
                      hovertemplate="Thực tế %{y}<br>Dự báo %{x}<br>%{customdata[0]} lượt · %{customdata[1]} theo hàng<extra></extra>")
    heatmap_annotations(chart, CLASSES, CLASSES, values, text, 0, upper, size=12)
    chart.update_layout(height=350, margin={"t": 20, "r": 125, "b": 28})
    chart.update_xaxes(title_text="Nhãn dự báo", showgrid=False, constrain="domain", constraintoward="right")
    chart.update_yaxes(title_text="Nhãn thực tế", autorange="reversed", showgrid=False,
                       scaleanchor="x", scaleratio=1, constrain="domain", ticklabelstandoff=8)
    return chart


def class_comparison(rows):
    chart = charts.figure(legend=True)
    for key, label, color in (("precision", "Precision", charts.PERIWINKLE), ("recall", "Recall", charts.FAIL),
                              ("f1", "F1", charts.WITHDRAWN)):
        chart.add_bar(name=label, x=CLASSES, y=[row[key] for row in rows], marker_color=color,
                      customdata=[[percent_text(row[key]), count_text(row["support"])] for row in rows],
                      hovertemplate=label + " %{customdata[0]}<br>%{x} · %{customdata[1]} lượt thực tế<extra></extra>")
    chart.update_layout(barmode="group", height=350)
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
            by_feature[feature["name"]].append({**feature, "output_class": sample["output_class"]})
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
            marker={"size": 7, "opacity": .8, "coloraxis": "coloraxis", "color": [
                        (item["value"] - low) / (high - low)
                        if high > low and type(item.get("value")) in (int, float) else .5 for item in points]},
            customdata=[[escape(feature_label(name)), escape(feature_value_label(name, item.get("value"))),
                         item["output_class"]]
                        for item in points],
            hovertemplate="%{customdata[0]} = %{customdata[1]}<br>Lớp %{customdata[2]} · SHAP %{x:.4f}<extra></extra>",
        )
    chart.update_layout(
        height=355, margin={"r": 76},
        coloraxis={"colorscale": [[0, "#7697E5"], [.5, charts.WITHDRAWN], [1, charts.VIOLET_DEEP]],
                   "cmin": 0, "cmax": 1, "showscale": True,
                   "colorbar": heatmap_colorbar("Giá trị", "", tickvals=[0, 1], ticktext=["Thấp", "Cao"])},
    )
    chart.update_xaxes(title_text="Giá trị SHAP", zeroline=True, zerolinecolor=charts.REFERENCE)
    chart.update_yaxes(tickmode="array", tickvals=list(range(len(names))),
                       ticktext=[wrapped_label(feature_label(name)) for name in names],
                       autorange="reversed", showgrid=False)
    return chart


def shap_class_heatmap(results, ranked_features):
    names = [name for name, _ in ranked_features]
    importance = {label: dict(top_features(results[label]["samples"], limit=None)) for label in CLASSES}
    values = [[importance[label].get(name) for label in CLASSES] for name in names]
    maximum = max((value for row in values for value in row if value is not None), default=0)
    text = [[format(value, ".3g") if value is not None else "" for value in row] for row in values]
    chart = charts.figure()
    upper = maximum or 1
    chart.add_heatmap(
        x=CLASSES, y=names, z=values, zmin=0, zmax=upper, colorscale=HEATMAP_SCALE, showscale=True,
        colorbar=heatmap_colorbar("|SHAP|", ".2g"),
        text=text, xgap=1, ygap=1,
        customdata=[[escape(feature_label(name))] * len(CLASSES) for name in names], hoverongaps=False,
        hovertemplate="%{customdata} · %{x}<br>Trung bình |SHAP| %{z:.4g}<extra></extra>",
    )
    heatmap_annotations(chart, CLASSES, names, values, text, 0, upper, size=10)
    chart.update_layout(height=355, margin={"t": 24, "r": 78, "b": 9})
    chart.update_xaxes(side="top", showgrid=False)
    chart.update_yaxes(autorange="reversed", showgrid=False, ticklabelstandoff=6, tickmode="array", tickvals=names,
                       ticktext=[wrapped_label(feature_label(name)) for name in names])
    return chart


def shap_dependence(samples, ranked_features, unit):
    points = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        for feature in sample["features"]:
            value = feature.get("value")
            if type(value) in (int, float) and isfinite(value):
                points[feature["name"]][sample["output_class"]].append((value, feature["shap_value"]))

    name = next((name for name, _ in ranked_features
                 if len({value for group in points[name].values() for value, _ in group}) > 1), None)
    if name is None:
        return None

    chart = make_subplots(rows=2, cols=2, shared_xaxes="all", shared_yaxes="all",
                          horizontal_spacing=.12, vertical_spacing=.18, subplot_titles=CLASSES)
    chart.update_layout(charts.figure().layout)
    chart.update_layout(height=355, margin={"t": 28, "b": 25})
    chart.update_annotations(font={"size": 13, "color": charts.INK})
    for index, label in enumerate(CLASSES):
        row, column = divmod(index, 2)
        group = points[name].get(label, ())
        if group:
            x, y = zip(*group, strict=True)
            chart.add_scatter(
                x=x, y=y, mode="markers", marker={"size": 6, "color": charts.FAIL, "opacity": .62}, name=label,
                hovertemplate=f"{escape(feature_label(name))} %{{x:.4g}}<br>"
                              f"SHAP %{{y:.4g}} · {escape(unit)}<extra>{label}</extra>",
                row=row + 1, col=column + 1,
            )
    chart.update_xaxes(automargin=True, gridcolor=charts.GRID)
    chart.update_xaxes(title_text="Giá trị đặc trưng", row=2)
    chart.update_yaxes(automargin=True, gridcolor=charts.GRID, zeroline=True, zerolinecolor=charts.REFERENCE)
    chart.update_yaxes(title_text="Giá trị SHAP", col=1)
    return name, chart
