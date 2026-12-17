"""Interactive views of predicted non-completion risk."""

from collections import Counter

import charts
from overview import count_text, percent_text
from prediction_data import OUTCOMES, WEEK_FIELDS


def predicted_outcomes(scored):
    counts = Counter(row["label"] for row in scored)
    values = [counts[label] for label in OUTCOMES]
    chart = charts.figure()
    chart.add_bar(
        x=values, y=list(OUTCOMES.values()), orientation="h",
        marker_color=[charts.OUTCOMES[label] for label in OUTCOMES],
        text=[count_text(value) for value in values], textposition="outside",
        hovertemplate="%{y}<br>%{text} lượt<extra></extra>",
    )
    chart.update_layout(height=265)
    chart.update_xaxes(range=[0, max(values) * 1.25], tickformat=",d", title_text="Số lượt")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def score_histogram(scored, threshold):
    bins = Counter(min(int(row["risk"] * 10), 9) for row in scored)
    centers = [(index + .5) / 10 for index in range(10)]
    chart = charts.figure()
    chart.add_bar(
        x=centers, y=[bins[index] for index in range(10)],
        width=.09, marker_color=[charts.FAIL if center >= threshold else charts.PERIWINKLE
                                 for center in centers], customdata=[
            f"{10 * index}–{10 * (index + 1)}%" for index in range(10)
        ], hovertemplate="%{customdata}<br>%{y:,.0f} lượt<extra></extra>",
    )
    chart.add_vrect(x0=float(threshold), x1=1, fillcolor=charts.FAIL, opacity=.12, line_width=0, layer="below")
    chart.add_vline(x=float(threshold), line={"color": charts.VIOLET_DEEP, "width": 3, "dash": "dash"},
                    annotation_text=f"Ưu tiên từ {threshold:.0%}", annotation_position="top right")
    chart.update_layout(height=265)
    chart.update_xaxes(tickformat=".0%", range=[0, 1], title_text="Điểm nguy cơ")
    chart.update_yaxes(rangemode="tozero", title_text="Số lượt")
    return chart


def outcome_probabilities(probabilities):
    chart = charts.figure()
    values = [probabilities[label] for label in OUTCOMES]
    chart.add_bar(
        y=list(OUTCOMES.values()), x=values, orientation="h",
        marker_color=[charts.OUTCOMES[label] for label in OUTCOMES],
        text=[percent_text(value) for value in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y} · %{text}<extra></extra>",
    )
    chart.update_layout(height=260)
    chart.update_xaxes(tickformat=".0%", range=[0, 1.12], tickvals=[0, .25, .5, .75, 1],
                       title_text="Xác suất")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def weekly_clicks(features):
    values = [features[field] for field in WEEK_FIELDS]
    chart = charts.figure()
    chart.add_bar(x=[f"Tuần {week}" for week in range(1, 5)],
                  y=[float(value) if value is not None else None for value in values], marker_color=charts.PERIWINKLE,
                  hovertemplate="%{x}<br>%{y:,.0f} lượt nhấp<extra></extra>")
    chart.update_layout(height=260)
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(rangemode="tozero", title_text="Lượt nhấp")
    return chart
