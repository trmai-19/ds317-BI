"""Interactive views of predicted non-completion risk."""

from collections import Counter

import charts
from overview import count_text, percent_text
from prediction_data import DIRECTIONS, WEEK_FIELDS


COLORS = dict(zip(DIRECTIONS, (charts.FAIL, charts.WITHDRAWN, "#729e92"), strict=True))


def by_module(scored, alerts, *, show_rate):
    totals = Counter(row["module"] for row in scored)
    alert_counts = Counter(row["module"] for row in alerts)
    grouped = Counter((row["module"], row["direction"]) for row in alerts)
    ranks = {name: alert_counts[name] / totals[name] if show_rate else alert_counts[name] for name in totals}
    modules = sorted(totals, key=lambda name: (-ranks[name], name))
    chart = charts.figure(legend=True)
    for direction in DIRECTIONS:
        counts = [grouped[module, direction] for module in modules]
        fractions = [count / totals[module] for module, count in zip(modules, counts, strict=True)]
        chart.add_bar(
            x=fractions if show_rate else counts, y=modules, orientation="h", name=direction,
            marker_color=COLORS[direction], customdata=[
                [count_text(count), count_text(totals[module]), percent_text(fraction)]
                for module, count, fraction in zip(modules, counts, fractions, strict=True)
            ],
            hovertemplate="%{y}<br>" + direction + "<br>%{customdata[0]} / %{customdata[1]} lượt"
                          " (%{customdata[2]})<extra></extra>",
        )
    chart.update_layout(barmode="stack", height=302)
    if show_rate:
        chart.update_xaxes(tickformat=".0%", range=[0, 1])
    else:
        chart.update_xaxes(rangemode="tozero", tickformat=",d")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def score_histogram(scored, threshold):
    bins = Counter(min(int(row["risk"] * 10), 9) for row in scored)
    chart = charts.figure()
    chart.add_bar(
        x=[(index + .5) / 10 for index in range(10)], y=[bins[index] for index in range(10)],
        width=.09, marker_color=charts.COMPLETE, customdata=[
            f"{10 * index}–{10 * (index + 1)}%" for index in range(10)
        ], hovertemplate="%{customdata}<br>%{y:,.0f} lượt<extra></extra>",
    )
    chart.add_vrect(x0=float(threshold), x1=1, fillcolor=charts.WITHDRAWN, opacity=.19, line_width=0, layer="below")
    chart.add_vline(x=float(threshold), line={"color": charts.FAIL, "width": 2, "dash": "dash"})
    chart.update_layout(height=302)
    chart.update_xaxes(tickformat=".0%", range=[0, 1], title_text="Điểm nguy cơ")
    chart.update_yaxes(rangemode="tozero", title_text="Số lượt")
    return chart


def risk_scatter(scored, threshold):
    chart = charts.figure(legend=True)
    chart.add_shape(type="line", x0=0, x1=.5, y0=0, y1=.5,
                    line={"color": "#729e92", "dash": "dot"})
    chart.add_shape(type="line", x0=0, x1=float(threshold), y0=float(threshold), y1=0,
                    line={"color": charts.FAIL, "dash": "dash"})
    groups = {"Dưới ngưỡng": [], **{direction: [] for direction in DIRECTIONS}}
    for row in scored:
        groups[row["direction"] if row["risk"] >= threshold else "Dưới ngưỡng"].append(row)
    for label, rows in groups.items():
        if rows:
            chart.add_scattergl(
                name=label, mode="markers", x=[float(row["fail"]) for row in rows],
                y=[float(row["withdrawn"]) for row in rows],
                marker={"size": 7, "opacity": .68, "color": COLORS.get(label, charts.JADE_LIGHT)},
                customdata=[[row["case_id"], row["module"], row["period"], percent_text(row["risk"])] for row in rows],
                hovertemplate="%{customdata[0]} · %{customdata[1]} / %{customdata[2]}"
                              "<br>Fail %{x:.2%}<br>Withdrawn %{y:.2%}<br>Điểm nguy cơ %{customdata[3]}<extra></extra>",
            )
    chart.update_layout(height=350)
    chart.update_xaxes(title_text="p_Fail", tickformat=".0%", range=[0, 1])
    chart.update_yaxes(title_text="p_Withdrawn", tickformat=".0%", range=[0, 1])
    return chart


def weekly_clicks(features):
    values = [features[field] for field in WEEK_FIELDS]
    chart = charts.figure()
    chart.add_bar(x=[f"Tuần {week}" for week in range(1, 5)],
                  y=[float(value) if value is not None else None for value in values], marker_color=charts.COMPLETE,
                  hovertemplate="%{x}<br>%{y:,.0f} click<extra></extra>")
    chart.update_layout(height=195)
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(rangemode="tozero")
    return chart
