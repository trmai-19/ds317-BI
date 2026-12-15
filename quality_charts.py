"""Before-and-after charts driven by the measured quality report."""

from html import escape
from textwrap import wrap

import plotly.graph_objects as go

from charts import COMPLETE, FAIL, INK, WITHDRAWN, figure
from overview import count_text, percent_text
from quality_data import DIMENSIONS

STAGES = (("before", "Trước clean", WITHDRAWN), ("after", "Sau clean", COMPLETE))


def measurement_label(value):
    return "N/A" if value is None else percent_text(value)


def delta_label(value):
    if value is None:
        return "N/A"
    number = f"{value:+.2f}" if value else "0.00"
    return number.replace(".", ",") + " điểm %"


def score_hover(row, stage):
    rules = row.get(f"{stage}_rules_measured")
    return [measurement_label(row.get(f"{stage}_score")),
            measurement_label(row.get(f"{stage}_coverage")), "N/A" if rules is None else count_text(rules),
            "<br>Tham chiếu nội bộ OULAD" if row.get("accuracy_basis") == "internal_reference" else ""]


def score_comparison(rows):
    chart = figure(legend=True)
    labels = [DIMENSIONS[row["dimension"]] for row in rows]
    for stage, title, color in STAGES:
        chart.add_bar(
            name=title, y=labels, x=[row[f"{stage}_score"] for row in rows], orientation="h",
            marker_color=color, customdata=[score_hover(row, stage) for row in rows],
            text=[measurement_label(row[f"{stage}_score"]) if row[f"{stage}_score"] is not None else "" for row in rows],
            textposition="outside", textfont={"size": 11, "color": INK}, cliponaxis=False,
            hovertemplate="<b>%{y} · " + title + "</b><br>Điểm %{customdata[0]}"
                          "<br>Độ phủ %{customdata[1]}<br>%{customdata[2]} quy tắc có điểm%{customdata[3]}<extra></extra>",
        )
    chart.update_layout(barmode="group", bargap=0.34, height=310, margin={"r": 46})
    chart.update_xaxes(tickformat=".0%", tickvals=[0, .25, .50, .75, 1], range=[0, 1.14])
    chart.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed", showgrid=False)
    return chart


def rule_chart(rows, *, show_delta):
    if show_delta:
        ranking = sorted((row for row in rows if row["score_delta_pp"]),
                         key=lambda row: -abs(row["score_delta_pp"]))[:6]
    else:
        ranking = sorted((row for row in rows if row["after_violations"]),
                         key=lambda row: -row["after_violations"])[:6]
    if not ranking:
        return None

    chart = figure(legend=not show_delta)
    ids = [row["rule_id"] for row in ranking]
    ticks = ["<br>".join(escape(line) for line in wrap(row["rule"], width=27, max_lines=2, placeholder="…"))
             for row in ranking]
    if show_delta:
        values = [row["score_delta_pp"] for row in ranking]
        chart.add_bar(
            y=ids, x=values, orientation="h", marker_color=[COMPLETE if value > 0 else FAIL for value in values],
            customdata=[[row["table"], escape(row["rule"]), delta_label(row["score_delta_pp"])] for row in ranking],
            hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[0]}<br>%{customdata[2]}<extra></extra>",
        )
        chart.update_xaxes(title_text="Chênh lệch điểm %", zeroline=True, zerolinecolor="#adcac0")
    else:
        for stage, title, color in STAGES:
            chart.add_bar(
                name=title, y=ids, x=[row[f"{stage}_violations"] for row in ranking], orientation="h",
                marker_color=color, customdata=[[row["table"], escape(row["rule"])] for row in ranking],
                hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[0]} · " + title
                              + "<br>%{x:,.0f} vi phạm<extra></extra>",
            )
        chart.update_layout(barmode="group")
        chart.update_xaxes(rangemode="tozero")
    chart.update_layout(height=310, bargap=0.30)
    chart.update_yaxes(tickmode="array", tickvals=ids, ticktext=ticks, autorange="reversed",
                       showgrid=False, tickfont_size=11)
    return chart


def period_trend(rows, selected_period):
    chart = figure(legend=True)
    periods = [row["presentation"] for row in rows]
    for stage, title, color in reversed(STAGES):
        before = stage == "before"
        chart.add_scatter(
            name=title, x=periods, y=[row[f"{stage}_score"] for row in rows],
            mode="lines+markers", connectgaps=False, legendrank=1 if before else 2,
            line={"color": FAIL if before else color, "width": 4 if before else 3,
                  "dash": "dash" if before else "solid"},
            marker={"size": [11 if period == selected_period else 7 for period in periods],
                    "symbol": "circle-open" if before else "diamond"},
            customdata=[score_hover(row, stage) for row in rows],
            hovertemplate="<b>%{x} · " + title + "</b><br>Điểm %{customdata[0]}"
                          "<br>Độ phủ %{customdata[1]}<br>%{customdata[2]} quy tắc có điểm%{customdata[3]}<extra></extra>",
        )
    chart.update_layout(height=255)
    chart.update_xaxes(type="category", categoryorder="array", categoryarray=periods, showgrid=False)
    chart.update_yaxes(tickformat=".2%")
    return chart
