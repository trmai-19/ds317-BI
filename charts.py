"""Plotly figures for the overview and shared chart headings."""

from html import escape

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from overview import count_text, percent_text, rate
from prediction_data import OUTCOMES as OUTCOME_LABELS

FAIL = "#6C4AB6"
WITHDRAWN = "#8D72E1"
VIOLET_DEEP = "#40287E"
LAVENDER_LIGHT = "#C5B9F4"
PERIWINKLE = "#8D9EFF"
BLUE_LIGHT = "#B9E0FF"
BLUE_DEEP = "#425DAE"
COMPLETE = PERIWINKLE
REFERENCE = "#746E8C"
INK = "#25203A"
MUTED = "#554C70"
GRID = "#E7E5F6"
OUTCOMES = {"Distinction": BLUE_DEEP, "Pass": COMPLETE, "Fail": FAIL, "Withdrawn": WITHDRAWN}


def chart_heading(title, caption):
    return f'<div class="chart-copy"><h3>{escape(title)}</h3><p>{escape(caption)}</p></div>'


def figure(legend=False, secondary_axis=False):
    chart = make_subplots(specs=[[{"secondary_y": True}]]) if secondary_axis else go.Figure()
    chart.update_layout(
        height=275,
        margin={"l": 18, "r": 18, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "system-ui, sans-serif", "size": 12, "color": MUTED},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "top", "y": -0.15, "x": .5, "xanchor": "center",
                "font": {"size": 11}, "traceorder": "normal"},
        hoverlabel={"bgcolor": "#F5F5FE", "bordercolor": "#D7D1F0", "font_color": INK},
    )
    chart.update_xaxes(automargin=True, zeroline=False, gridcolor=GRID, ticks="")
    chart.update_yaxes(automargin=True, zeroline=False, gridcolor=GRID, ticks="")
    return chart


def component_data(rows, field):
    return [[count_text(row[field]), count_text(row["n"]), percent_text(rate(row[field], row["n"]))]
            for row in rows]


def by_group(rows):
    chart = figure(legend=True)
    labels = [row["label"] for row in rows]
    for field, name, color in (("fail", OUTCOME_LABELS["Fail"], FAIL),
                               ("withdrawn", OUTCOME_LABELS["Withdrawn"], WITHDRAWN)):
        chart.add_bar(
            name=name, y=labels, x=[rate(row[field], row["n"]) for row in rows],
            orientation="h", marker_color=color, customdata=component_data(rows, field),
            hovertemplate="<b>%{y} · " + name + "</b><br>%{customdata[0]} / %{customdata[1]} lượt"
                          "<br>%{customdata[2]}<extra></extra>",
        )
    totals = [rate(row["non_completion"], row["n"]) for row in rows]
    chart.add_scatter(
        x=[value + 0.015 for value in totals], y=labels, mode="text", textposition="middle right",
        text=[percent_text(value) for value in totals], textfont={"size": 12, "color": INK},
        hoverinfo="skip", showlegend=False, cliponaxis=False,
    )
    chart.update_layout(barmode="stack", bargap=0.38)
    chart.update_xaxes(tickformat=".0%", range=[0, min(1.16, max(0.44, max(totals) + 0.17))], dtick=0.2)
    chart.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed", showgrid=False)
    return chart


def by_period(rows, periods):
    chart = figure(legend=True, secondary_axis=True)
    found = {row["label"]: row for row in rows}
    points = [found.get(period) for period in periods]
    values = [rate(row["non_completion"], row["n"]) if row else None for row in points]
    chart.add_bar(
        name="Lượt học", x=periods, y=[row["n"] if row else None for row in points],
        marker_color=PERIWINKLE, width=0.52,
        customdata=[([count_text(row["n"]), row["modules"], f"{row['min_days']}–{row['max_days']}"]
                     if row else ["", "", ""]) for row in points],
        hovertemplate="<b>%{x}</b><br>%{customdata[0]} lượt · %{customdata[1]} học phần"
                      "<br>Thời lượng các lần mở %{customdata[2]} ngày<extra></extra>",
        secondary_y=False,
    )
    chart.add_scatter(
        name="Tỷ lệ không hoàn thành", x=periods, y=values, mode="lines+markers+text", textposition="top center",
        text=[percent_text(value) if value is not None else "" for value in values],
        line={"width": 3, "color": VIOLET_DEEP}, marker={"size": 9, "line": {"color": "white", "width": 2}},
        textfont={"size": 12, "color": INK}, connectgaps=False,
        customdata=[([count_text(row["fail"]), count_text(row["withdrawn"]), count_text(row["n"])]
                     if row else ["", "", ""]) for row in points],
        hovertemplate="<b>%{x} · %{text}</b><br>%{customdata[0]} không đạt · %{customdata[1]} rút học phần"
                      "<br>%{customdata[2]} lượt học<extra></extra>",
        secondary_y=True,
    )
    chart.update_xaxes(type="category", categoryorder="array", categoryarray=periods, showgrid=False)
    chart.update_yaxes(title_text="Lượt học", rangemode="tozero", secondary_y=False)
    chart.update_yaxes(title_text="Tỷ lệ", tickformat=".0%", tickvals=[0, .25, .5, .75, 1],
                       range=[0, 1.12], showgrid=False, tickfont_color=VIOLET_DEEP, secondary_y=True)
    return chart


def by_relative_time(rows):
    chart = figure(legend=True)
    for field, name, color in (("registrations", "Đăng ký", BLUE_DEEP),
                               ("withdrawals", OUTCOME_LABELS["Withdrawn"], WITHDRAWN)):
        chart.add_bar(
            name=name, x=[row["label"] for row in rows], y=[row[field] for row in rows], marker_color=color,
            customdata=[count_text(row[field]) for row in rows],
            hovertemplate="<b>%{x} · " + name + "</b><br>%{customdata} lượt<extra></extra>",
        )
    chart.update_layout(barmode="group", bargap=0.32)
    chart.update_xaxes(showgrid=False)
    chart.update_yaxes(rangemode="tozero")
    return chart


def by_week_activity(rows, bands):
    chart = figure(legend=True)
    labels = [row["label"] for row in rows]
    for field, name, color in (
        ("completed", "Hoàn thành", COMPLETE), ("fail", OUTCOME_LABELS["Fail"], FAIL),
        ("withdrawn", OUTCOME_LABELS["Withdrawn"], WITHDRAWN),
    ):
        chart.add_bar(
            name=name, x=labels, y=[rate(row[field], row["n"]) for row in rows],
            marker_color=color, customdata=component_data(rows, field),
            hovertemplate="<b>%{x} · " + name + "</b><br>%{customdata[0]} / %{customdata[1]} lượt"
                          "<br>%{customdata[2]}<extra></extra>",
        )
    present = {row["label"]: row for row in rows}
    chart.update_layout(barmode="stack", bargap=0.4)
    chart.update_xaxes(
        type="category", categoryorder="array", categoryarray=list(bands), showgrid=False,
        tickmode="array", tickvals=list(bands),
        ticktext=[f"{label}<br>{count_text(present[label]['n'])} lượt" if label in present else label
                  for label in bands],
    )
    chart.update_yaxes(tickformat=".0%", range=[0, 1], dtick=0.25)
    return chart


def by_deadline(rows):
    chart = figure()
    labels = [OUTCOME_LABELS[row["label"]] for row in rows]
    shares = [rate(row["on_time"], row["n"]) for row in rows]
    chart.add_bar(
        y=labels, x=shares, orientation="h", marker_color=[OUTCOMES[row["label"]] for row in rows],
        text=[percent_text(value) for value in shares], textposition="outside", cliponaxis=False,
        textfont={"size": 12, "color": INK}, customdata=component_data(rows, "on_time"),
        hovertemplate="<b>%{y} · %{customdata[2]}</b><br>%{customdata[0]} bài đúng hạn"
                      "<br>%{customdata[1]} bài có đủ mốc thời gian<extra></extra>",
    )
    chart.update_layout(bargap=0.43)
    chart.update_xaxes(tickformat=".0%", range=[0, 1.14], dtick=0.25)
    chart.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed", showgrid=False)
    return chart


def by_submission_type(rows):
    chart = figure(legend=True)
    labels = [OUTCOME_LABELS[row["label"]] for row in rows]
    for field, name, color in (("tma", "TMA", FAIL), ("cma", "CMA", PERIWINKLE),
                               ("exam", "Bài thi", BLUE_DEEP)):
        chart.add_bar(
            name=name, y=labels, x=[row[field] for row in rows], orientation="h", marker_color=color,
            customdata=[count_text(row[field]) for row in rows],
            hovertemplate="<b>%{y} · " + name + "</b><br>%{customdata} bài đã nộp<extra></extra>",
        )
    chart.update_layout(barmode="stack", bargap=0.43)
    chart.update_xaxes(rangemode="tozero")
    chart.update_yaxes(categoryorder="array", categoryarray=labels, autorange="reversed", showgrid=False)
    return chart
