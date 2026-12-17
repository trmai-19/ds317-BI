"""Before-and-after charts driven by the measured quality report."""

from html import escape
from textwrap import wrap

from charts import BLUE_DEEP, FAIL, INK, PERIWINKLE, figure
from overview import MISSING_VALUE, count_text, percent_text
from quality_data import DIMENSIONS

STAGES = (("before", "Trước làm sạch", PERIWINKLE), ("after", "Sau làm sạch", FAIL))


def measurement_label(value):
    return MISSING_VALUE if value is None else percent_text(value)


def delta_label(value):
    if value is None:
        return MISSING_VALUE
    number = f"{value:+.2f}" if value else "0.00"
    return number.replace(".", ",") + " điểm %"


def score_hover(row, stage):
    rules = row.get(f"{stage}_rules_measured")
    return [measurement_label(row.get(f"{stage}_score")),
            measurement_label(row.get(f"{stage}_coverage")), MISSING_VALUE if rules is None else count_text(rules),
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


def remaining_violations(rows):
    ranking = sorted(
        ((row["after_violations"] / row["after_eligible"], row) for row in rows if row["after_violations"]),
        key=lambda entry: (-entry[0], -entry[1]["after_violations"], entry[1]["rule_id"]),
    )[:6]
    if not ranking:
        return None

    shares, rules = zip(*ranking, strict=True)
    ids = [row["rule_id"] for row in rules]
    ticks = ["<br>".join(escape(line) for line in wrap(row["rule"], width=25, max_lines=2, placeholder="…"))
             for row in rules]
    chart = figure()
    chart.add_bar(
        x=shares, y=ids, orientation="h", marker_color=FAIL, cliponaxis=False,
        text=[percent_text(share) for share in shares], textposition="outside", textfont={"color": INK},
        customdata=[[escape(row["rule"]), escape(row["table"]), count_text(row["after_violations"]),
                     count_text(row["after_eligible"])] for row in rules],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{text} vi phạm"
                      "<br>%{customdata[2]} trên %{customdata[3]} đơn vị đã đo<extra></extra>",
    )
    chart.update_layout(height=310, bargap=0.36, margin={"r": 52})
    chart.update_xaxes(tickformat=".0%", range=[0, min(1, max(.05, max(shares) * 1.18))])
    chart.update_yaxes(categoryorder="array", categoryarray=ids, tickmode="array", tickvals=ids,
                       ticktext=ticks, autorange="reversed", showgrid=False, tickfont_size=11)
    return chart


def period_trend(rows, selected_period):
    chart = figure(legend=True)
    periods = [row["presentation"] for row in rows]
    for stage, title, _ in reversed(STAGES):
        before = stage == "before"
        chart.add_scatter(
            name=title, x=periods, y=[row[f"{stage}_score"] for row in rows],
            mode="lines+markers", connectgaps=False, legendrank=1 if before else 2,
            line={"color": BLUE_DEEP if before else FAIL, "width": 3, "dash": "dash" if before else "solid"},
            marker={"size": [(10 if before else 7) + (4 if period == selected_period else 0) for period in periods],
                    "symbol": "circle-open" if before else "diamond"},
            customdata=[score_hover(row, stage) for row in rows],
            hovertemplate="<b>%{x} · " + title + "</b><br>Điểm %{customdata[0]}"
                          "<br>Độ phủ %{customdata[1]}<br>%{customdata[2]} quy tắc có điểm%{customdata[3]}<extra></extra>",
        )
    chart.update_layout(height=255)
    chart.update_xaxes(type="category", categoryorder="array", categoryarray=periods, showgrid=False)
    chart.update_yaxes(tickformat=".2%")
    return chart
