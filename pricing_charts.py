"""Pricing overview charts for the active analysis and benchmark."""

import altair as alt
import pandas as pd
import streamlit as st


BLUE = "#3066E3"
SKY = "#32AAFF"
PINK = "#D645CC"
MINT = "#52DEAD"


def chart_panel(title, caption, chart, height=230):
    with st.container(border=True, key="chart-" + title.lower().replace(" ", "-")):
        st.markdown(f"**{title}**")
        st.caption(caption)
        st.altair_chart(
            chart.properties(height=height).configure_view(stroke=None).configure_axis(
                domain=False, ticks=False, labelPadding=8, gridColor="#EDF1F8", labelColor="#475D7B",
            ),
            width="stretch", theme=None, alt=title,
        )


def show_portfolio_charts(portfolio):
    limit = 20
    left, right = st.columns(2)
    for panel, summary, title, color in (
        (left, portfolio.by_group, "Opportunity by group", BLUE),
        (right, portfolio.customers, "Opportunity by customer", SKY),
    ):
        data = summary.loc[summary["PricingImpactEUR"].gt(0)].head(limit).reset_index()
        key = summary.index.name
        bars = alt.Chart(data).mark_bar(color=color, cornerRadiusEnd=4, height=15).encode(
            y=alt.Y(f"{key}:N", sort=None, title=None, axis=alt.Axis(labelLimit=160)),
            x=alt.X("PricingImpactEUR:Q", title=None, axis=alt.Axis(labelExpr="'€' + format(datum.value, '~s')")),
            tooltip=[f"{key}:N", alt.Tooltip("PricingImpactEUR:Q", title="Opportunity (€)", format=",.2f"),
                     alt.Tooltip("PricingImpactPercentage:Q", title="Uplift", format=".1%"),
                     alt.Tooltip("ShareOfOpportunity:Q", title="Portfolio share", format=".1%")],
        )
        with panel:
            chart_panel(title, f"Top {limit} by potential sales increase at the selected percentile.",
                        bars, height=max(230, 23 * len(data)))


def show_pricing_charts(basis, report, percentile):
    if not report.transactions["CalculationStatus"].eq("Eligible").any():
        st.info("No eligible transactions for pricing. Check the exclusions in the transaction table.")
        return

    segments = report.segments.drop(index="Total").reset_index()
    segments["Node"] = "Node " + segments["Segment ID"].astype(str)
    segments["Rank"] = segments.index + 1
    segments["Cumulative"] = segments["ShareOfOpportunity"].cumsum()
    amount = alt.Tooltip("PricingImpactEUR:Q", title="Opportunity (€)", format=",.2f")
    euro_axis = alt.Axis(labelExpr="'€' + format(datum.value, '~s')", tickCount=5)
    sensitivity = pd.DataFrame({
        "Benchmark": [f"P{p}" for p in basis.sensitivity],
        "PricingImpactEUR": list(basis.sensitivity.values()),
    })
    curve = alt.Chart(sensitivity).encode(
        x=alt.X("Benchmark:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("PricingImpactEUR:Q", title=None, axis=euro_axis),
        tooltip=["Benchmark:N", amount],
    )
    selected = alt.datum.Benchmark == f"P{percentile}"
    left, right = st.columns(2)
    with left:
        bars = alt.Chart(segments.head(10)).mark_bar(color=BLUE, cornerRadiusEnd=4, height=15).encode(
            y=alt.Y("Node:N", sort=None, title=None),
            x=alt.X("PricingImpactEUR:Q", title=None, axis=euro_axis),
            tooltip=["Node:N", amount, "Transactions:Q", alt.Tooltip("SegmentRules:N", title="Rule")],
        )
        chart_panel("Opportunity by segment", "Up to 10 terminal nodes, ranked by potential sales increase.", bars)
    with right:
        points = curve.mark_circle(opacity=1).encode(
            color=alt.condition(selected, alt.value(PINK), alt.value(BLUE)),
            size=alt.condition(selected, alt.value(155), alt.value(52)),
        )
        chart_panel("Percentile sensitivity", f"Potential sales increase at each benchmark. P{percentile} is highlighted.",
                    curve.mark_line(color=BLUE, strokeWidth=2.5) + points)

    if report.kpis["PricingImpactEUR"] <= 0:
        st.caption("No positive pricing opportunity at the selected percentile.")
        return

    left, right = st.columns(2)
    with left:
        pareto = alt.Chart(segments).encode(
            x=alt.X("Rank:Q", title="Segment rank", axis=alt.Axis(tickMinStep=1), scale=alt.Scale(zero=False, padding=12)),
            tooltip=["Node:N", amount, alt.Tooltip("ShareOfOpportunity:Q", title="Share", format=".1%"),
                     alt.Tooltip("Cumulative:Q", title="Cumulative", format=".1%")],
        )
        share = alt.Y("ShareOfOpportunity:Q", title=None, axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1]))
        chart_panel("Opportunity concentration", "Bars show each segment’s share. The line shows the cumulative share.",
                    pareto.mark_bar(color=SKY).encode(y=share)
                    + pareto.mark_line(color=BLUE, point=len(segments) <= 30).encode(y="Cumulative:Q"))
    with right:
        steps = segments.set_index("Node")["PricingImpactEUR"].copy()
        if len(steps) > 5:
            steps = pd.concat([steps.head(5), pd.Series({"Other": steps.iloc[5:].sum()})])
        bridge = pd.DataFrame({"Step": steps.index, "Gain": steps.values, "End": steps.cumsum().values})
        bridge["Start"] = bridge["End"] - bridge["Gain"]
        total = report.kpis["PricingImpactEUR"]
        bridge.loc[len(bridge)] = ["Total", total, total, 0]
        bridge["Net"] = bridge["End"] + report.kpis["CurrentNetSales"]
        waterfall = alt.Chart(bridge).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Step:N", title=None, sort=None, axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("End:Q", title=None, axis=euro_axis), y2="Start:Q",
            color=alt.condition(alt.datum.Step == "Total", alt.value(BLUE), alt.value(MINT)),
            tooltip=["Step:N", alt.Tooltip("Gain:Q", title="Increase (€)", format=",.2f"),
                     alt.Tooltip("Net:Q", title="Running net sales (€)", format=",.2f")],
        )
        chart_panel("Net sales increase", "Each step adds a segment’s opportunity to the running increase.", waterfall)
