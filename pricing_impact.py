"""Transaction pricing and CART reconciliation, independent of Streamlit."""

from dataclasses import dataclass
from functools import cached_property
import io
import re

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


PERCENTILES = tuple(range(10, 100, 10))
DISCOUNT_TARGET = "DiscountPct"
MARGIN_TARGET = "ContributionMarginPct"
PRICING_TARGETS = (DISCOUNT_TARGET, MARGIN_TARGET)
SOURCE_RATES = {"Discount%": DISCOUNT_TARGET, "ContributionMargin%": MARGIN_TARGET}
TARGET_NAMES = {key: name for name, key in SOURCE_RATES.items()}


def target_label(name):
    return TARGET_NAMES.get(name, name)


def optional_column(source, *names):
    def normalized(name):
        return re.sub(r"[^a-z0-9%]", "", str(name).lower())

    columns = {normalized(name): name for name in source.columns}
    return next((columns[normalized(name)] for name in names if normalized(name) in columns), None)


def safe_ratio(numerator, denominator):
    if isinstance(denominator, pd.Series):
        return numerator.where(np.isfinite(numerator)) / denominator.where(np.isfinite(denominator) & denominator.gt(0))
    return numerator / denominator if np.isfinite(denominator) and denominator > 0 and np.isfinite(numerator) else np.nan


@dataclass
class PricingBasis:
    source: pd.DataFrame
    inputs: pd.DataFrame
    nodes: pd.DataFrame
    node_rows: tuple
    target: str

    @cached_property
    def sensitivity(self):
        """One curve per fitted tree, using the same exclusions as the displayed report."""
        return {
            p: _pricing_details(self, p)["PricingImpactEUR"].sum()
            for p in PERCENTILES
        }


@dataclass
class PricingReport:
    transactions: pd.DataFrame
    nodes: pd.DataFrame
    segments: pd.DataFrame
    kpis: pd.Series


def calculate_segment_percentiles(actual):
    return actual.quantile([p / 100 for p in PERCENTILES], interpolation="linear").set_axis(
        [f"P{p}" for p in PERCENTILES]
    )


def prepare_pricing(source, finance, leaf_ids, decision_path, left, right, target, rules, parse_number):
    """Validate the source amounts and compute each node's distribution once."""
    discount_model = target == DISCOUNT_TARGET
    net = finance["NetSales"].astype(float)
    discount = finance["DiscountPct"].astype(float)
    margin = finance["ContributionMarginPct"].astype(float)
    if "CustomerID" in source:
        customer = source["CustomerID"].astype("string").str.strip().replace("", pd.NA)
    else:
        customer = pd.Series(pd.NA, index=source.index, dtype="string")
    segment = leaf_ids.reindex(source.index).astype("Int64")

    if target not in PRICING_TARGETS:
        # A custom target supports segment statistics without implying a price change.
        actual = finance[target].astype(float)
        inputs = pd.DataFrame({
            "Segment": segment, "Customer": customer, "NetSales": net.where(np.isfinite(net)),
            "Actual": actual.where(np.isfinite(actual)),
            "Status": np.select(
                [~np.isfinite(actual), segment.isna()],
                ["Missing or non-finite target", "No CART segment (incomplete model inputs)"],
                default="Eligible",
            ),
        })
        return build_node_statistics(source, inputs, leaf_ids, decision_path, left, right, target, rules)

    def amount(*names):
        column = optional_column(source, *names)
        if column is None:
            empty = pd.Series(np.nan, index=source.index)
            return empty, empty.notna()
        raw = source[column]
        present = raw.astype("string").str.strip().fillna("").ne("")
        return raw.map(parse_number).astype(float), present

    gross, gross_supplied = amount("GrossSales", "GrossSalesEUR", "GrossSalesAmount")
    cost, cost_supplied = amount("VariableCost", "VariableCostEUR", "VariableCostAmount", "TotalVariableCost")
    cm, cm_supplied = amount("ContributionMarginEUR", "ContributionMarginAmount", "ContributionMargin")
    quantity, quantity_supplied = amount("Quantity", "TransactionQuantity", "SalesQuantity", "Qty")
    credit = pd.Series(False, index=source.index)
    for name in ("TransactionType", "DocumentType"):
        column = optional_column(source, name)
        if column is not None:
            credit |= source[column].astype("string").str.contains(
                r"\b(?:credit[\s_-]*(?:note|memo)|return(?:ed|s)?)\b", case=False, na=False
            )
    for name in ("IsCreditNote", "IsReturn"):
        column = optional_column(source, name)
        if column is not None:
            credit |= source[column].astype("string").str.strip().str.lower().isin(
                ["true", "yes", "1", "1.0"]
            )
    credit |= quantity.lt(0)

    valid_net = np.isfinite(net) & net.gt(0) & ~credit
    valid_discount = np.isfinite(discount) & discount.ge(0) & discount.lt(1)
    valid_margin = np.isfinite(margin) & margin.lt(1)

    # Allow for cents and for rates recorded to two decimal places in percent units.
    def consistent(amount, expected, scale):
        return (amount - expected).abs().le(0.01 + scale.abs() * 0.00005)

    gross_consistent = np.isfinite(gross) & gross.gt(0) & consistent(net, gross * (1 - discount), gross)
    gross = gross.where(gross_supplied, net / (1 - discount.where(valid_discount)))
    gross = gross.where(valid_net & valid_discount & (~gross_supplied | gross_consistent) & np.isfinite(gross))

    # Supplied transaction totals take precedence when consistent with the rate.
    actual_cm = (net - cost).where(cost_supplied, cm.where(cm_supplied, net * margin.where(valid_margin)))
    actual_cost = cost.where(cost_supplied, net - actual_cm)
    valid_cost = np.isfinite(actual_cost) & actual_cost.ge(0) & np.isfinite(actual_cm)
    valid_cost &= (~cost_supplied | np.isfinite(cost)) & (~cm_supplied | np.isfinite(cm))
    valid_cost &= ~(cost_supplied & cm_supplied) | consistent(cm, actual_cm, net)
    valid_cost &= ~valid_margin | consistent(actual_cm, net * margin, net)
    # A missing ancillary margin rate can still be covered by an explicit CM or cost.
    valid_cost &= valid_margin | (margin.isna() & (cost_supplied | cm_supplied))
    actual_cm = actual_cm.where(valid_net & valid_cost)
    actual_cost = actual_cost.where(valid_net & valid_cost)

    actual = discount if discount_model else margin
    valid_target = valid_discount if discount_model else valid_margin
    valid_amount = gross.notna() if discount_model else actual_cost.notna()
    status = np.select(
        [~np.isfinite(net), credit | net.lt(0), net.eq(0), ~np.isfinite(actual),
         ~valid_target, ~valid_amount, segment.isna()],
        ["Missing or non-finite net sales", "Credit note or return", "Zero net sales",
         "Missing or non-finite target",
         "Discount outside [0%, 100%)" if discount_model else "Contribution margin at or above 100%",
         "Invalid or inconsistent gross sales" if discount_model else "Invalid or inconsistent variable cost or contribution margin",
         "No CART segment (incomplete model inputs)"],
        default="Eligible",
    )
    inputs = pd.DataFrame({
        "Segment": segment, "Customer": customer, "NetSales": net.where(np.isfinite(net)),
        "GrossSales": gross, "Actual": actual.where(np.isfinite(actual)), "Cost": actual_cost,
        "CM": actual_cm, "Status": status,
    }, index=source.index)
    if quantity_supplied.any():
        inputs["Quantity"] = quantity.where(np.isfinite(quantity) & quantity.gt(0))

    return build_node_statistics(source, inputs, leaf_ids, decision_path, left, right, target, rules)


def build_node_statistics(source, inputs, leaf_ids, decision_path, left, right, target, rules):
    assigned = source.index.get_indexer(leaf_ids.index)
    positions = tuple(assigned[decision_path.indices[start:stop]]
                      for start, stop in zip(decision_path.indptr[:-1], decision_path.indptr[1:]))
    parents = [None] * len(left)
    depths = [0] * len(left)
    statistics = []
    for node, rows in enumerate(positions):
        for child in (left[node], right[node]):
            if child >= 0:
                parents[child] = node
                depths[child] = depths[node] + 1
        data = inputs.iloc[rows]
        eligible = data.loc[data["Status"].eq("Eligible"), "Actual"]
        stats = {
            "NodeID": node, "ParentNodeID": parents[node], "Depth": depths[node],
            "IsLeaf": left[node] < 0, "SegmentRules": rules[node],
            "Transactions": len(data), "UniqueCustomers": data["Customer"].nunique(),
            "TotalNetSales": data["NetSales"].sum(min_count=1),
        }
        if target in PRICING_TARGETS:
            stats["TotalGrossSales"] = data["GrossSales"].sum(min_count=1)
            stats["TotalContributionMargin"] = data["CM"].sum(min_count=1)
        statistics.append({
            **stats,
            "Mean": eligible.mean(), "Median": eligible.median(), "StdDev": eligible.std(),
            **calculate_segment_percentiles(eligible).to_dict(),
        })
    nodes = pd.DataFrame(statistics).set_index("NodeID")
    nodes["ParentNodeID"] = nodes["ParentNodeID"].astype("Int64")
    return PricingBasis(source, inputs, nodes, positions, target)


def calculate_discount_impact(net, actual, benchmark, gross):
    proposed = np.minimum(actual, benchmark)
    impact = gross * (actual - proposed)
    return proposed, net + impact, impact


def calculate_margin_impact(net, actual, benchmark, cost):
    proposed = np.maximum(actual, benchmark)
    proposed_net = (cost / (1 - benchmark.where(benchmark.lt(1)))).where(actual.lt(benchmark), net)
    proposed_net = np.maximum(net, proposed_net)
    return proposed, proposed_net, proposed_net - net


def _pricing_details(basis, percentile):
    inputs = basis.inputs
    benchmark = inputs["Segment"].map(basis.nodes[f"P{percentile}"])
    net, actual = inputs["NetSales"], inputs["Actual"]
    details = pd.DataFrame({
        "CART_Node_ID": inputs["Segment"].notna().map({True: 0, False: pd.NA}).astype("Int64"),
        "CART_Segment_ID": inputs["Segment"], "SelectedPercentile": f"P{percentile}",
        "ActualTargetValue": actual, "SegmentTargetValue": benchmark,
    }, index=inputs.index)
    if basis.target not in PRICING_TARGETS:
        return details.assign(CalculationStatus=inputs["Status"])
    eligible = inputs["Status"].eq("Eligible")
    valid_benchmark = np.isfinite(benchmark) & benchmark.lt(1)
    if basis.target == DISCOUNT_TARGET:
        proposed, proposed_net, impact = calculate_discount_impact(net, actual, benchmark, inputs["GrossSales"])
        improvement = actual - proposed
    else:
        proposed, proposed_net, impact = calculate_margin_impact(net, actual, benchmark, inputs["Cost"])
        improvement = proposed - actual
    increase = impact / net.where(net.gt(0))
    finite_result = np.isfinite(proposed_net) & np.isfinite(impact) & np.isfinite(increase)
    valid = eligible & valid_benchmark & finite_result
    affected = valid & impact.gt(0)
    # If rounding in a supplied cost means no price change is needed, keep the actual rate.
    proposed = proposed.where(affected, actual)
    improvement = improvement.where(affected, 0)
    status = inputs["Status"].mask(eligible & ~valid_benchmark, "No valid segment benchmark")
    status = status.mask(eligible & valid_benchmark & ~finite_result, "Non-finite pricing result")
    details = details.assign(
        ProposedTargetValue=proposed.where(valid), TargetImprovementPP=improvement.where(valid) * 100,
        CurrentNetSales=net, ProposedNetSales=proposed_net.where(valid),
        PricingImpactEUR=impact.where(valid), PriceIncreasePercentage=increase.where(valid),
        PricingOpportunityFlag=affected,
    )
    if inputs["CM"].notna().any():
        details["CurrentContributionMarginEUR"] = inputs["CM"]
        details["ProposedContributionMarginEUR"] = (inputs["CM"] + impact).where(valid)
        details["IncrementalContributionMarginEUR"] = impact.where(valid & inputs["CM"].notna())
    if "Quantity" in inputs:
        quantity = inputs["Quantity"]
        for name, amount in (("CurrentNetUnitPrice", net), ("ProposedNetUnitPrice", proposed_net.where(valid)),
                             ("UnitPriceIncreaseEUR", impact.where(valid))):
            per_unit = amount / quantity
            details[name] = per_unit.where(np.isfinite(per_unit))
    details["CalculationStatus"] = status
    return details


def calculate_transaction_impact(basis, percentile):
    details = _pricing_details(basis, percentile)
    # Preserve values of any original column whose name happens to match a derived field.
    used_names = set(basis.source) | set(details)
    rename = {}
    for column in details.columns.intersection(basis.source.columns):
        label = f"Source: {column}"
        while label in used_names:
            label = f"Source: {label}"
        rename[column] = label
        used_names.add(label)
    source = basis.source.rename(columns=rename)
    return pd.concat([source, details], axis=1)


def pricing_rates(totals, target, gross, cm_net, proposed_cm_net):
    """Use the same denominators for individual nodes and vectorised portfolio summaries."""
    current = safe_ratio(totals["CurrentContributionMarginEUR"], cm_net)
    proposed = safe_ratio(totals["ProposedContributionMarginEUR"], proposed_cm_net)
    net = totals["CurrentNetSales"]
    return {
        "PricingImpactPercentage": safe_ratio(totals["PricingImpactEUR"], net),
        "AffectedTransactionsPercentage": safe_ratio(totals["AffectedTransactions"], totals["EligibleTransactions"]),
        "CurrentCMPercentage": current, "ProposedCMPercentage": proposed,
        "MarginImprovementPP": (proposed - current) * 100,
        "CurrentWeightedTarget": 1 - safe_ratio(net, gross) if target == DISCOUNT_TARGET else current,
        "ProposedWeightedTarget": 1 - safe_ratio(totals["ProposedNetSales"], gross) if target == DISCOUNT_TARGET else proposed,
    }


def calculate_pricing_kpis(basis, transactions):
    """Reconcile any view of the transaction calculation using eligible rows."""
    valid = transactions["CalculationStatus"].eq("Eligible")
    eligible = transactions.loc[valid]
    finance = basis.inputs.loc[eligible.index]
    net = eligible["CurrentNetSales"].sum()
    proposed_net = eligible["ProposedNetSales"].sum()
    impact = eligible["PricingImpactEUR"].sum()
    affected = eligible["PricingOpportunityFlag"]
    cm = finance["CM"]
    cm_known = cm.notna()
    current_cm = cm.sum(min_count=1)
    incremental_cm = eligible.loc[cm_known, "PricingImpactEUR"].sum(min_count=1)
    proposed_cm = current_cm + incremental_cm
    totals = {
        "EligibleTransactions": len(eligible), "CurrentNetSales": net, "ProposedNetSales": proposed_net,
        "PricingImpactEUR": impact, "AffectedTransactions": int(affected.sum()),
        "AffectedCustomers": finance.loc[affected, "Customer"].nunique(),
        "CurrentContributionMarginEUR": current_cm, "ProposedContributionMarginEUR": proposed_cm,
        "IncrementalContributionMarginEUR": incremental_cm,
        "ExcludedTransactions": int((~valid).sum()),
        "ExcludedNetSales": transactions.loc[~valid, "CurrentNetSales"].sum(min_count=1),
    }
    totals.update(pricing_rates(
        totals, basis.target, finance["GrossSales"].sum(),
        eligible.loc[cm_known, "CurrentNetSales"].sum(), eligible.loc[cm_known, "ProposedNetSales"].sum(),
    ))
    return totals


def calculate_pricing(basis, percentile):
    if percentile not in PERCENTILES:
        raise ValueError("Select a percentile from P10 to P90 in increments of ten.")
    transactions = calculate_transaction_impact(basis, percentile)
    if basis.target not in PRICING_TARGETS:
        nodes = basis.nodes.assign(SelectedPercentile=f"P{percentile}", TargetValue=basis.nodes[f"P{percentile}"])
        segments = nodes.loc[nodes["IsLeaf"]].rename_axis("Segment ID")
        return PricingReport(transactions, nodes, segments, nodes.loc[0])
    impacts = pd.DataFrame([calculate_pricing_kpis(basis, transactions.iloc[rows]) for rows in basis.node_rows],
                           index=basis.nodes.index)
    nodes = basis.nodes.join(impacts).assign(
        SelectedPercentile=f"P{percentile}", TargetValue=basis.nodes[f"P{percentile}"]
    )
    kpis = pd.Series(calculate_pricing_kpis(basis, transactions))
    segments = nodes.loc[nodes["IsLeaf"]].sort_values("PricingImpactEUR", ascending=False, kind="stable").copy()
    total_impact = kpis["PricingImpactEUR"]
    segments["ShareOfOpportunity"] = segments["PricingImpactEUR"] / total_impact if total_impact else np.nan
    total = nodes.loc[[0]].rename(index={0: "Total"}).assign(
        ParentNodeID=pd.array([pd.NA], dtype="Int64"), IsLeaf=False, TargetValue=np.nan,
        SegmentRules="All leaves", ShareOfOpportunity=1.0 if total_impact else np.nan,
    )
    segments = pd.concat([segments, total])
    segments.index.name = "Segment ID"
    return PricingReport(transactions, nodes, segments, kpis)


RATE_COLUMNS = {
    "CurrentWeightedDiscount", "ProposedWeightedDiscount",
    "ActualTargetValue", "SegmentTargetValue", "ProposedTargetValue", "PriceIncreasePercentage",
    "Mean", "Median", "StdDev", "TargetValue", "CurrentWeightedTarget", "ProposedWeightedTarget",
    "PricingImpactPercentage", "AffectedTransactionsPercentage", "ShareOfOpportunity",
    "CurrentCMPercentage", "ProposedCMPercentage", *(f"P{p}" for p in PERCENTILES),
}


def pricing_workbook(basis, report, view, segment_summary, customer_tables=None):
    """Export the analysis and the full filtered view, independent of pagination."""
    if basis.target not in PRICING_TARGETS:
        return excel_workbook({
            "Segments": segment_summary, "Nodes": report.nodes,
            "Transactions": report.transactions, "Filtered transactions": view,
            **(customer_tables() if customer_tables else {}),
            "Settings": pd.Series({"Target": basis.target}, name="Value").to_frame(),
        }, target=basis.target)
    view_kpis = calculate_pricing_kpis(basis, view)
    kpis = pd.DataFrame({"Analysis": report.kpis, "Filtered transactions": pd.Series(view_kpis)})
    sheets = {
        "Pricing KPIs": kpis, "Segments": segment_summary, "Nodes": report.nodes,
        "Transactions": report.transactions.sort_values("PricingImpactEUR", ascending=False, kind="stable"),
        "Filtered transactions": view,
    }
    if customer_tables:
        sheets.update(customer_tables())
    return excel_workbook(sheets)


def excel_workbook(sheets, target=DISCOUNT_TARGET):
    output = io.BytesIO()
    header_fill = PatternFill("solid", fgColor="204B85")
    header_font = Font(name="Calibri", bold=True, color="FFFFFF")
    header_alignment = Alignment(vertical="center", horizontal="left", indent=1)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            kpi_sheet = name in {"Pricing KPIs", "Portfolio KPIs"}
            frame.to_excel(writer, sheet_name=name, freeze_panes=(1, 1),
                           index_label="Metric" if kpi_sheet else frame.index.name)
            sheet = writer.sheets[name]
            sheet.sheet_view.showGridLines = False
            sheet.row_dimensions[1].height = 24
            for col, cell in enumerate(sheet[1], 1):
                cell.fill, cell.font, cell.alignment = header_fill, header_font, header_alignment
                sample = [len(str(sheet.cell(i, col).value)) for i in range(2, min(len(frame), 100) + 2)]
                width = max(15, len(str(cell.value)) + 6, max(sample, default=0) + 2)
                sheet.column_dimensions[get_column_letter(col)].width = min(width, 65)
            for index, row in enumerate(sheet.iter_rows()):
                for position, cell in enumerate(row):
                    if cell.data_type in {"f", "e"}:
                        cell.data_type = "s"
                    if cell.data_type != "n" or cell.value is None or position == 0 or index == 0:
                        continue
                    field = frame.index[index - 1] if kpi_sheet else frame.columns[position - 1]
                    if field in RATE_COLUMNS and target in PRICING_TARGETS:
                        cell.number_format = "0.00%"
                    elif field in RATE_COLUMNS and target.endswith("%"):
                        cell.number_format = '0.00"%"'
                    elif field.startswith(("Mean_", "Median_", "Avg_")) and field.endswith("%"):
                        cell.number_format = '0.00"%"'
                    elif field.endswith(("EUR", "Sales", "Margin", "UnitPrice")) or field.endswith("PP"):
                        cell.number_format = "#,##0.00"
            sheet.auto_filter.ref = sheet.dimensions
    return output.getvalue()
