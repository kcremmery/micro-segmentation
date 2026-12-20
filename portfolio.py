"""Consolidate independently priced groups using the original Excel row as the join key."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from pricing_impact import PRICING_TARGETS, calculate_pricing, excel_workbook, pricing_rates, safe_ratio, target_label


MISSING_GROUP = "Missing group value"


@dataclass
class PreparedTransactions:
    raw: pd.DataFrame
    model: pd.DataFrame
    identifier_columns: tuple[str, ...] = ()
    target_columns: tuple[str, ...] = PRICING_TARGETS
    predictor_columns: tuple[str, ...] = ()

    def subset(self, index):
        # Keep the original worksheet positions across all trees and exports.
        return PreparedTransactions(
            self.raw.loc[index], self.model.loc[index],
            self.identifier_columns, self.target_columns, self.predictor_columns,
        )

    def pricing_data(self):
        source = self.raw.set_axis(pd.Index(self.raw.index + 2, name="Excel row"))
        columns = list(dict.fromkeys(["NetSales", *PRICING_TARGETS, *self.target_columns]))
        finance = self.model.reindex(columns=columns)
        finance[list(PRICING_TARGETS)] = finance[list(PRICING_TARGETS)] / 100
        finance.index = source.index
        return source, finance


def scoped_ids(group, ids):
    return group + "_" + ids.astype("Int64").astype("string")


def pricing_rows(group, basis, report):
    tx = report.transactions
    valid = tx["CalculationStatus"].eq("Eligible")
    inputs = basis.inputs
    if basis.target not in PRICING_TARGETS:
        return pd.DataFrame({
            "Group": group, "CustomerID": inputs["Customer"],
            "SegmentID": scoped_ids(group, inputs["Segment"]),
            "Actual": inputs["Actual"].where(valid),
            "CurrentNetSales": inputs["NetSales"].where(valid),
        })
    current = tx["CurrentNetSales"].where(valid)
    proposed = tx["ProposedNetSales"].where(valid)
    impact = tx["PricingImpactEUR"].where(valid)
    cm = inputs["CM"].where(valid)
    gross = inputs["GrossSales"].where(valid)
    return pd.DataFrame({
        "Group": group, "CustomerID": inputs["Customer"],
        "SegmentID": scoped_ids(group, inputs["Segment"]),
        "EligibleTransactions": valid, "AffectedTransactions": tx["PricingOpportunityFlag"],
        "AffectedCustomer": inputs["Customer"].where(tx["PricingOpportunityFlag"]),
        "CurrentNetSales": current, "ProposedNetSales": proposed, "PricingImpactEUR": impact,
        "ExcludedNetSales": tx["CurrentNetSales"].where(~valid),
        "CurrentContributionMarginEUR": cm, "IncrementalContributionMarginEUR": impact.where(cm.notna()),
        "CMNet": current.where(cm.notna()), "ProposedCMNet": proposed.where(cm.notna()),
        "Gross": gross, "DiscountNet": current.where(gross.notna()),
        "ProposedDiscountNet": proposed.where(gross.notna()),
    })


def summarise(rows, keys, target, total):
    """Aggregate eligible amounts first, so each percentage has the correct sales base."""
    grouped = rows.groupby(keys, dropna=False, sort=False)
    if target not in PRICING_TARGETS:
        return grouped.agg(
            Transactions=("Actual", "size"), EligibleTransactions=("Actual", "count"),
            Mean=("Actual", "mean"), Median=("Actual", "median"),
            CurrentNetSales=("CurrentNetSales", "sum"),
        )
    sums = grouped[[
        "CurrentNetSales", "ProposedNetSales", "PricingImpactEUR", "EligibleTransactions",
        "AffectedTransactions", "ExcludedNetSales", "CurrentContributionMarginEUR",
        "IncrementalContributionMarginEUR", "CMNet", "ProposedCMNet", "Gross",
        "DiscountNet", "ProposedDiscountNet",
    ]].sum(min_count=1)
    summary = sums[["CurrentNetSales", "ProposedNetSales", "PricingImpactEUR",
                    "EligibleTransactions", "AffectedTransactions"]].fillna(0)
    summary["Transactions"] = grouped.size()
    summary["ExcludedTransactions"] = summary["Transactions"] - summary["EligibleTransactions"]
    summary["ExcludedNetSales"] = sums["ExcludedNetSales"]
    summary["CurrentContributionMarginEUR"] = sums["CurrentContributionMarginEUR"]
    summary["IncrementalContributionMarginEUR"] = sums["IncrementalContributionMarginEUR"]
    summary["ProposedContributionMarginEUR"] = sums["CurrentContributionMarginEUR"] + sums["IncrementalContributionMarginEUR"]
    summary = summary.assign(**pricing_rates(summary, target, sums["Gross"], sums["CMNet"], sums["ProposedCMNet"]))
    summary["CurrentWeightedDiscount"] = 1 - safe_ratio(sums["DiscountNet"], sums["Gross"])
    summary["ProposedWeightedDiscount"] = 1 - safe_ratio(sums["ProposedDiscountNet"], sums["Gross"])
    summary["ShareOfOpportunity"] = summary["PricingImpactEUR"] / total if total else np.nan
    if "CustomerID" not in keys:
        summary["UniqueCustomers"] = grouped["CustomerID"].nunique()
        summary["AffectedCustomers"] = grouped["AffectedCustomer"].nunique()
    if "Group" not in keys:
        summary["Groups"] = grouped["NamedGroup"].nunique()
    if "SegmentID" not in keys:
        summary["Segments"] = grouped["SegmentID"].nunique()
    return summary.sort_values("PricingImpactEUR", ascending=False, kind="stable")


class PortfolioReport:
    def __init__(self, groups, percentile, reports=None):
        self.groups = groups
        self.percentile = percentile
        self.target = next(iter(groups.values())).basis.target
        self.reports = reports or {
            name: calculate_pricing(group.basis, percentile) for name, group in groups.items()
        }
        self.rows = pd.concat([
            pricing_rows(name, group.basis, self.reports[name]) for name, group in groups.items()
        ], verify_integrity=True)
        missing = [name for name, group in groups.items() if group.status == MISSING_GROUP]
        self.rows["NamedGroup"] = self.rows["Group"].mask(self.rows["Group"].isin(missing))
        self.total = self.rows["PricingImpactEUR"].sum() if self.target in PRICING_TARGETS else None
        self.unknown = "(Unidentified)"
        while self.rows["CustomerID"].eq(self.unknown).any():
            self.unknown += "*"

    @cached_property
    def kpis(self):
        return summarise(self.rows.assign(Portfolio=1), ["Portfolio"], self.target, self.total).iloc[0]

    @cached_property
    def by_group(self):
        table = summarise(self.rows, ["Group"], self.target, self.total)
        table["Status"] = [self.groups[name].status for name in table.index]
        table["ccp_alpha"] = table.index.map({
            name: group.result.model.ccp_alpha for name, group in self.groups.items() if group.result is not None
        })
        return table

    def customer_summary(self, keys):
        summary = summarise(self.rows, keys, self.target, self.total).reset_index()
        summary["CustomerID"] = summary["CustomerID"].fillna(self.unknown)
        return summary.set_index("CustomerID")

    @cached_property
    def customers(self):
        return self.customer_summary(["CustomerID"])

    @cached_property
    def customer_groups(self):
        return self.customer_summary(["CustomerID", "Group"])

    @cached_property
    def customer_segments(self):
        return self.customer_summary(["CustomerID", "Group", "SegmentID"])

    def customer_tables(self):
        return {"Customers": self.customers, "Customer Groups": self.customer_groups,
                "Customer Segments": self.customer_segments}

    def transactions(self):
        frames = []
        for name, report in self.reports.items():
            tx = report.transactions
            keys = self.rows.loc[tx.index, ["Group", "SegmentID"]].copy()
            keys["NodeID"] = scoped_ids(name, tx["CART_Node_ID"])
            # Preserve same-named source columns alongside the globally unique keys.
            rename = {}
            for column in keys.columns.intersection(tx.columns):
                label = f"Source: {column}"
                while label in tx:
                    label = f"Source: {label}"
                rename[column] = label
            frames.append(pd.concat([keys, tx.rename(columns=rename)], axis=1))
        return pd.concat(frames).sort_index()

    def model_tables(self):
        nodes = []
        for name, group in self.groups.items():
            if group.result is None:
                continue
            table = self.reports[name].nodes.reset_index()
            table.insert(0, "Group", name)
            table["NodeID"] = scoped_ids(name, table["NodeID"])
            table["ParentNodeID"] = scoped_ids(name, table["ParentNodeID"])
            nodes.append(table)
        if nodes:
            nodes = pd.concat(nodes, ignore_index=True).set_index("NodeID")
        else:
            nodes = next(iter(self.reports.values())).nodes.iloc[:0].assign(Group="")
        segments = nodes.loc[nodes["IsLeaf"]].rename_axis("SegmentID").copy()
        if self.target in PRICING_TARGETS:
            segments["ShareOfOpportunity"] = segments["PricingImpactEUR"] / self.total if self.total else np.nan
        return segments, nodes

    def diagnostics(self, transactions):
        status = transactions["CalculationStatus"]
        unknown = self.rows["CustomerID"].isna()
        issues = transactions.loc[status.ne("Eligible") | unknown, ["Group", "CalculationStatus"]].copy()
        issues.insert(1, "CustomerID", self.rows["CustomerID"])
        issues["MissingCustomerID"] = unknown.loc[issues.index]
        issues["GroupStatus"] = issues["Group"].map({name: group.status for name, group in self.groups.items()})
        return issues

    def workbook(self, variable, parameters):
        settings = {"Pre-segmentation": variable, "Target percentile": f"P{self.percentile}",
                    **{k: ", ".join(v) if isinstance(v, list) else v for k, v in parameters.items()}}
        if "cp" in settings and settings["cp"] is None:
            settings["cp"] = "Automatic"
        settings["target_variable"] = target_label(self.target)
        segments, nodes = self.model_tables()
        transactions = self.transactions()
        return excel_workbook({
            "Portfolio KPIs": self.kpis.rename("Portfolio").to_frame(),
            "Groups": self.by_group, **self.customer_tables(),
            "Segments": segments, "Nodes": nodes, "Transactions": transactions,
            "Diagnostics": self.diagnostics(transactions),
            "Settings": pd.Series(settings, name="Value").rename_axis("Setting").to_frame(),
        }, target=self.target)
