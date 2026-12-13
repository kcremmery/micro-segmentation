"""
Micro-segmentation CART app

Run:
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m streamlit run micro-segmentation_app.py

Input:
    - Upload an Excel file and run analysis.

"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, partial
from html import escape
from pathlib import Path
from typing import Any, Iterable

import io
import math
import re
import textwrap
import zipfile

import matplotlib

# Streamlit runs the app in a worker thread; GUI backends can crash on macOS.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v2 as components
from matplotlib.patches import Rectangle
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor, _tree

from pricing_impact import (
    PERCENTILES, RATE_COLUMNS, PricingBasis, calculate_pricing, calculate_pricing_kpis,
    prepare_pricing, pricing_workbook,
)
from pricing_charts import show_portfolio_charts, show_pricing_charts
from portfolio import MISSING_GROUP, PortfolioReport, PreparedTransactions


# ============================================================
# CART segmentation on sales transactions from input.xlsx
# Targets: DiscountPct (default) or ContributionMarginPct
#
# Features:
# - Loads Excel file "input.xlsx" or uploaded Excel file
# - Reads all columns as text for robust European-format parsing
# - Supports European number formatting:
#     decimal separator = ","
#     thousands separator = "."
# - Builds a CART regression tree using scikit-learn
# - Optional manual max depth in settings
# - Allows exclusion of selected predictors in settings
# - Calculates terminal-node summary:
#     * number of transactions
#     * mean selected target
#     * median selected target
#     * total NetSales
#     * average of the other target variable
# - Displays tree visually
# - Tree node labels include:
#     * training R² for the whole tree (root node only)
#     * predicted mean of the selected target
#     * median of the selected target
#     * number of transactions
#     * total NetSales
#     * average of the other target variable
# ============================================================

TARGET_VARIABLES = ("DiscountPct", "ContributionMarginPct")
TARGET_NAMES = {"DiscountPct": "Discount", "ContributionMarginPct": "Contribution margin"}
REQUIRED_COLUMNS = [
    "CustomerID", "UPN", "Year", "Month", "NetSales", "FreightContribution",
    "ContributionMargin%", "SalesChannel", "Discount%", "MakeBuy", "SalesRegion", "OrderSize",
]
SOURCE_RATES = {"Discount%": "DiscountPct", "ContributionMargin%": "ContributionMarginPct"}


# ----------------------------
# 1. Helper functions
# ----------------------------

def parse_euro_numeric(value: Any) -> float:
    """
    Parse Belgian/European formatted numbers such as '1.234,56%' or '€ 1.234,56'.

    Real numeric Excel cells are returned as-is. Text values with a comma are
    treated as Belgian/European numbers. Text values with only a dot are treated
    as normal decimal numbers unless they clearly look like thousands grouping.
    """
    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    x = str(value).strip()
    x = x.replace("\u00A0", "")
    x = x.replace(" ", "")
    x = x.replace("%", "")
    x = x.replace("€", "")

    if x == "":
        return np.nan

    if "," in x:
        x = x.replace(".", "")
        x = x.replace(",", ".")
    elif re.fullmatch(r"[+-]?[1-9]\d{0,2}(\.\d{3})+", x):
        x = x.replace(".", "")

    try:
        return float(x)
    except ValueError:
        return np.nan


def format_eu_number(value: Any, digits: int = 0) -> str:
    """Format a number using European thousands and decimal separators."""
    if pd.isna(value):
        return "NA"

    rounded = round(float(value), digits)
    text = f"{rounded:,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def clean_factor(series: pd.Series) -> pd.Series:
    """Mimic R factor preparation while keeping missing values detectable."""
    return series.astype("string").str.strip()


def make_unique(values: Iterable[str]) -> list[str]:
    """Make duplicate column names unique, similar to R's name repair behavior."""
    seen: dict[str, int] = {}
    out: list[str] = []

    for value in values:
        base = str(value)
        if base not in seen:
            seen[base] = 0
            out.append(base)
        else:
            seen[base] += 1
            out.append(f"{base}...{seen[base]}")

    return out


def one_hot_encoder() -> OneHotEncoder:
    """
    Create a OneHotEncoder compatible with recent and older scikit-learn versions.

    scikit-learn >= 1.2 uses sparse_output.
    Older versions use sparse.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@dataclass
class CartAnalysisResult:
    model: DecisionTreeRegressor
    pipeline: Pipeline
    model_df: pd.DataFrame
    transactions: pd.DataFrame
    decision_path: sparse.csc_matrix
    predictor_vars: list[str]
    terminal_summary: pd.DataFrame
    info_text: str
    na_diag: pd.DataFrame
    feature_names: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    target_variable: str
    pricing_basis: PricingBasis

    @cached_property
    def node_labels(self) -> dict[int, str]:
        return build_node_labels(self)

    @cached_property
    def cp_table(self) -> pd.DataFrame:
        # Pruning diagnostics fit additional models. Only compute them for a viewed tree.
        encoded = self.pipeline.named_steps["preprocessor"].transform(self.model_df[self.predictor_vars])
        return build_cp_table_approximation(
            encoded, self.model_df[self.target_variable].to_numpy(),
            self.model.min_samples_split, self.model.min_samples_leaf, self.model.max_depth,
        )


class NoCompleteTransactions(ValueError):
    def __init__(self, pricing_basis):
        super().__init__("No complete transactions are available to fit the CART tree.")
        self.pricing_basis = pricing_basis


# ----------------------------
# 2. Core analysis function
# ----------------------------

def read_transactions(file_path_or_buffer) -> PreparedTransactions:
    # Input data always comes from the first worksheet.
    with pd.ExcelFile(file_path_or_buffer, engine="openpyxl") as workbook:
        headers = next(workbook.book.worksheets[0].values, ())
        identifiers = {name: "string" for name in headers if str(name).startswith("[Pre]") or name == "CustomerID"}
        df_raw = pd.read_excel(workbook, sheet_name=0, dtype=identifiers)
        # Text percentages and plain numbers in the existing schema use points.
        # Excel percent-formatted numbers explicitly store fractions.
        percentage_columns = {
            df_raw.columns.get_loc(name): name for name in SOURCE_RATES if name in df_raw
            and df_raw[name].dropna().map(lambda value: isinstance(value, (int, float))).any()
        }
        source_rates = {name: df_raw[name].map(parse_euro_numeric) for name in SOURCE_RATES if name in df_raw}
        if percentage_columns:
            first, last = min(percentage_columns), max(percentage_columns)
            for index, row in enumerate(workbook.book.worksheets[0].iter_rows(
                min_row=2, max_row=len(df_raw) + 1, min_col=first + 1, max_col=last + 1
            )):
                for position, name in percentage_columns.items():
                    cell = row[position - first]
                    excel_format = re.sub(r'"[^"]*"|\\.', "", cell.number_format or "")
                    if cell.data_type == "n" and isinstance(cell.value, (int, float)) and "%" in excel_format:
                        source_rates[name].iat[index] *= 100

    df_raw.columns = make_unique(df_raw.columns)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
    if missing_cols:
        raise ValueError(
            "Missing required columns in Excel file: " + ", ".join(missing_cols)
        )

    df = pd.DataFrame(
        {
            "CustomerID": clean_factor(df_raw["CustomerID"]),
            "UPN": clean_factor(df_raw["UPN"]),
            "Year": df_raw["Year"].map(parse_euro_numeric),
            "Month": df_raw["Month"].map(parse_euro_numeric),
            "NetSales": df_raw["NetSales"].map(parse_euro_numeric),
            "FreightContribution": df_raw["FreightContribution"].map(parse_euro_numeric),
            "ContributionMarginPct": source_rates["ContributionMargin%"].loc[df_raw.index],
            "SalesChannel": clean_factor(df_raw["SalesChannel"]),
            "DiscountPct": source_rates["Discount%"].loc[df_raw.index],
            "MakeBuy": clean_factor(df_raw["MakeBuy"]),
            "SalesRegion": clean_factor(df_raw["SalesRegion"]),
            "OrderSize": df_raw["OrderSize"].map(parse_euro_numeric),
        }
    )

    return PreparedTransactions(df_raw, df)


def unassigned_basis(data, target, reason=None):
    source, finance = data.pricing_data()
    basis = prepare_pricing(
        source, finance, pd.Series(dtype=int), sparse.csc_matrix((0, 1)),
        [-1], [-1], target, ["No fitted CART tree"], parse_euro_numeric,
    )
    basis.nodes.loc[0, "IsLeaf"] = False
    if reason:
        basis.inputs["Status"] = reason
    return basis


def run_cart_analysis(
    file_path_or_buffer: Any,
    maxdepth: int | None = None,
    minsplit: int = 200,
    minbucket: int = 100,
    cp: float = 0.01,
    include_ids: bool = False,
    exclude_predictors: list[str] | None = None,
    print_na_diagnostics: bool = True,
    target_variable: str = "DiscountPct",
    preseg_variable: str | None = None,
    preseg_value: str | None = None,
) -> CartAnalysisResult:
    """
    Run CART analysis.

    Python/scikit-learn mapping from the R script:
        rpart(method = "anova")        -> DecisionTreeRegressor
        minsplit                       -> min_samples_split
        minbucket                      -> min_samples_leaf
        maxdepth                       -> max_depth
        cp                             -> ccp_alpha

    Note:
        rpart's cp and scikit-learn's ccp_alpha are both cost-complexity pruning
        parameters, but they are not numerically identical in all situations.
    """

    if target_variable not in TARGET_VARIABLES:
        raise ValueError("Target variable must be one of: " + ", ".join(TARGET_VARIABLES))

    if exclude_predictors is None:
        exclude_predictors = []

    data = (file_path_or_buffer if isinstance(file_path_or_buffer, PreparedTransactions)
            else read_transactions(file_path_or_buffer))
    if preseg_variable is not None and preseg_value is not None:
        matches = clean_factor(data.raw[preseg_variable]).eq(preseg_value)
        data = data.subset(data.raw.index[matches.fillna(False)])
        if data.raw.empty:
            raise ValueError("No transactions match the selected pre-segmentation value.")

    df_raw, df = data.raw, data.model
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[~df[target_variable].isna()].copy()

    na_diag = pd.DataFrame(
        {
            "Variable": [
                "NetSales",
                "FreightContribution",
                "ContributionMarginPct",
                "DiscountPct",
                "OrderSize",
            ],
            "NA_Count": [
                int(df["NetSales"].isna().sum()),
                int(df["FreightContribution"].isna().sum()),
                int(df["ContributionMarginPct"].isna().sum()),
                int(df["DiscountPct"].isna().sum()),
                int(df["OrderSize"].isna().sum()),
            ],
        }
    )

    base_predictors = [
        "Year",
        "Month",
        "NetSales",
        "FreightContribution",
        "SalesChannel",
        "MakeBuy",
        "SalesRegion",
        "OrderSize",
    ]

    if include_ids:
        base_predictors = ["CustomerID", "UPN"] + base_predictors

    predictor_vars = [p for p in base_predictors if p not in exclude_predictors]

    if not predictor_vars:
        raise ValueError("No predictors left after applying exclude_predictors.")

    required_for_prediction = [target_variable] + predictor_vars
    required_for_model = list(dict.fromkeys(
        required_for_prediction + ["NetSales", *TARGET_VARIABLES]
    ))

    model_df = df[required_for_model].dropna(
        axis=0,
        how="any",
        subset=required_for_prediction,
    ).copy()

    if model_df.empty:
        raise NoCompleteTransactions(unassigned_basis(data, target_variable))

    source, finance = data.pricing_data()

    categorical_features = [
        col for col in predictor_vars
        if pd.api.types.is_string_dtype(model_df[col]) or model_df[col].dtype == "object"
    ]
    numeric_features = [col for col in predictor_vars if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", one_hot_encoder(), categorical_features),
            ("num", "passthrough", numeric_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=maxdepth,
        min_samples_split=int(minsplit),
        min_samples_leaf=int(minbucket),
        ccp_alpha=float(cp),
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X = model_df[predictor_vars]
    y = model_df[target_variable]

    pipeline.fit(X, y)

    fitted_model: DecisionTreeRegressor = pipeline.named_steps["model"]
    fitted_preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    feature_names = list(fitted_preprocessor.get_feature_names_out())

    X_encoded = fitted_preprocessor.transform(X)
    leaf_ids = fitted_model.apply(X_encoded)
    model_df["TerminalNode"] = leaf_ids
    # Keep every original column, aligned with the rows actually used by the tree.
    transactions = df_raw.loc[model_df.index].copy()
    transactions.index = pd.Index(model_df.index + 2, name="Excel row")
    decision_path = fitted_model.decision_path(X_encoded).tocsc()
    tree = fitted_model.tree_
    pricing_basis = prepare_pricing(
        source, finance, pd.Series(leaf_ids, index=transactions.index),
        decision_path, tree.children_left, tree.children_right, target_variable,
        tree_node_rules(fitted_model, feature_names, categorical_features), parse_euro_numeric,
    )

    other_target = next(target for target in TARGET_VARIABLES if target != target_variable)
    terminal_summary = (
        model_df
        .groupby("TerminalNode", as_index=False)
        .agg(
            **{
                "Transactions": (target_variable, "size"),
                f"Mean_{target_variable}": (target_variable, "mean"),
                f"Median_{target_variable}": (target_variable, "median"),
                "Total_NetSales": ("NetSales", "sum"),
                f"Avg_{other_target}": (other_target, "mean"),
            }
        )
        .sort_values("TerminalNode")
        .reset_index(drop=True)
    )

    info_text = (
        f"Target variable: {target_variable}\n\n"
        f"Rows used in model: {len(model_df)}\n\n"
        f"Predictors used:\n- " + "\n- ".join(predictor_vars) + "\n\n"
        f"Excluded predictors:\n- " + "\n- ".join(exclude_predictors)
    )

    return CartAnalysisResult(
        model=fitted_model,
        pipeline=pipeline,
        model_df=model_df,
        transactions=transactions,
        decision_path=decision_path,
        predictor_vars=predictor_vars,
        terminal_summary=terminal_summary,
        info_text=info_text,
        na_diag=na_diag,
        feature_names=feature_names,
        categorical_features=categorical_features,
        numeric_features=numeric_features,
        target_variable=target_variable,
        pricing_basis=pricing_basis,
    )


@dataclass
class GroupAnalysis:
    result: CartAnalysisResult | None
    basis: PricingBasis
    status: str


def fit_groups(data, variable, parameters, progress=None):
    """Partition once, retaining even the rows for which a model cannot be built."""
    labels = clean_factor(data.raw[variable]).replace("", pd.NA)
    missing = "(Missing group)"
    while labels.eq(missing).any():
        missing += "*"
    partitions = data.raw.groupby(labels.fillna(missing), sort=True).groups
    groups = {}
    for position, (name, index) in enumerate(partitions.items(), 1):
        if progress:
            progress(position, len(partitions), name)
        subset = data.subset(index)
        result = None
        if name == missing:
            status = MISSING_GROUP
            basis = unassigned_basis(subset, parameters["target_variable"], status)
        else:
            try:
                result = run_cart_analysis(subset, **parameters)
                basis = result.pricing_basis
                status = "Fitted"
            except NoCompleteTransactions as exc:
                basis, status = exc.pricing_basis, str(exc)
            except (ValueError, ArithmeticError, TypeError) as exc:
                if str(exc).startswith("No predictors left"):
                    raise
                status = f"Model failed: {exc}"
                basis = unassigned_basis(subset, parameters["target_variable"], "Model failed")
        groups[name] = GroupAnalysis(result, basis, status)
    return groups


def build_cp_table_approximation(
    X_encoded: np.ndarray,
    y: np.ndarray,
    minsplit: int,
    minbucket: int,
    maxdepth: int | None,
) -> pd.DataFrame:
    """
    Approximate R's rpart cptable using scikit-learn's cost_complexity_pruning_path.

    This is not numerically identical to rpart's cptable, but gives the practical
    Python equivalent: alpha values and the resulting training error by subtree.
    """
    try:
        base_model = DecisionTreeRegressor(
            criterion="squared_error",
            max_depth=maxdepth,
            min_samples_split=int(minsplit),
            min_samples_leaf=int(minbucket),
            random_state=42,
            ccp_alpha=0.0,
        )
        path = base_model.cost_complexity_pruning_path(X_encoded, y)

        rows = []
        root_sse = float(np.sum((y - np.mean(y)) ** 2))
        root_sse = root_sse if root_sse != 0 else np.nan

        for alpha, impurity in zip(path.ccp_alphas, path.impurities):
            pruned = DecisionTreeRegressor(
                criterion="squared_error",
                max_depth=maxdepth,
                min_samples_split=int(minsplit),
                min_samples_leaf=int(minbucket),
                random_state=42,
                ccp_alpha=float(alpha),
            )
            pruned.fit(X_encoded, y)
            pred = pruned.predict(X_encoded)
            sse = float(np.sum((y - pred) ** 2))
            rel_error = sse / root_sse if not np.isnan(root_sse) else np.nan

            rows.append(
                {
                    "ccp_alpha": alpha,
                    "nsplit": int(pruned.tree_.node_count - pruned.tree_.n_leaves),
                    "relative_training_error": rel_error,
                    "total_leaf_impurity": impurity,
                }
            )

        return pd.DataFrame(rows)

    except Exception:
        return pd.DataFrame(
            columns=[
                "ccp_alpha",
                "nsplit",
                "relative_training_error",
                "total_leaf_impurity",
            ]
        )


# ----------------------------
# 3. Tree plotting
# ----------------------------

def build_node_labels(
    result: CartAnalysisResult,
    digits: int = 2,
) -> dict[int, str]:
    """Build node labels similar to the custom labels in the R script."""
    model = result.model
    df = result.model_df
    other_target = next(target for target in TARGET_VARIABLES if target != result.target_variable)
    other_target_label = "CM%" if other_target == "ContributionMarginPct" else "Discount%"

    X = df[result.predictor_vars]
    X_encoded = result.pipeline.named_steps["preprocessor"].transform(X)

    labels: dict[int, str] = {}

    for node_id in range(model.tree_.node_count):
        node_df = df.iloc[result.decision_path[:, node_id].indices]

        if node_df.empty:
            median_target = np.nan
            total_net_sales = np.nan
            avg_other_target = np.nan
        else:
            median_target = node_df[result.target_variable].median()
            total_net_sales = node_df["NetSales"].sum()
            avg_other_target = node_df[other_target].mean()

        predicted_mean = float(model.tree_.value[node_id][0][0])
        transactions = int(model.tree_.n_node_samples[node_id])

        labels[node_id] = (
            f"Predicted mean = {predicted_mean:.{digits}f}%\n"
            f"Median = {'NA' if pd.isna(median_target) else f'{median_target:.{digits}f}'}%\n"
            f"Transactions = {transactions}\n"
            f"NetSales = {format_eu_number(total_net_sales, 0)}\n"
            f"Avg {other_target_label} = {'NA' if pd.isna(avg_other_target) else f'{avg_other_target:.{digits}f}'}%"
        )

    # Score the whole fitted tree, not the root's constant prediction.
    target = df[result.target_variable]
    r_squared = float(model.score(X_encoded, target)) if target.nunique() > 1 else np.nan
    r_squared_label = "NA" if pd.isna(r_squared) else f"{r_squared:.3f}"
    labels[0] = f"R² (training) = {r_squared_label}\n" + labels[0]

    return labels


def get_split_label(
    model: DecisionTreeRegressor,
    feature_names: list[str],
    categorical_features: list[str],
    node_id: int,
) -> tuple[str, str, str]:
    """
    Return parent split label, left branch label, and right branch label.

    scikit-learn tree convention:
        left child:  feature <= threshold
        right child: feature > threshold

    For one-hot categorical features:
        left child:  not category
        right child: category
    """
    feature_index = model.tree_.feature[node_id]
    threshold = model.tree_.threshold[node_id]

    if feature_index == _tree.TREE_UNDEFINED:
        return "", "", ""

    feature_name = feature_names[feature_index]

    # OneHotEncoder names usually look like 'SalesChannel_Direct'.
    categorical_match = None
    for cat_col in categorical_features:
        prefix = f"{cat_col}_"
        if feature_name.startswith(prefix):
            category = feature_name[len(prefix):]
            categorical_match = (cat_col, category)
            break

    if categorical_match and abs(threshold - 0.5) < 1e-9:
        cat_col, category = categorical_match
        split_label = f"{cat_col} = {category}"
        left_label = f"no\nnot {category}"
        right_label = f"yes\n{category}"
        return split_label, left_label, right_label

    clean_threshold = format_eu_number(threshold, 2)
    split_label = f"{feature_name} <= {clean_threshold}"
    left_label = f"yes\n<= {clean_threshold}"
    right_label = f"no\n> {clean_threshold}"

    return split_label, left_label, right_label


def tree_node_rules(model, feature_names, categorical_features):
    tree = model.tree_
    rules = ["All transactions"] * tree.node_count
    for node, (left, right) in enumerate(zip(tree.children_left, tree.children_right)):
        if left < 0:
            continue
        split, left_label, _ = get_split_label(model, feature_names, categorical_features, node)
        if left_label.startswith("no"):
            conditions = (f"NOT ({split})", split)
        else:
            conditions = (split, split.replace(" <= ", " > ", 1))
        for child, condition in zip((left, right), conditions):
            rules[child] = condition if node == 0 else f"{rules[node]} AND {condition}"
    return rules


def compute_tree_positions(
    model: DecisionTreeRegressor,
    leaf_gap: float = 4.8,
    level_gap: float = 2.4,
) -> dict[int, tuple[float, float]]:
    """Compute x/y positions for a binary tree with more readable spacing."""
    tree = model.tree_
    positions: dict[int, tuple[float, float]] = {}
    leaf_counter = 0

    def assign(node_id: int, depth: int) -> float:
        nonlocal leaf_counter

        left = tree.children_left[node_id]
        right = tree.children_right[node_id]

        if left == _tree.TREE_LEAF and right == _tree.TREE_LEAF:
            x = float(leaf_counter) * leaf_gap
            leaf_counter += 1
        else:
            left_x = assign(left, depth + 1)
            right_x = assign(right, depth + 1)
            x = (left_x + right_x) / 2.0

        y = -float(depth) * level_gap
        positions[node_id] = (x, y)
        return x

    assign(0, 0)

    if leaf_counter <= 1:
        # Avoid too much empty white space for a single-node tree.
        positions = {node: (0.0, y) for node, (_, y) in positions.items()}

    return positions


def plot_custom_tree(result: CartAnalysisResult, pricing_nodes=None) -> plt.Figure:
    """Plot metric cards with colored top rules and orthogonal connectors."""
    model = result.model
    tree = model.tree_
    labels = result.node_labels.copy()
    if pricing_nodes is not None:
        for node, stats in pricing_nodes.iterrows():
            if stats["IsLeaf"]:
                labels[node] += (
                    f'\nTarget {stats["SelectedPercentile"]} = {pricing_percent(stats["TargetValue"])}'
                    f'\nAffected txns = {stats["AffectedTransactions"]:,}'
                )
            labels[node] += (
                f'\nPricing impact = {pricing_euros(stats["PricingImpactEUR"])}'
                f'\nImpact % = {pricing_percent(stats["PricingImpactPercentage"])}'
            )
    positions = compute_tree_positions(model, leaf_gap=4.8, level_gap=1.0)
    depths = {node: int(-y) for node, (_, y) in positions.items()}
    card_width = 4.2
    padding = 0.23
    row_height = 0.28
    background = "#ffffff"
    # Use a common scale across all levels, including the root.
    scale = matplotlib.colors.LinearSegmentedColormap.from_list(
        "opportunity", ["#32AAFF", "#3066E3", "#D645CC"]
    )
    rates = pricing_nodes["PricingImpactPercentage"].dropna() if pricing_nodes is not None else pd.Series(dtype=float)
    peak = rates.max() if not rates.empty else 0
    headers = {0: "Node 0 · All transactions"}
    split_labels: dict[int, str] = {}

    for node_id in sorted(positions, key=lambda node: (depths[node], positions[node][0])):
        left, right = tree.children_left[node_id], tree.children_right[node_id]
        if left == _tree.TREE_LEAF:
            continue
        split_label, left_label, right_label = get_split_label(
            model, result.feature_names, result.categorical_features, node_id
        )
        split_labels[node_id] = textwrap.fill(split_label, width=36)
        for child_id, branch_label in ((left, left_label), (right, right_label)):
            header = f"Node {child_id} · {branch_label}"
            headers[child_id] = "\n".join(textwrap.fill(line, width=34) for line in header.splitlines())

    metric_rows = {
        node: [line.split(" = ", 1) for line in label.splitlines()]
        for node, label in labels.items()
    }
    header_heights = {
        node: len(header.splitlines()) * row_height + 0.16 if header else 0.0
        for node, header in headers.items()
    }
    card_heights = {
        node: 2 * padding + header_heights[node] + len(rows) * row_height
        for node, rows in metric_rows.items()
    }
    # Reserve room for wrapped conditions and captions at every depth.
    level_tops = {0: 0.0}
    for depth in range(max(depths.values())):
        level_nodes = [node for node in positions if depths[node] == depth]
        occupied_height = max(
            card_heights[node] + len(split_labels.get(node, "").splitlines()) * 0.24
            for node in level_nodes
        )
        level_tops[depth + 1] = level_tops[depth] - occupied_height - 0.65
    positions = {
        node: (x, level_tops[depths[node]]) for node, (x, _) in positions.items()
    }

    xs = [x for x, _ in positions.values()]
    x_center = (min(xs) + max(xs)) / 2
    x_span = max(8.0, max(xs) - min(xs) + card_width + 0.9)
    y_min = min(y - card_heights[node] for node, (_, y) in positions.items()) - 0.45
    y_max = 0.95
    y_span = max(4.5, y_max - y_min)
    # Scale text and strokes with the canvas so wide SVGs remain well spaced.
    inches_per_unit = min(0.65, 80 / x_span)
    style_scale = inches_per_unit / 0.65
    fig = plt.figure(
        figsize=(x_span * inches_per_unit, y_span * inches_per_unit),
        dpi=120,
        facecolor=background,
    )
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(x_center - x_span / 2, x_center + x_span / 2)
    ax.set_ylim(y_max - y_span, y_max)
    ax.axis("off")
    ax.text(
        x_center, 0.62, f"{TARGET_NAMES[result.target_variable]} (%)",
        ha="center", va="center", fontsize=12 * style_scale, color="#424957",
    )

    # Shared horizontal branches connect the card boundaries without arrowheads.
    for node_id in range(tree.node_count):
        left = tree.children_left[node_id]
        right = tree.children_right[node_id]
        if left == _tree.TREE_LEAF:
            continue
        x0, y0 = positions[node_id]
        xl, child_top = positions[left]
        xr, _ = positions[right]
        bottom = y0 - card_heights[node_id]
        branch_y = child_top + 0.20
        line_style = dict(
            color="#dcdfe6", linewidth=0.8 * style_scale,
            solid_capstyle="butt", solid_joinstyle="miter", zorder=1,
        )
        ax.plot([x0, x0], [bottom, branch_y], **line_style)
        ax.plot([xl, xl, xr, xr], [child_top, branch_y, branch_y, child_top], **line_style)
        ax.text(
            x0, bottom - 0.13, split_labels[node_id],
            ha="center", va="top", fontsize=8.5 * style_scale,
            color="#30518C", linespacing=1.2, zorder=3,
            bbox=dict(boxstyle="square,pad=0.12", facecolor=background, edgecolor="none"),
        )

    # Square white cards, a slim color rule, and aligned label/value columns.
    for node_id in range(tree.node_count):
        x, top = positions[node_id]
        left_edge = x - card_width / 2
        height = card_heights[node_id]
        accent = scale(rates[node_id] / peak if peak > 0 else 0.0) if node_id in rates else "#B9C6DA"
        ax.add_patch(Rectangle(
            (left_edge, top - height), card_width, height,
            linewidth=0.6 * style_scale, facecolor="white", edgecolor="#e6e8ee", zorder=2,
        ))
        ax.add_patch(Rectangle(
            (left_edge, top - 0.085), card_width, 0.085,
            linewidth=0, facecolor=accent, zorder=3,
        ))
        if headers[node_id]:
            ax.text(
                left_edge + padding, top - padding, headers[node_id],
                ha="left", va="top", fontsize=9.5 * style_scale,
                color="#343c4b", linespacing=1.35, zorder=4,
            )
        row_y = top - padding - header_heights[node_id] - row_height / 2
        for name, value in metric_rows[node_id]:
            ax.text(
                left_edge + padding, row_y, f"{name} =",
                ha="left", va="center", fontsize=9 * style_scale, color="#526886", zorder=4,
            )
            ax.text(
                left_edge + card_width - padding, row_y, value,
                ha="right", va="center", fontsize=9 * style_scale, color="#394252", zorder=4,
            )
            row_y -= row_height

        # A transparent SVG hit area covers the entire card, including its text.
        ax.add_patch(Rectangle(
            (left_edge, top - height), card_width, height,
            facecolor="none", edgecolor="none", zorder=10,
            gid=f"node-hitbox-{node_id}",
        ))

    return fig


def tree_svg_bytes(fig: plt.Figure) -> bytes:
    """Render a tree that can be reused during table interactions."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    return buffer.getvalue()


tree_viewer = components.component(
    "micro_segmentation_tree",
    html=Path(__file__).with_name("tree_viewer.html").read_text(encoding="utf-8"),
    css=Path(__file__).with_name("tree_viewer.css").read_text(encoding="utf-8"),
    js=Path(__file__).with_name("tree_viewer.js").read_text(encoding="utf-8"),
)


def show_scrollable_figure(
    tree_svg: bytes, result: CartAnalysisResult, key: str, nodes: pd.DataFrame,
) -> int:
    """Keep the viewport and node selection across transaction filter changes."""
    instructions, download = st.columns([3, 1], vertical_alignment="center")
    instructions.caption("Select a node to update the transactions below. Zoom in and drag to explore the tree.")
    download.download_button(
        "Download tree", data=tree_svg, file_name="micro-segmentation-tree.svg",
        mime="image/svg+xml", on_click="ignore", icon=":material/download:", width="stretch",
        help="Save the entire tree as a scalable SVG image.",
    )
    selected_node = st.session_state.get(key, {}).get("selected_node", 0)
    peak = nodes["PricingImpactPercentage"].max()
    selection = tree_viewer(
        key=key,
        data={
            "svg": tree_svg.decode("utf-8"),
            "selected_node": selected_node,
            "counts": result.model.tree_.n_node_samples.tolist(),
            "tooltips": pricing_tooltips(nodes),
            "peak": pricing_percent(peak),
            "hasRange": bool(pd.notna(peak) and peak > 0),
            "summaries": [
                f'{format_eu_number(row.Transactions)} transactions  ·  '
                f'{pricing_euros(row.CurrentNetSales)} eligible net sales  ·  '
                f'{pricing_euros(row.PricingImpactEUR)} opportunity  ·  '
                f'{pricing_percent(row.PricingImpactPercentage)} uplift'
                for row in nodes.itertuples()
            ],
        },
        default={"selected_node": 0},
        on_selected_node_change=lambda: None,
        height=600,
        width="stretch",
    )
    node_id = selection.selected_node
    return node_id if type(node_id) is int and 0 <= node_id < result.model.tree_.node_count else 0


def get_node_transactions(result: CartAnalysisResult, node_id: int) -> pd.DataFrame:
    """Return original rows passing through a node, including internal nodes."""
    if not 0 <= node_id < result.model.tree_.node_count:
        raise ValueError("Unknown tree node.")
    return result.transactions.iloc[result.decision_path[:, node_id].indices]


def search_transactions(transactions: pd.DataFrame, query: str) -> pd.DataFrame:
    """Case-insensitive, literal substring search across all original columns."""
    query = query.strip()
    if not query:
        return transactions
    matches = pd.Series(False, index=transactions.index)
    for column in transactions:
        matches |= transactions[column].astype("string").str.contains(
            query, case=False, regex=False, na=False,
        )
    return transactions.loc[matches]


def pricing_percent(value):
    return "N/A" if pd.isna(value) else f"{100 * value:,.1f}%".replace(",", "X").replace(".", ",").replace("X", ".")


def pricing_euros(value, digits=2):
    if pd.isna(value):
        return "N/A"
    for divisor, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= divisor:
            return f"€{format_eu_number(value / divisor, digits)}{suffix}"
    return f"€{format_eu_number(value, digits)}"


def pricing_tooltips(nodes):
    tooltips = []
    for node, row in nodes.iterrows():
        target_type = "Leaf target" if row["IsLeaf"] else "Descriptive node percentile"
        lines = [
            f'Node {node} · Depth {row["Depth"]}'
            + (f' · Parent {row["ParentNodeID"]}' if pd.notna(row["ParentNodeID"]) else ""),
            f'{row["Transactions"]:,} transactions · {row["UniqueCustomers"]:,} customers',
            f'Net sales {pricing_euros(row["TotalNetSales"])} · Gross sales {pricing_euros(row["TotalGrossSales"])}',
            f'Contribution margin {pricing_euros(row["TotalContributionMargin"])}',
            f'Mean {pricing_percent(row["Mean"])} · Median {pricing_percent(row["Median"])} · '
            f'Standard deviation {pricing_percent(row["StdDev"])}',
            f'Weighted current {pricing_percent(row["CurrentWeightedTarget"])} · '
            f'Proposed {pricing_percent(row["ProposedWeightedTarget"])}',
            f'{target_type} {row["SelectedPercentile"]} {pricing_percent(row["TargetValue"])}',
            " · ".join(f'P{p} {pricing_percent(row[f"P{p}"])}' for p in PERCENTILES),
            f'Leaf-based pricing impact {pricing_euros(row["PricingImpactEUR"])} '
            f'({pricing_percent(row["PricingImpactPercentage"])})',
            f'Affected transactions {row["AffectedTransactions"]:,} · Excluded {row["ExcludedTransactions"]:,}',
        ]
        tooltips.append("\n".join(lines))
    return tooltips


def show_pricing_kpis(report, basis=None):
    kpis = report.kpis
    customers = ""
    if basis is not None and basis.inputs["Customer"].notna().any():
        customers = f' · {format_eu_number(kpis["AffectedCustomers"])} customers'
    metrics = [
        ("Current net sales", pricing_euros(kpis["CurrentNetSales"], 1),
         f'Proposed {pricing_euros(kpis["ProposedNetSales"], 1)}'),
        ("Pricing opportunity", pricing_euros(kpis["PricingImpactEUR"], 1),
         f'{format_eu_number(kpis["AffectedTransactions"])} transactions{customers}'),
        ("Sales uplift", pricing_percent(kpis["PricingImpactPercentage"]),
         f'{pricing_percent(kpis["AffectedTransactionsPercentage"])} of transactions affected'),
    ]
    if pd.notna(kpis["CurrentCMPercentage"]):
        metrics.append((
            "Margin improvement", f'{format_eu_number(kpis["MarginImprovementPP"], 1)} pp',
            f'{pricing_percent(kpis["CurrentCMPercentage"])} → {pricing_percent(kpis["ProposedCMPercentage"])}'
            f' · {pricing_euros(kpis["IncrementalContributionMarginEUR"], 1)} gain',
        ))
    if basis is None:
        metrics.append((
            "Affected customers", format_eu_number(kpis["AffectedCustomers"]),
            f'Of {format_eu_number(kpis["UniqueCustomers"])} identified customers',
        ))
    cards = "".join(
        f'<div><span>{label}</span><strong>{value}</strong><small>{detail}</small></div>'
        for label, value, detail in metrics
    )
    st.html(f'<section class="pricing-metrics" aria-label="Pricing results">{cards}</section>')
    if kpis["ExcludedTransactions"]:
        st.warning(
            f'{format_eu_number(kpis["ExcludedTransactions"])} transactions excluded from pricing '
            f'({pricing_euros(kpis["ExcludedNetSales"])} in known net sales). '
            'See CalculationStatus in the transaction table for reasons.'
        )


SEGMENT_COLUMNS = {
    "SegmentRules": "Segment description / decision rules",
    "Transactions": "Transactions", "UniqueCustomers": "Unique customers",
    "CurrentNetSales": "Current net sales", "CurrentWeightedTarget": "Current weighted target",
    "StdDev": "Standard deviation", "SelectedPercentile": "Target percentile",
    "TargetValue": "Target value", "ProposedWeightedTarget": "Proposed weighted target",
    "ProposedNetSales": "Proposed net sales", "PricingImpactEUR": "Pricing impact EUR",
    "PricingImpactPercentage": "Pricing impact %", "AffectedTransactions": "Affected transactions",
    "AffectedTransactionsPercentage": "Affected transactions %", "AffectedCustomers": "Affected customers",
    "ShareOfOpportunity": "Share of total pricing opportunity %",
}


def pricing_table_style(data, highlight=False):
    belgian = lambda value, digits: f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    formats = {
        column: pricing_percent
        for column in data.columns if column in RATE_COLUMNS
    }
    for column in data:
        if column in {"CurrentNetSales", "ProposedNetSales"} or column.endswith(("EUR", "UnitPrice")):
            formats[column] = lambda value: f"€{belgian(value, 0)}"
        elif column.endswith("PP"):
            formats[column] = lambda value: belgian(value, 0)
        elif column.startswith(("Mean_", "Median_", "Avg_")):
            formats[column] = lambda value: f"{belgian(value, 1)}%"
    style = data.style.format(formats, na_rep="—")
    if highlight:
        colors = pd.DataFrame("", index=data.index, columns=data.columns)
        colors.loc[data["PricingOpportunityFlag"], :] = "background-color: #E1FAF1; color: #185545"
        style.apply(lambda _: colors, axis=None)
    return style


def show_node_transactions(result, basis, report, node_id: int, analysis_id: int) -> pd.DataFrame:
    transactions = report.transactions
    if node_id != 0:
        transactions = transactions.iloc[basis.node_rows[node_id]].assign(CART_Node_ID=node_id)
    node = report.nodes.loc[node_id]
    title = f"Node {node_id}" if result is not None else "Unassigned"
    path = "All transactions"
    if node_id:
        path += "  ›  " + node["SegmentRules"].replace(" AND ", "  ›  ")
    st.html(
        '<section class="node-summary" id="node-transactions" aria-live="polite">'
        f'<div><strong>{title}</strong> · {format_eu_number(len(transactions))} transactions'
        f'<small>{escape(path)}</small></div>'
        f'<div><strong>{pricing_euros(node["PricingImpactEUR"])}</strong> opportunity'
        f'<small>{pricing_percent(node["PricingImpactPercentage"])} of eligible net sales</small></div></section>'
    )
    if node_id == 0 and transactions["CART_Segment_ID"].isna().any():
        st.caption("Includes unassigned rows so you can review their exclusion reasons.")

    has_customer = basis.inputs["Customer"].notna().any()
    filters = st.columns([2, 1, 1] if has_customer else [2, 1])
    query = filters[0].text_input(
        "Search transactions", key="transaction_search", placeholder="Customer, product or region",
        help="Search all source columns in this node. Matches are case-insensitive.",
    )
    segments = sorted(transactions["CART_Segment_ID"].dropna().unique())
    segment = filters[1].selectbox(
        "Segment", [None, *segments], format_func=lambda value: "All" if value is None else str(value),
        key=f"transaction_segment_{analysis_id}_{node_id}",
    )
    customer = filters[2].text_input("Customer", placeholder="All customers",
                                     key="transaction_customer") if has_customer else ""
    opportunity_only = st.checkbox("Show only pricing opportunities", key="transaction_opportunity_only")
    if segment is not None:
        transactions = transactions.loc[transactions["CART_Segment_ID"].eq(segment)]
    if customer.strip():
        names = basis.inputs.loc[transactions.index, "Customer"]
        transactions = transactions.loc[names.str.contains(customer.strip(), case=False, regex=False, na=False)]
    if opportunity_only:
        transactions = transactions.loc[transactions["PricingOpportunityFlag"]]
    search_rows = search_transactions(basis.source.loc[transactions.index], query)
    filtered = transactions.loc[search_rows.index].sort_values("PricingImpactEUR", ascending=False, kind="stable")
    if len(filtered) != len(transactions):
        filtered_kpis = calculate_pricing_kpis(basis, filtered)
        st.caption(
            f'Pricing opportunity for these transactions: {pricing_euros(filtered_kpis["PricingImpactEUR"])} '
            f'({pricing_percent(filtered_kpis["PricingImpactPercentage"])} of eligible net sales).'
        )
    toolbar = st.columns([1.5, 1, 1.4, 1], vertical_alignment="bottom")
    page_size = toolbar[0].selectbox("Rows per page", [25, 50, 100, 250], index=1, key="transaction_page_size")
    page_context = (analysis_id, node_id, query, page_size, segment, customer, opportunity_only,
                    report.nodes.loc[0, "SelectedPercentile"])
    if st.session_state.get("transaction_page_context") != page_context:
        st.session_state.transaction_page = 1
        st.session_state.transaction_page_context = page_context

    if filtered.empty:
        st.info("No transactions match your search in this node.")
        return filtered

    page_count = math.ceil(len(filtered) / page_size)

    def move_page(step: int) -> None:
        st.session_state.transaction_page += step

    with toolbar[1]:
        st.button("Previous", key="transaction_previous", width="stretch",
                  disabled=st.session_state.transaction_page <= 1,
                  on_click=move_page, args=(-1,))
    with toolbar[2]:
        page = int(st.number_input("Page", min_value=1, max_value=page_count,
                                   step=1, key="transaction_page"))
    with toolbar[3]:
        st.button("Next", key="transaction_next", width="stretch",
                  disabled=page >= page_count, on_click=move_page, args=(1,))
    start = (page - 1) * page_size
    stop = min(start + page_size, len(filtered))
    st.caption(
        f"Showing {format_eu_number(start + 1)}–{format_eu_number(stop)} of {format_eu_number(len(filtered))} "
        f"transactions · Page {page} of {page_count} · Excel row refers to the source sheet."
    )
    st.dataframe(
        pricing_table_style(filtered.iloc[start:stop], highlight=True), width="stretch", height=420,
        column_config={"_index": st.column_config.NumberColumn("Excel row", format="%d")},
    )
    return filtered


# ----------------------------
# 4. Streamlit UI
# ----------------------------

def template_workbook() -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(columns=REQUIRED_COLUMNS).to_excel(writer, sheet_name="Transactions", index=False)
        sheet = writer.sheets["Transactions"]
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            sheet.column_dimensions[cell.column_letter].width = max(16, len(cell.value) + 5)
    return output.getvalue()


def show_start(valid_upload):
    if valid_upload:
        st.subheader("Ready to analyse")
        st.write("Review the settings in the sidebar, then select **Run analysis**.")
    else:
        st.subheader("Find pricing opportunities by segment")
        st.write("Upload an Excel workbook to explore discounts or contribution margins across your transactions.")
        st.html("""
        <section class="setup-steps">
          <div><b>01</b><strong>Upload transactions</strong>Choose an .xlsx file in the sidebar. The first worksheet should contain one row per transaction.</div>
          <div><b>02</b><strong>Set the target</strong>Choose discount or contribution margin. Adjust the tree settings or start with the defaults.</div>
          <div><b>03</b><strong>Explore the results</strong>Run the analysis and select a node to see its transactions. Compare benchmarks in Overview.</div>
        </section>""")
    with st.expander("Workbook requirements", expanded=False):
        st.write("Use these column names in the first row of the first worksheet.")
        st.markdown("  ·  ".join(f"`{name}`" for name in REQUIRED_COLUMNS))
        st.write("Optional columns starting with `[Pre]` let you analyse a single group or run a separate tree for every group.")
    st.download_button(
        "Download Excel template", data=template_workbook, file_name="transactions-template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore", icon=":material/download:",
    )


def upload_transactions():
    st.subheader("Data source")
    uploaded = st.file_uploader(
        "Upload Excel file", type=["xlsx"], label_visibility="collapsed",
        help="Upload an Excel workbook to analyze its first worksheet.",
    )
    contents = uploaded.getvalue() if uploaded is not None else None
    if contents != st.session_state.get("cart_upload"):
        for key in ("cart_analysis", "cart_pricing_basis", "cart_pricing_view", "cart_preseg_selection",
                    "cart_run_parameters", "cart_prepared", "preseg_variable", "preseg_value",
                    "cart_groups", "cart_portfolio", "cart_group_svg"):
            st.session_state.pop(key, None)
        st.session_state.cart_upload = contents
    if contents is None:
        return None
    try:
        if "cart_prepared" not in st.session_state:
            st.session_state.cart_prepared = read_transactions(io.BytesIO(contents))
    except Exception as exc:
        st.error(f"Cannot read the first worksheet. {exc}")
        return None
    raw = st.session_state.cart_prepared.raw
    if raw.empty:
        st.warning("The first worksheet has headers but no transactions.")
        return None
    st.html(f'<div class="file-status">✓ &nbsp; {format_eu_number(len(raw))} transactions loaded</div>')
    return raw


def model_settings():
    st.subheader("Model settings")
    target = st.selectbox(
        "Target variable", TARGET_VARIABLES, format_func=lambda name: TARGET_NAMES[name] + " (%)",
        help="Both target variables are always excluded from predictors.",
    )
    maxdepth = None
    if st.checkbox("Limit tree depth", help="Limit the number of splits from the root to each terminal node."):
        maxdepth = st.number_input("Max depth", value=4, min_value=1, step=1)
    minsplit = st.number_input(
        "Min split", value=200, min_value=2, step=1,
        help="Minimum number of transactions in a node before a split can be considered.",
    )
    minbucket = st.number_input(
        "Min bucket", value=100, min_value=1, step=1,
        help="Minimum number of transactions in each terminal node (segment).",
    )
    cp = st.number_input(
        "Complexity parameter", value=0.01, min_value=0.0, step=0.001, format="%.4f",
        help="Higher ccp_alpha values prune more branches. Zero disables pruning. The scale differs from R rpart’s cp.",
    )
    include_ids = st.checkbox(
        "Include identifiers as predictors",
        help="Allow CustomerID and UPN in splits. This may increase model size and processing time.",
    )
    exclude_predictors = st.multiselect(
        "Exclude predictors", [c for c in REQUIRED_COLUMNS if c not in SOURCE_RATES],
        help="Excluded predictors are still available in the transaction table.",
    )
    show_diagnostics = st.checkbox(
        "Show missing value diagnostics", value=True,
        help="Display missing-value counts under Model details. This does not change the fitted model.",
    )
    run = st.button("Run analysis", key="run_analysis", type="primary", width="stretch", icon=":material/play_arrow:")
    return run, dict(
        target_variable=target, maxdepth=maxdepth, minsplit=minsplit, minbucket=minbucket, cp=cp,
        include_ids=include_ids, exclude_predictors=exclude_predictors,
    ), show_diagnostics


def analysis_controls(raw):
    variables = [c for c in raw if c.startswith("[Pre]") and raw[c].notna().any()]
    variable = value = None
    with st.container(key="analysis-controls"):
        if variables:
            group, choice, benchmark = st.columns(3)
            variable = group.selectbox(
                "Pre-segmentation", variables, key="preseg_variable",
                format_func=lambda name: re.sub(r"^\[Pre\]\s*", "", name),
                help="Select All Groups to fit a separate tree for every value in this column.",
            )
            values = sorted(clean_factor(raw[variable]).replace("", pd.NA).dropna().unique().tolist())
            all_groups = "All Groups"
            while all_groups in values:
                all_groups += " (combined)"
            options = [all_groups, *values]
            if st.session_state.get("preseg_value") not in options:
                st.session_state.pop("preseg_value", None)
            selected = choice.selectbox("Group", options, index=1 if values else 0, key="preseg_value")
            value = None if selected == all_groups else selected
        else:
            benchmark = st.container(width=240)
        percentile = benchmark.selectbox(
            "Target percentile", PERCENTILES, index=4, format_func=lambda p: f"P{p}",
            key="pricing_percentile",
            help="A benchmark within each terminal node. Changing it updates pricing without refitting the tree.",
        )
    return variable, value, percentile


def render_tree(result, report):
    fig = plot_custom_tree(result, report.nodes)
    try:
        return tree_svg_bytes(fig)
    finally:
        plt.close(fig)


def tree_archive(portfolio):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for i, (name, group) in enumerate(portfolio.groups.items(), 1):
            if group.result is not None:
                # A position prefix keeps filenames unique after sanitising and truncating.
                label = re.sub(r"[^\w .-]", "_", name)[:80].strip(" .") or "Group"
                archive.writestr(f"{i:04d}-{label}-P{portfolio.percentile}.svg",
                                 render_tree(group.result, portfolio.reports[name]))
    return output.getvalue()


def show_rankings(summary):
    if summary.empty:
        st.info("No results match the selected filters.")
        return
    columns = [
        "CustomerID", "Group", "SegmentID", "CurrentNetSales", "PricingImpactEUR",
        "PricingImpactPercentage", "ProposedNetSales", "ShareOfOpportunity", "Status",
        "AffectedTransactions", "EligibleTransactions", "Transactions", "ExcludedTransactions",
        "AffectedCustomers", "UniqueCustomers", "Groups", "Segments", "CurrentWeightedDiscount",
        "ProposedWeightedDiscount", "CurrentCMPercentage", "ProposedCMPercentage",
        "MarginImprovementPP", "IncrementalContributionMarginEUR",
    ]
    table = summary.reset_index()
    labels = {
        "CustomerID": "Customer ID", "SegmentID": "Segment ID", "PricingImpactEUR": "Opportunity",
        "PricingImpactPercentage": "Uplift", "ShareOfOpportunity": "Portfolio share",
        "CurrentCMPercentage": "Current CM", "ProposedCMPercentage": "Proposed CM",
        "MarginImprovementPP": "Margin gain (pp)", "IncrementalContributionMarginEUR": "Margin gain",
    }
    config = {}
    for field in columns:
        label = labels.get(field, re.sub(r"(?<!^)([A-Z])", r" \1", field).capitalize())
        if field in RATE_COLUMNS:
            config[field] = st.column_config.NumberColumn(label, format="percent")
        elif field.endswith(("EUR", "Sales")):
            config[field] = st.column_config.NumberColumn(label, format="euro")
        elif field.endswith("PP"):
            config[field] = st.column_config.NumberColumn(label, format="%.1f")
        else:
            config[field] = label
    st.caption(
        f'{format_eu_number(len(table))} results · {pricing_euros(table["PricingImpactEUR"].sum(), 1)} opportunity '
        '· Select a column heading to sort.'
    )
    st.dataframe(table[[c for c in columns if c in table]], hide_index=True, column_config=config, width="stretch")


def show_customer_analysis(portfolio, batch):
    views = ["Customers", "By group", "By segment"] if batch else ["Customers", "By segment"]
    left, middle, right = st.columns([1, 1.4, 1], vertical_alignment="bottom")
    view = left.selectbox("Breakdown", views, key="customer_view")
    query = middle.text_input("Search customer ID", placeholder="All customers", key="customer_query").strip()
    opportunities = right.checkbox("Opportunities only", key="customer_opportunities")
    if view == "Customers":
        summary = portfolio.customers
    else:
        summary = portfolio.customer_groups if view == "By group" else portfolio.customer_segments
        if batch:
            selected = st.multiselect("Filter groups", list(portfolio.groups), key="customer_group_filter")
            if selected:
                summary = summary.loc[summary["Group"].isin(selected)]
        else:
            summary = summary.drop(columns="Group")
    if query:
        summary = summary.loc[summary.index.str.contains(query, case=False, regex=False)]
    if opportunities:
        summary = summary.loc[summary["PricingImpactEUR"].gt(0)]
    show_rankings(summary)
    if portfolio.rows["CustomerID"].isna().any():
        st.caption(f"{portfolio.unknown} includes rows without a customer ID. These rows do not count as unique customers.")
    st.caption("Sales and rates use eligible transactions. Download the Excel report for the full customer breakdown.")


def show_model_details(result, diagnostics):
    if result is None:
        st.info("A fitted tree is required for model details. Check the transaction exclusion reasons.")
        return
    st.subheader("Complexity parameter table")
    st.dataframe(result.cp_table, width="stretch")
    st.subheader("Model info")
    st.text(result.info_text)
    if diagnostics:
        st.subheader("Missing values")
        st.dataframe(result.na_diag, width="stretch")
    st.caption(
        "Note: This Python version uses scikit-learn. Categorical predictors are one-hot encoded, "
        "so split structure can differ slightly from R rpart, which handles categorical predictors directly."
    )


def show_group_tree(portfolio, analysis_id, diagnostics):
    names = list(portfolio.groups)
    name = st.selectbox("View group", names, index=None, key=f"drill_group_{analysis_id}",
                        placeholder="Choose a group to view its decision tree")
    if name is None:
        return
    group = portfolio.groups[name]
    report = portfolio.reports[name]
    tree_id = f"{analysis_id}_{names.index(name)}"
    if st.session_state.get("cart_drill_id") != tree_id:
        st.session_state.cart_drill_id = tree_id
        for key in ("transaction_search", "transaction_customer", "transaction_opportunity_only"):
            st.session_state.pop(key, None)
    show_pricing_kpis(report, group.basis)
    node_id = 0
    if group.result is not None:
        cached = st.session_state.get("cart_group_svg")
        if cached is None or cached[:2] != (name, portfolio.percentile):
            cached = name, portfolio.percentile, render_tree(group.result, report)
            st.session_state.cart_group_svg = cached
        node_id = show_scrollable_figure(cached[2], group.result, f"tree_viewer_{tree_id}", report.nodes)
    else:
        st.info(group.status)
    show_node_transactions(group.result, group.basis, report, node_id, tree_id)
    if group.result is not None:
        with st.expander("Terminal node summary"):
            segments = report.segments[list(SEGMENT_COLUMNS)].rename(index=str)
            st.dataframe(pricing_table_style(segments), width="stretch", column_config=SEGMENT_COLUMNS)
        with st.expander("Model details"):
            show_model_details(group.result, diagnostics)


def show_portfolio(portfolio, export, variable, parameters, analysis_id, diagnostics):
    percentile = portfolio.percentile
    fitted = sum(group.result is not None for group in portfolio.groups.values())
    with export.container(horizontal=True, horizontal_alignment="right"):
        st.download_button(
            "Portfolio (Excel)", data=partial(portfolio.workbook, variable, parameters),
            file_name=f"pricing-portfolio-P{percentile}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            on_click="ignore", icon=":material/download:",
            help="All groups, customers, segments and transactions, independent of dashboard filters.",
        )
        st.download_button(
            "Trees (ZIP)", data=partial(tree_archive, portfolio), disabled=not fitted,
            file_name=f"decision-trees-P{percentile}.zip", mime="application/zip",
            on_click="ignore", icon=":material/download:", help="One SVG file per fitted group.",
        )
    show_pricing_kpis(portfolio)
    st.caption(f'{format_eu_number(fitted)} fitted trees · {format_eu_number(portfolio.kpis["EligibleTransactions"])} '
               f'eligible transactions · {TARGET_NAMES[portfolio.target]} benchmark P{percentile} in each terminal segment')
    if fitted < len(portfolio.groups):
        st.warning("Some groups have no fitted tree. See Group analysis for their status and Diagnostics in Excel for details.")
    overview, groups, customers, tree = st.tabs(
        ["Portfolio overview", "Group analysis", "Customer analysis", "Decision tree"], key="results",
    )
    with overview:
        if portfolio.total > 0:
            show_portfolio_charts(portfolio)
        else:
            st.info("No positive pricing opportunity at the selected percentile.")
        st.caption("Each group has its own tree. Customer counts are distinct across the portfolio. "
                   "Uplift equals total opportunity divided by eligible net sales.")
    with groups:
        query = st.text_input("Search groups", key="group_query", placeholder="All groups").strip()
        summary = portfolio.by_group
        if query:
            summary = summary.loc[summary.index.str.contains(query, case=False, regex=False)]
        show_rankings(summary)
    with customers:
        show_customer_analysis(portfolio, batch=True)
    with tree:
        show_group_tree(portfolio, analysis_id, diagnostics)


def main() -> None:
    st.set_page_config(page_title="Micro-segmentation", layout="wide")
    st.html(Path(__file__).with_name("dashboard.css"))
    header, export = st.columns([3, 2], vertical_alignment="center")
    header.html('<h1 class="page-title">Micro-segmentation</h1>')
    with st.sidebar:
        raw = upload_transactions()
        if raw is not None:
            run, draft, diagnostics = model_settings()

    if raw is None:
        show_start(False)
        return
    variable, value, percentile = analysis_controls(raw)
    selection = (variable, value)
    batch = variable is not None and value is None
    applied = st.session_state.get("cart_run_parameters")
    # Refresh the old SVG when an open session switches to the new dashboard.
    if applied and "print_na_diagnostics" in applied:
        applied.pop("print_na_diagnostics")
        st.session_state.pop("cart_pricing_view", None)
        st.session_state.cart_pricing_basis = PricingBasis(**{
            name: getattr(st.session_state.cart_pricing_basis, name)
            for name in PricingBasis.__annotations__
        })
    group_changed = applied is not None and selection != st.session_state.get("cart_preseg_selection")
    if not run and (applied is None or (batch and group_changed)):
        if batch:
            st.info("All Groups fits an independent tree for each group. Rows without a group are reported as exclusions.")
        show_start(True)
        return

    try:
        if run or group_changed:
            parameters = draft if run else applied
            data = st.session_state.cart_prepared
            groups = result = basis = None
            if batch:
                progress = st.progress(0, text="Preparing groups…")

                def update_progress(position, count, name):
                    fraction = (position - 1) / count
                    progress.progress(fraction, text=f"Processing group {position} of {count} · {name} · {fraction:.0%}")

                try:
                    groups = fit_groups(data, variable, parameters, update_progress)
                finally:
                    progress.empty()
            else:
                try:
                    with st.spinner("Building the decision tree…"):
                        result = run_cart_analysis(
                            data, **parameters, preseg_variable=variable, preseg_value=value,
                        )
                    basis = result.pricing_basis
                except NoCompleteTransactions as exc:
                    basis = exc.pricing_basis
            st.session_state.cart_groups = groups
            st.session_state.cart_analysis = result
            st.session_state.cart_pricing_basis = basis
            for key in ("cart_pricing_view", "cart_portfolio", "cart_group_svg", "customer_group_filter",
                        "customer_query", "group_query", "customer_view", "customer_opportunities",
                        "transaction_customer", "transaction_opportunity_only"):
                st.session_state.pop(key, None)
            st.session_state.cart_analysis_id = st.session_state.get("cart_analysis_id", 0) + 1
            st.session_state.transaction_search = ""
            st.session_state.cart_run_parameters = parameters
            st.session_state.cart_preseg_selection = selection

        result = st.session_state.cart_analysis
        basis = st.session_state.cart_pricing_basis
        analysis_id = st.session_state.cart_analysis_id
        if draft != st.session_state.cart_run_parameters:
            st.html('<div class="pending" role="status">Model settings changed. Select <b>Run analysis</b> to apply them. Results still use the last run.</div>')

        portfolio = st.session_state.get("cart_portfolio")
        if batch:
            if portfolio is None or portfolio.percentile != percentile:
                with st.spinner("Calculating pricing and customer results…"):
                    portfolio = PortfolioReport(st.session_state.cart_groups, percentile)
                    st.session_state.cart_portfolio = portfolio
            show_portfolio(portfolio, export, variable, st.session_state.cart_run_parameters, analysis_id, diagnostics)
            return

        cached = st.session_state.get("cart_pricing_view")
        if cached is None or cached[0] != percentile:
            report = calculate_pricing(basis, percentile)
            svg = render_tree(result, report) if result is not None else None
            cached = st.session_state.cart_pricing_view = (percentile, report, svg)
        _, report, svg = cached
        if portfolio is None or portfolio.percentile != percentile:
            name = value or "All transactions"
            group = GroupAnalysis(result, basis, "Fitted" if result is not None else "No complete transactions")
            portfolio = PortfolioReport({name: group}, percentile, {name: report})
            st.session_state.cart_portfolio = portfolio
        show_pricing_kpis(report, basis)
        rule = (
            f"Discounts above P{percentile} are reduced to each segment’s benchmark."
            if basis.target == "DiscountPct" else
            f"Contribution margins below P{percentile} are raised to each segment’s benchmark at unchanged unit costs."
        )
        st.caption(f'{format_eu_number(report.kpis["EligibleTransactions"])} eligible transactions · {rule}',
                   help="Margin figures use eligible transactions with consistent margin data.")
        tree, overview, details = st.tabs(["Decision tree", "Overview", "Model details"], key="results")
        with tree:
            node_id = 0
            if result is not None:
                node_id = show_scrollable_figure(svg, result, f"tree_viewer_{analysis_id}", report.nodes)
            else:
                st.info("No complete transactions are available to fit the CART tree.")
            visible_transactions = show_node_transactions(result, basis, report, node_id, analysis_id)

        with overview:
            show_pricing_charts(basis, report, percentile)
            st.subheader("Terminal node summary")
            segment_summary = report.segments[list(SEGMENT_COLUMNS)].copy()
            if result is not None:
                original_summary = result.terminal_summary.set_index("TerminalNode").drop(columns="Transactions")
                model_rows = result.model_df
                other_target = next(target for target in TARGET_VARIABLES if target != result.target_variable)
                original_summary.loc["Total"] = {
                    f"Mean_{result.target_variable}": model_rows[result.target_variable].mean(),
                    f"Median_{result.target_variable}": model_rows[result.target_variable].median(),
                    "Total_NetSales": model_rows["NetSales"].sum(min_count=1),
                    f"Avg_{other_target}": model_rows[other_target].mean(),
                }
                segment_summary = segment_summary.join(original_summary)
            segment_summary.index = segment_summary.index.astype(str)
            st.dataframe(pricing_table_style(segment_summary), width="stretch", column_config=SEGMENT_COLUMNS)
            st.subheader("Customer analysis")
            show_customer_analysis(portfolio, batch=False)
        with export.container(horizontal=True, horizontal_alignment="right"):
            st.download_button(
                "Download Pricing Analysis (Excel)",
                data=partial(pricing_workbook, basis, report, visible_transactions, segment_summary,
                             portfolio.customer_tables),
                file_name=f"pricing-analysis-P{percentile}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                on_click="ignore", icon=":material/download:",
                help="Includes all transactions and a separate sheet for the current node and filters.",
            )
        with details:
            show_model_details(result, diagnostics)

    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.exception(exc)


if __name__ == "__main__":
    main()
