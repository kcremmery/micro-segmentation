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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor, _tree

from pricing_impact import (
    DISCOUNT_TARGET, PERCENTILES, PRICING_TARGETS, RATE_COLUMNS, SOURCE_RATES, PricingBasis,
    calculate_pricing, calculate_pricing_kpis, prepare_pricing, pricing_workbook, target_label,
)
from pricing_charts import show_portfolio_charts, show_pricing_charts
from portfolio import MISSING_GROUP, PortfolioReport, PreparedTransactions


# ============================================================
# CART segmentation on sales transactions from input.xlsx
# Targets: numeric columns marked with [TAR]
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
#     * averages of the other target variables
# - Displays tree visually
# - Tree node labels include:
#     * training R² for the whole tree (root node only)
#     * predicted mean of the selected target
#     * median of the selected target
#     * number of transactions
#     * total NetSales
#     * average of the other target variable
# ============================================================

PRESEG_PREFIX = "[Pre]"
TARGET_PREFIX = "[TAR]"
ID_PREFIX = "[ID]"
LEGACY_ID_COLUMNS = ("CustomerID", "UPN")
TEMPLATE_PREDICTORS = [
    "Year", "Month", "NetSales", "FreightContribution", "SalesChannel", "MakeBuy", "SalesRegion", "OrderSize",
]
DEFAULT_MIN_LEAF_FRACTION = 0.02
DEFAULT_MIN_SPLIT_FRACTION = 2.5 * DEFAULT_MIN_LEAF_FRACTION
DEFAULT_MANUAL_ALPHA = 0.01
CV_FOLDS = 5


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


@dataclass(frozen=True)
class PruningChoice:
    alpha: float
    validation_rmse: float | None = None
    note: str = ""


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
    target_columns: tuple[str, ...] = PRICING_TARGETS
    tuning: PruningChoice | None = None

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
            self.model.max_leaf_nodes,
        )


class NoCompleteTransactions(ValueError):
    def __init__(self, pricing_basis):
        super().__init__("No complete transactions are available to fit the CART tree.")
        self.pricing_basis = pricing_basis


# ----------------------------
# 2. Core analysis function
# ----------------------------

def has_column_prefix(name, prefix: str) -> bool:
    return str(name).lstrip().casefold().startswith(prefix.casefold())


def strip_column_prefix(raw: pd.DataFrame, prefix: str) -> tuple[str, ...]:
    """Keep the workbook order and use the same cleaned headers throughout the app."""
    tagged = {
        name: name.lstrip()[len(prefix):].strip()
        for name in raw.columns if has_column_prefix(name, prefix)
    }
    reserved = {"TerminalNode"}
    if prefix == ID_PREFIX:
        reserved.update({"NetSales", *SOURCE_RATES, *PRICING_TARGETS})
    for name in tagged.values():
        if not name or name in reserved:
            raise ValueError(f"Use a distinct column name after {prefix}. Check the header '{prefix}{name}'.")
    raw.columns = [tagged.get(name, name) for name in raw.columns]
    if not raw.columns.is_unique:
        duplicate = raw.columns[raw.columns.duplicated()][0]
        raise ValueError(f"Duplicate column name '{duplicate}' after removing {prefix}.")
    return tuple(tagged.values())


def prepare_predictor(values: pd.Series) -> pd.Series:
    """Keep mixed codes categorical and recognise numbers stored as European text."""
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return values.astype(float)
    text = clean_factor(values).replace("", pd.NA)
    numeric = text.map(parse_euro_numeric)
    if values.name == "NetSales" or numeric.notna().sum() == text.notna().sum():
        return numeric
    return text


def read_transactions(file_path_or_buffer) -> PreparedTransactions:
    # Input data always comes from the first worksheet.
    with pd.ExcelFile(file_path_or_buffer, engine="openpyxl") as workbook:
        headers = next(workbook.book.worksheets[0].values, ())
        text_columns = {
            index: "string" for index, name in enumerate(headers)
            if has_column_prefix(name, PRESEG_PREFIX) or has_column_prefix(name, ID_PREFIX) or name in LEGACY_ID_COLUMNS
        }
        df_raw = pd.read_excel(workbook, sheet_name=0, dtype=text_columns)
        df_raw.columns = make_unique(df_raw.columns)
        identifiers = strip_column_prefix(df_raw, ID_PREFIX)
        targets = strip_column_prefix(df_raw, TARGET_PREFIX)
        # Older templates used unprefixed identifiers and pricing targets.
        if not identifiers and not targets:
            identifiers = tuple(name for name in LEGACY_ID_COLUMNS if name in df_raw)
        if not targets:
            targets = tuple(name for name in SOURCE_RATES if name in df_raw)
        if not targets:
            raise ValueError("Add at least one numeric target column with a [TAR] prefix.")
        predictors = []
        for header, name in zip(headers, df_raw.columns):
            if header is None or not str(header).strip() or re.match(r"^\s*\[[^]]+\]", str(header)):
                continue
            if name not in identifiers and name not in targets and df_raw[name].notna().any():
                predictors.append(name)
        target_columns = tuple(SOURCE_RATES.get(name, name) for name in targets)
        numeric_columns = [*targets, *(name for name in SOURCE_RATES if name in df_raw and name not in targets)]
        model_names = [SOURCE_RATES.get(name, name) for name in numeric_columns]
        if len(set(model_names)) != len(numeric_columns):
            raise ValueError("Use distinct names for the target columns.")
        conflicts = set(predictors).intersection(model_names)
        if conflicts:
            raise ValueError("Rename predictors that conflict with target names: " + ", ".join(sorted(conflicts)))
        # Text percentages and plain numbers in the existing schema use points.
        # Excel percent-formatted numbers explicitly store fractions.
        percentage_columns = {
            df_raw.columns.get_loc(name): name for name in numeric_columns
            if df_raw[name].dropna().map(lambda value: isinstance(value, (int, float))).any()
        }
        target_values = {name: df_raw[name].map(parse_euro_numeric) for name in numeric_columns}
        if percentage_columns:
            first, last = min(percentage_columns), max(percentage_columns)
            for index, row in enumerate(workbook.book.worksheets[0].iter_rows(
                min_row=2, max_row=len(df_raw) + 1, min_col=first + 1, max_col=last + 1
            )):
                for position, name in percentage_columns.items():
                    cell = row[position - first]
                    excel_format = re.sub(r'"[^"]*"|\\.', "", cell.number_format or "")
                    if cell.data_type == "n" and isinstance(cell.value, (int, float)) and "%" in excel_format:
                        target_values[name].iat[index] *= 100

    df = pd.DataFrame({name: prepare_predictor(df_raw[name]) for name in predictors}, index=df_raw.index)
    for name, values in target_values.items():
        df[SOURCE_RATES.get(name, name)] = values
    for name in identifiers:
        df[name] = clean_factor(df_raw[name])
    return PreparedTransactions(df_raw, df, identifiers, target_columns, tuple(predictors))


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


def tune_pruning(X: pd.DataFrame, y: pd.Series, preprocessor: ColumnTransformer,
                 model: DecisionTreeRegressor) -> PruningChoice:
    """Cross-validate penalties relative to the training target variance in each fold."""
    if y.nunique() == 1:
        return PruningChoice(0.0, note="The target is constant, so the tree has a single leaf.")
    if len(y) < CV_FOLDS:
        return PruningChoice(DEFAULT_MANUAL_ALPHA, note=f"Fewer than {CV_FOLDS} training rows. Using the default alpha.")

    # Zero keeps the unpruned tree. A penalty above the root variance allows a single leaf.
    ratios = np.r_[0.0, np.geomspace(1e-6, 1.0, 25), 1.01]
    errors = np.empty((CV_FOLDS, len(ratios)))
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=model.random_state)
    for fold, (train, valid) in enumerate(folds.split(X)):
        encoder = clone(preprocessor)
        train_X = encoder.fit_transform(X.iloc[train])
        valid_X = encoder.transform(X.iloc[valid])
        train_y = y.iloc[train].to_numpy()
        valid_y = y.iloc[valid].to_numpy()
        alphas = ratios * np.var(train_y)

        # All penalties between consecutive pruning thresholds give the same subtree.
        tree = clone(model)
        path = tree.cost_complexity_pruning_path(train_X, train_y)
        stages = np.searchsorted(path.ccp_alphas[1:], alphas, side="right")
        stages[0] = 0  # scikit-learn skips pruning entirely at alpha zero.
        for stage in np.unique(stages):
            mask = stages == stage
            tree.set_params(ccp_alpha=float(alphas[mask][0]))
            tree.fit(train_X, train_y)
            errors[fold, mask] = root_mean_squared_error(valid_y, tree.predict(valid_X))

    # The largest qualifying penalty yields the simplest tree within one standard error.
    mean_rmse = errors.mean(axis=0)
    best = mean_rmse.argmin()
    standard_error = errors[:, best].std(ddof=1) / math.sqrt(CV_FOLDS)
    selected = np.flatnonzero(mean_rmse <= mean_rmse[best] + standard_error)[-1]
    alpha = float(ratios[selected] * np.var(y.to_numpy()))
    return PruningChoice(alpha, float(mean_rmse[selected]))


def resolve_target(data, target):
    if target is None:
        return DISCOUNT_TARGET if DISCOUNT_TARGET in data.target_columns else data.target_columns[0]
    target = SOURCE_RATES.get(target, target)
    if target not in data.target_columns:
        raise ValueError("Target variable must be one of " + ", ".join(map(target_label, data.target_columns)))
    return target


def run_cart_analysis(
    file_path_or_buffer: Any,
    maxdepth: int | None = None,
    minsplit: int | float = DEFAULT_MIN_SPLIT_FRACTION,
    minbucket: int | float = DEFAULT_MIN_LEAF_FRACTION,
    cp: float | None = None,
    include_ids: bool = False,
    exclude_predictors: list[str] | None = None,
    print_na_diagnostics: bool = True,
    target_variable: str | None = None,
    preseg_variable: str | None = None,
    preseg_value: str | None = None,
    max_leaf_nodes: int | None = None,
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
        cp=None selects the pruning penalty for this group and target by cross-validation.
        rpart's cp and scikit-learn's ccp_alpha are both cost-complexity pruning
        parameters, but they are not numerically identical in all situations.
        Integer minimum sample sizes are counts. Float values are fractions of
        the training sample size of the selected group.
    """

    if exclude_predictors is None:
        exclude_predictors = []

    data = (file_path_or_buffer if isinstance(file_path_or_buffer, PreparedTransactions)
            else read_transactions(file_path_or_buffer))
    target_variable = resolve_target(data, target_variable)
    if preseg_variable is not None and preseg_value is not None:
        matches = clean_factor(data.raw[preseg_variable]).eq(preseg_value)
        data = data.subset(data.raw.index[matches.fillna(False)])
        if data.raw.empty:
            raise ValueError("No transactions match the selected pre-segmentation value.")

    df_raw, df = data.raw, data.model
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.loc[~df[target_variable].isna()].copy()

    diagnostic_columns = [*data.predictor_columns, *data.identifier_columns, *data.target_columns]
    na_diag = df[diagnostic_columns].isna().sum().rename(index=target_label).reset_index()
    na_diag.columns = ["Variable", "NA_Count"]

    base_predictors = data.predictor_columns
    if include_ids:
        base_predictors = [*data.identifier_columns, *base_predictors]

    predictor_vars = [p for p in base_predictors if p not in exclude_predictors]

    if not predictor_vars:
        raise ValueError("No predictors left. Select at least one predictor or add an unprefixed column.")

    required_for_prediction = [target_variable] + predictor_vars
    required_for_model = list(dict.fromkeys(
        required_for_prediction + ["NetSales", *data.target_columns]
    ))

    model_df = df.reindex(columns=required_for_model).dropna(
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
        max_leaf_nodes=max_leaf_nodes,
        min_samples_split=minsplit,
        min_samples_leaf=minbucket,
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
    tuning = tune_pruning(X, y, preprocessor, model) if cp is None else None
    model.set_params(ccp_alpha=tuning.alpha if tuning is not None else float(cp))
    pipeline.fit(X, y)

    fitted_model: DecisionTreeRegressor = pipeline.named_steps["model"]
    fitted_preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    feature_names = list(fitted_preprocessor.get_feature_names_out())

    X_encoded = fitted_preprocessor.transform(X)
    leaf_ids = fitted_model.apply(X_encoded)
    # Keep a source predictor named TerminalNode intact for later model diagnostics.
    segmented = model_df.assign(TerminalNode=leaf_ids)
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

    other_targets = [name for name in data.target_columns if name != target_variable]
    terminal_summary = (
        segmented
        .groupby("TerminalNode", as_index=False)
        .agg(
            **{
                "Transactions": (target_variable, "size"),
                f"Mean_{target_label(target_variable)}": (target_variable, "mean"),
                f"Median_{target_label(target_variable)}": (target_variable, "median"),
                "Total_NetSales": ("NetSales", "sum"),
                **{f"Avg_{target_label(name)}": (name, "mean") for name in other_targets},
            }
        )
        .sort_values("TerminalNode")
        .reset_index(drop=True)
    )

    info_text = (
        f"Target variable: {target_label(target_variable)}\n\n"
        f"Rows used in model: {len(model_df)}\n\n"
        f"Predictors used:\n- " + "\n- ".join(predictor_vars) + "\n\n"
        f"Excluded predictors:\n- " + "\n- ".join(exclude_predictors)
    )

    return CartAnalysisResult(
        model=fitted_model,
        pipeline=pipeline,
        model_df=model_df if "TerminalNode" in predictor_vars else segmented,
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
        target_columns=data.target_columns,
        tuning=tuning,
    )


@dataclass
class GroupAnalysis:
    result: CartAnalysisResult | None
    basis: PricingBasis
    status: str


def fit_groups(data, variable, parameters, progress=None):
    """Partition once, retaining even the rows for which a model cannot be built."""
    parameters = {**parameters, "target_variable": resolve_target(data, parameters.get("target_variable"))}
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
    minsplit: int | float,
    minbucket: int | float,
    maxdepth: int | None,
    max_leaf_nodes: int | None = None,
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
            max_leaf_nodes=max_leaf_nodes,
            min_samples_split=minsplit,
            min_samples_leaf=minbucket,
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
                max_leaf_nodes=max_leaf_nodes,
                min_samples_split=minsplit,
                min_samples_leaf=minbucket,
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
    other_targets = [name for name in result.target_columns if name != result.target_variable]
    unit = "%" if target_label(result.target_variable).endswith("%") else ""

    X = df[result.predictor_vars]
    X_encoded = result.pipeline.named_steps["preprocessor"].transform(X)

    labels: dict[int, str] = {}

    for node_id in range(model.tree_.node_count):
        node_df = df.iloc[result.decision_path[:, node_id].indices]

        median_target = node_df[result.target_variable].median()
        total_net_sales = node_df["NetSales"].sum(min_count=1)

        predicted_mean = float(model.tree_.value[node_id][0][0])
        transactions = int(model.tree_.n_node_samples[node_id])

        labels[node_id] = (
            f"Predicted mean = {predicted_mean:.{digits}f}{unit}\n"
            f"Median = {median_target:.{digits}f}{unit}\n"
            f"Transactions = {transactions}\n"
            f"NetSales = {format_eu_number(total_net_sales, 0)}"
        )
        for name in other_targets:
            label = target_label(name)
            mean = node_df[name].mean()
            suffix = "%" if label.endswith("%") else ""
            value = "NA" if pd.isna(mean) else f"{mean:.{digits}f}{suffix}"
            labels[node_id] += f"\nAvg {label} = {value}"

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


UPLIFT_COLOURS = ("#DC3545", "#F5B82E", "#169B54")


def uplift_scale(nodes):
    """Use one range for the node banners, viewer and downloaded tree."""
    rates = nodes["PricingImpactPercentage"].dropna()
    if rates.empty:
        return rates, None
    low, high = rates.min(), rates.max()
    if low == high:
        # A uniform tree has just one colour and one percentage.
        colour = UPLIFT_COLOURS[-1] if high > 0 else UPLIFT_COLOURS[0]
        return dict.fromkeys(rates.index, float(high > 0)), {"low": pricing_percent(high), "colour": colour}
    labels = (pricing_percent(low), pricing_percent(high))
    if labels[0] == labels[1]:
        labels = tuple(f"{value * 100:.5g}%".replace(".", ",") for value in (low, high))
    return (rates - low) / (high - low), {"low": labels[0], "high": labels[1]}


def draw_uplift_legend(fig, labels, scale, x_span, y_span, style_scale):
    """Put the key in the top-right corner of the exported SVG."""
    legend = fig.add_axes([1 - 3.25 / x_span, 1 - 0.52 / y_span, 3 / x_span, 0.12 / y_span])
    legend.set_gid("uplift-legend")
    legend.set_axis_off()
    text_style = dict(transform=legend.transAxes, fontsize=9 * style_scale, color="#415573")
    legend.text(0.5, 1.65, "Pricing uplift", ha="center", va="bottom", **text_style)
    if "colour" in labels:
        legend.axhspan(0, 1, color=labels["colour"])
        legend.text(0.5, -0.65, labels["low"], ha="center", va="top", **text_style)
    else:
        legend.imshow(np.linspace(0, 1, 256)[None, :], cmap=scale, aspect="auto")
        legend.text(0, -0.65, labels["low"], ha="left", va="top", **text_style)
        legend.text(1, -0.65, labels["high"], ha="right", va="top", **text_style)


def plot_custom_tree(result: CartAnalysisResult, pricing_nodes=None) -> plt.Figure:
    """Plot metric cards with colored top rules and orthogonal connectors."""
    model = result.model
    tree = model.tree_
    labels = result.node_labels.copy()
    if pricing_nodes is not None and result.target_variable not in PRICING_TARGETS:
        for node, stats in pricing_nodes.loc[pricing_nodes["IsLeaf"]].iterrows():
            value = format_target(stats["TargetValue"], result.target_variable)
            labels[node] += f'\nTarget {stats["SelectedPercentile"]} = {value}'
        pricing_nodes = None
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
    scale = matplotlib.colors.LinearSegmentedColormap.from_list("opportunity", UPLIFT_COLOURS)
    rates, endpoints = uplift_scale(pricing_nodes) if pricing_nodes is not None else ({}, None)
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
    y_max = 1.6 if endpoints and x_span < 12 else 0.95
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
    if endpoints:
        draw_uplift_legend(fig, endpoints, scale, x_span, y_span, style_scale)
    ax.text(
        x_center, 0.62, target_label(result.target_variable),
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
        accent = scale(rates[node_id]) if node_id in rates else "#B9C6DA"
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
    with download.container(horizontal=True, horizontal_alignment="right"):
        st.download_button(
            "Decision tree", data=tree_svg, file_name="micro-segmentation-tree.svg",
            mime="image/svg+xml", on_click="ignore", icon=":material/download:", width=150,
            help="Save the entire tree as a scalable SVG image.",
        )
    selected_node = st.session_state.get(key, {}).get("selected_node", 0)
    pricing = result.target_variable in PRICING_TARGETS
    endpoints = None
    if pricing:
        _, endpoints = uplift_scale(nodes)
        tooltips = pricing_tooltips(nodes)
        summaries = [
            f'{format_eu_number(row.Transactions)} transactions  ·  '
            f'{pricing_euros(row.CurrentNetSales)} eligible net sales  ·  '
            f'{pricing_euros(row.PricingImpactEUR)} opportunity  ·  '
            f'{pricing_percent(row.PricingImpactPercentage)} uplift'
            for row in nodes.itertuples()
        ]
    else:
        tooltips = list(result.node_labels.values())
        summaries = [
            f'{format_eu_number(row.Transactions)} transactions  ·  '
            f'Mean {result.target_variable} {format_target(row.Mean, result.target_variable)}'
            for row in nodes.itertuples()
        ]
    selection = tree_viewer(
        key=key,
        data={
            "svg": tree_svg.decode("utf-8"),
            "selected_node": selected_node,
            "counts": result.model.tree_.n_node_samples.tolist(),
            "tooltips": tooltips,
            "upliftRange": endpoints,
            "upliftColours": UPLIFT_COLOURS,
            "summaries": summaries,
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


def format_target(value, target):
    suffix = "%" if target_label(target).endswith("%") else ""
    return format_eu_number(value, 2) + suffix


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
    target = basis.target if basis is not None else report.target
    if target not in PRICING_TARGETS:
        count, mean, median = st.columns(3)
        count.metric("Modelled transactions", format_eu_number(kpis.get("EligibleTransactions", kpis["Transactions"])))
        mean.metric(f"Mean {target}", format_target(kpis["Mean"], target))
        median.metric(f"Median {target}", format_target(kpis["Median"], target))
        return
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


def pricing_table_style(data, highlight=False, target=DISCOUNT_TARGET):
    belgian = lambda value, digits: f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    formats = {
        column: pricing_percent if target in PRICING_TARGETS else partial(format_target, target=target)
        for column in data.columns if column in RATE_COLUMNS
    }
    for column in data:
        if column in {"CurrentNetSales", "ProposedNetSales"} or column.endswith(("EUR", "UnitPrice")):
            formats[column] = lambda value: f"€{belgian(value, 0)}"
        elif column.endswith("PP"):
            formats[column] = lambda value: belgian(value, 0)
        elif column.startswith(("Mean_", "Median_", "Avg_")) and column.endswith("%"):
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
    pricing = basis.target in PRICING_TARGETS
    opportunity = ""
    if pricing:
        opportunity = (
            f'<div><strong>{pricing_euros(node["PricingImpactEUR"])}</strong> opportunity'
            f'<small>{pricing_percent(node["PricingImpactPercentage"])} of eligible net sales</small></div>'
        )
    st.html(
        '<section class="node-summary" id="node-transactions" aria-live="polite">'
        f'<div><strong>{title}</strong> · {format_eu_number(len(transactions))} transactions'
        f'<small>{escape(path)}</small></div>'
        f'{opportunity}</section>'
    )
    if node_id == 0 and transactions["CART_Segment_ID"].isna().any():
        st.caption("Includes unassigned rows so you can review their exclusion reasons.")

    has_customer = basis.inputs["Customer"].notna().any()
    with st.container(horizontal=True, horizontal_alignment="left", vertical_alignment="top"):
        query = st.text_input(
            "Search transactions", key="transaction_search", placeholder="Customer, product or region", width=250,
            help="Search all source columns in this node. Matches are case-insensitive.",
        )
        segments = sorted(transactions["CART_Segment_ID"].dropna().unique())
        segment = st.selectbox(
            "Segment", [None, *segments], format_func=lambda value: "All" if value is None else str(value),
            key=f"transaction_segment_{analysis_id}_{node_id}", width=180,
        )
        customer = st.text_input("Customer", placeholder="All customers",
                                 key="transaction_customer", width=180) if has_customer else ""
    opportunity_only = pricing and st.checkbox("Show only pricing opportunities", key="transaction_opportunity_only")
    if segment is not None:
        transactions = transactions.loc[transactions["CART_Segment_ID"].eq(segment)]
    if customer.strip():
        names = basis.inputs.loc[transactions.index, "Customer"]
        transactions = transactions.loc[names.str.contains(customer.strip(), case=False, regex=False, na=False)]
    if opportunity_only:
        transactions = transactions.loc[transactions["PricingOpportunityFlag"]]
    search_rows = search_transactions(basis.source.loc[transactions.index], query)
    filtered = transactions.loc[search_rows.index]
    if pricing:
        filtered = filtered.sort_values("PricingImpactEUR", ascending=False, kind="stable")
    if pricing and len(filtered) != len(transactions):
        filtered_kpis = calculate_pricing_kpis(basis, filtered)
        st.caption(
            f'Pricing opportunity for these transactions: {pricing_euros(filtered_kpis["PricingImpactEUR"])} '
            f'({pricing_percent(filtered_kpis["PricingImpactPercentage"])} of eligible net sales).'
        )
    toolbar = st.container(horizontal=True, horizontal_alignment="left", vertical_alignment="bottom")
    page_size = toolbar.selectbox("Rows per page", [25, 50, 100, 250], index=1,
                                  key="transaction_page_size", width=50)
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

    with toolbar:
        st.button("‹", key="transaction_previous", width=30, help="Previous page",
                  disabled=st.session_state.transaction_page <= 1,
                  on_click=move_page, args=(-1,))
        page = int(st.number_input("Page", min_value=1, max_value=page_count,
                                   step=1, key="transaction_page", width=50))
        st.button("›", key="transaction_next", width=30, help="Next page",
                  disabled=page >= page_count, on_click=move_page, args=(1,))
    start = (page - 1) * page_size
    stop = min(start + page_size, len(filtered))
    st.caption(
        f"Showing {format_eu_number(start + 1)}–{format_eu_number(stop)} of {format_eu_number(len(filtered))} "
        f"transactions · Page {page} of {page_count} · Excel row refers to the source sheet."
    )
    st.dataframe(
        pricing_table_style(filtered.iloc[start:stop], highlight=pricing, target=basis.target), width="stretch", height=420,
        column_config={"_index": st.column_config.NumberColumn("Excel row", format="%d")},
    )
    return filtered


# ----------------------------
# 4. Streamlit UI
# ----------------------------

def template_workbook() -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        columns = ["[ID]CustomerID", "[ID]UPN", *TEMPLATE_PREDICTORS, "[TAR]Discount%", "[TAR]ContributionMargin%"]
        pd.DataFrame(columns=columns).to_excel(writer, sheet_name="Transactions", index=False)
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
        st.write("Upload an Excel workbook to analyse target variables across your transactions.")
        st.html("""
        <section class="setup-steps">
          <div><b>01</b><strong>Upload transactions</strong>Choose an .xlsx file in the sidebar. The first worksheet should contain one row per transaction.</div>
          <div><b>02</b><strong>Set the target</strong>Choose a target variable. Adjust the tree settings or start with the defaults.</div>
          <div><b>03</b><strong>Explore the results</strong>Run the analysis and select a node to see its transactions. Compare benchmarks in Overview.</div>
        </section>""")
    with st.expander("Workbook requirements", expanded=False):
        st.write("Use the first row for column names. Unprefixed columns are selected as predictors by default.")
        st.write("Include `NetSales` for pricing calculations.")
        st.write("Prefix each numeric target column with `[TAR]`. Include at least one target.")
        st.write("Prefix optional identifier columns with `[ID]`. Use `[ID]CustomerID` for customer reporting.")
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
                    "cart_run_parameters", "cart_prepared", "preseg_variable", "preseg_scope", "preseg_value",
                    "cart_groups", "cart_portfolio", "cart_group_svg", "model_predictors", "model_target"):
            st.session_state.pop(key, None)
        st.session_state.cart_upload = contents
    if contents is None:
        return None
    try:
        if not hasattr(st.session_state.get("cart_prepared"), "predictor_columns"):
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


def model_settings(data):
    st.subheader("Model settings")
    target = st.selectbox(
        "Target variable", data.target_columns, format_func=target_label, key="model_target",
        index=data.target_columns.index(resolve_target(data, None)),
        help="All target variables are excluded from predictors.",
    )
    identifiers = data.identifier_columns
    defaults = data.predictor_columns
    predictor_options = [*identifiers, *defaults]
    predictors = st.multiselect(
        "Predictor variables", predictor_options, default=defaults, key="model_predictors", wrap=False,
        help="Unprefixed columns are selected by default. Identifiers are optional and treated as categories.",
    )
    include_ids = any(name in predictors for name in identifiers)
    base_predictors = predictor_options if include_ids else defaults
    exclude_predictors = [name for name in base_predictors if name not in predictors]
    maxdepth = None
    if st.checkbox(
        "Max tree depth", key="max_tree_depth_enabled",
        help="Limit the number of splits from the root to each terminal node.",
    ):
        maxdepth = st.number_input("Max depth", value=4, min_value=1, step=1, key="max_tree_depth")
    max_leaf_nodes = None
    if st.checkbox(
        "Max leaf nodes", key="max_leaf_nodes_enabled",
        help="Limit the number of terminal nodes (segments) in each tree.",
    ):
        max_leaf_nodes = st.number_input("Leaf node limit", value=10, min_value=2, step=1, key="max_leaf_nodes")
    minsplit = st.number_input(
        "Min samples split (%)", value=round(100 * DEFAULT_MIN_SPLIT_FRACTION),
        min_value=1, max_value=100, step=1,
        help="Minimum share of the group's training transactions required in a node before considering a split.",
    )
    minbucket = st.number_input(
        "Min samples leaf (%)", value=round(100 * DEFAULT_MIN_LEAF_FRACTION),
        min_value=1, max_value=99, step=1,
        help="Minimum share of the group's training transactions required in each terminal node (segment).",
    )
    pruning_help = (
        "- **Higher values** tend to produce simpler trees with fewer segments.\n"
        "- **Lower values** allow more detailed trees with more segments.\n"
        "- **Zero** disables pruning."
    )
    pruning_mode = st.radio(
        "Tree pruning strength", ["Automatic", "Manual"], horizontal=True, key="pruning_mode",
        help="Automatic selects a strength for each group and target using five-fold cross-validation. "
             f"Manual applies one value to all groups.\n\n{pruning_help}",
    )
    cp = None
    if pruning_mode == "Manual":
        cp = st.number_input(
            "ccp_alpha", value=DEFAULT_MANUAL_ALPHA, min_value=0.0, step=0.001, format="%.6f",
            help=pruning_help,
        )
    show_diagnostics = st.checkbox(
        "Show missing value diagnostics", value=True,
        help="Display missing-value counts under Model details. This does not change the fitted model.",
    )
    run = st.button("Run analysis", key="run_analysis", type="primary", width="stretch", icon=":material/play_arrow:")
    return run, dict(
        target_variable=target, maxdepth=maxdepth, max_leaf_nodes=max_leaf_nodes,
        minsplit=minsplit / 100, minbucket=minbucket / 100, cp=cp,
        include_ids=include_ids, exclude_predictors=exclude_predictors,
    ), show_diagnostics


def percentile_hint(target):
    intro = "Choose a benchmark for each segment. P50 is the median."
    if target not in PRICING_TARGETS:
        return f"{intro} Changing the percentile updates the benchmarks without rebuilding the decision tree."
    if target == DISCOUNT_TARGET:
        rule = "The estimate reduces discounts above the benchmark to that level."
    else:
        rule = "The estimate raises contribution margins below the benchmark to that level, keeping unit costs fixed."
    return f"{intro} {rule} Changing the percentile recalculates the pricing opportunity without rebuilding the decision tree."


def analysis_controls(raw, target):
    variables = [c for c in raw if has_column_prefix(c, PRESEG_PREFIX) and raw[c].notna().any()]
    variable = value = scope = None
    with st.container(key="analysis-controls"):
        with st.container(horizontal=True, horizontal_alignment="left", vertical_alignment="top"):
            if variables:
                variable = st.selectbox(
                    "Pre-segmentation", variables, key="preseg_variable", width=180,
                    format_func=lambda name: name.lstrip()[len(PRESEG_PREFIX):].strip(),
                    help="Select All Groups to fit a separate tree for every value in this column.",
                )
                values = sorted(clean_factor(raw[variable]).replace("", pd.NA).dropna().unique().tolist())
                if not values:
                    st.session_state.pop("preseg_scope", None)
                previous_value = st.session_state.get("cart_preseg_selection", (None, None))[1]
                scope = st.segmented_control(
                    "Analysis scope", ["All Groups", "Individual Group"],
                    default="Individual Group" if previous_value in values else "All Groups",
                    required=True, key="preseg_scope", width=200, disabled=not values,
                    help="All Groups fits a separate decision tree for each group and shows portfolio results. "
                         "Individual Group analyses one selected group at a time.",
                )
            percentile = st.selectbox(
                "Target percentile", PERCENTILES, index=4, format_func=lambda p: f"P{p}",
                key="pricing_percentile", width=180,
                help=percentile_hint(target),
            )
        if scope == "Individual Group":
            if st.session_state.get("preseg_value") not in values:
                st.session_state.pop("preseg_value", None)
            position = values.index(st.session_state.get("preseg_value", values[0]))
            with st.container(horizontal=True, horizontal_alignment="left", vertical_alignment="bottom"):
                st.button(
                    "‹", key="preseg_previous", help="Previous group", width=30,
                    disabled=position == 0, on_click=st.session_state.update,
                    args=({"preseg_value": values[max(0, position - 1)]},),
                )
                value = st.selectbox(
                    "Select group", values, key="preseg_value", index=position, width=180,
                    help="Changing the group automatically runs the analysis.",
                )
                st.button(
                    "›", key="preseg_next", help="Next group", width=30,
                    disabled=position == len(values) - 1, on_click=st.session_state.update,
                    args=({"preseg_value": values[min(len(values) - 1, position + 1)]},),
                )
            st.caption(f"{position + 1} of {len(values)}")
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


def show_rankings(summary, target):
    if summary.empty:
        st.info("No results match the selected filters.")
        return
    if target not in PRICING_TARGETS:
        st.dataframe(pricing_table_style(summary, target=target), width="stretch")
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
    pricing = portfolio.target in PRICING_TARGETS
    opportunities = pricing and right.checkbox("Opportunities only", key="customer_opportunities")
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
    show_rankings(summary, portfolio.target)
    if portfolio.rows["CustomerID"].isna().any():
        st.caption(f"{portfolio.unknown} includes rows without a customer ID. These rows do not count as unique customers.")
    if pricing:
        st.caption("Sales and rates use eligible transactions. Download the Excel report for the full customer breakdown.")


def show_model_details(result, diagnostics):
    if result is None:
        st.info("A fitted tree is required for model details. Check the transaction exclusion reasons.")
        return
    st.subheader("Pruning")
    tuning = getattr(result, "tuning", None)
    alpha, leaves, error = st.columns(3)
    alpha.metric("ccp_alpha", f"{result.model.ccp_alpha:.6g}")
    leaves.metric("Leaf nodes", result.model.get_n_leaves())
    if tuning is None:
        st.caption("Manual pruning")
    elif tuning.note:
        st.caption(f"Automatic pruning · {tuning.note}")
    else:
        label = "Validation RMSE (pp)" if target_label(result.target_variable).endswith("%") else "Validation RMSE"
        error.metric(label, format_eu_number(tuning.validation_rmse, 3),
                     help="Mean root mean squared error across the validation folds.")
        st.caption(f"Automatic pruning · {CV_FOLDS}-fold cross-validation · Simplest tree within one "
                   "standard error of the lowest validation RMSE.")
    st.subheader("Tree pruning strength table")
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
            segments = report.segments.rename(index=str)
            if portfolio.target in PRICING_TARGETS:
                segments = segments[list(SEGMENT_COLUMNS)]
            st.dataframe(pricing_table_style(segments, target=portfolio.target), width="stretch",
                         column_config=SEGMENT_COLUMNS)
        with st.expander("Model details"):
            show_model_details(group.result, diagnostics)


def show_portfolio(portfolio, export, variable, parameters, analysis_id, diagnostics):
    percentile = portfolio.percentile
    fitted = sum(group.result is not None for group in portfolio.groups.values())
    with export.container(horizontal=True, horizontal_alignment="right"):
        st.download_button(
            "Portfolio", data=partial(portfolio.workbook, variable, parameters),
            file_name=f"pricing-portfolio-P{percentile}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            on_click="ignore", icon=":material/download:", width=150,
            help="All groups, customers, segments and transactions, independent of dashboard filters.",
        )
        st.download_button(
            "Decision trees", data=partial(tree_archive, portfolio), disabled=not fitted,
            file_name=f"decision-trees-P{percentile}.zip", mime="application/zip",
            on_click="ignore", icon=":material/download:", width=150, help="One SVG file per fitted group.",
        )
    show_pricing_kpis(portfolio)
    st.caption(f'{format_eu_number(fitted)} fitted trees · {format_eu_number(portfolio.kpis["EligibleTransactions"])} '
               f'eligible transactions · {target_label(portfolio.target)} benchmark P{percentile} in each terminal segment')
    if fitted < len(portfolio.groups):
        st.warning("Some groups have no fitted tree. See Group analysis for their status and Diagnostics in Excel for details.")
    overview, groups, customers, tree = st.tabs(
        ["Portfolio overview", "Group analysis", "Customer analysis", "Explore trees"],
        key="portfolio-results", default="Portfolio overview",
    )
    with overview:
        if portfolio.target not in PRICING_TARGETS:
            st.subheader(f"Mean {portfolio.target} by group")
            st.bar_chart(portfolio.by_group["Mean"])
        elif portfolio.total > 0:
            show_portfolio_charts(portfolio)
        else:
            st.info("No positive pricing opportunity at the selected percentile.")
        if portfolio.target in PRICING_TARGETS:
            st.caption("Each group has its own tree. Customer counts are distinct across the portfolio. "
                       "Uplift equals total opportunity divided by eligible net sales.")
    with groups:
        query = st.text_input("Search groups", key="group_query", placeholder="All groups").strip()
        summary = portfolio.by_group
        if query:
            summary = summary.loc[summary.index.str.contains(query, case=False, regex=False)]
        show_rankings(summary, portfolio.target)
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
            run, draft, diagnostics = model_settings(st.session_state.cart_prepared)

    if raw is None:
        show_start(False)
        return
    applied = st.session_state.get("cart_run_parameters")
    parameters = draft if run or applied is None else applied
    variable, value, percentile = analysis_controls(raw, parameters["target_variable"])
    selection = (variable, value)
    batch = variable is not None and value is None
    # Refresh the old SVG when an open session switches to the new dashboard.
    if applied and "print_na_diagnostics" in applied:
        applied.pop("print_na_diagnostics")
        st.session_state.pop("cart_pricing_view", None)
        st.session_state.cart_pricing_basis = PricingBasis(**{
            name: getattr(st.session_state.cart_pricing_basis, name)
            for name in PricingBasis.__annotations__
        })
    group_changed = selection != st.session_state.get("cart_preseg_selection", selection)
    if not run and applied is None and not group_changed:
        st.session_state.cart_preseg_selection = selection
        if batch:
            st.info("All Groups fits an independent tree for each group. Rows without a group are reported as exclusions.")
        show_start(True)
        return

    try:
        if run or group_changed:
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
        pricing = basis.target in PRICING_TARGETS
        if pricing:
            rule = (
                f"Discounts above P{percentile} are reduced to each segment’s benchmark."
                if basis.target == DISCOUNT_TARGET else
                f"Contribution margins below P{percentile} are raised to each segment’s benchmark at unchanged unit costs."
            )
            st.caption(f'{format_eu_number(report.kpis["EligibleTransactions"])} eligible transactions · {rule}',
                       help="Margin figures use eligible transactions with consistent margin data.")
        else:
            st.caption(f"{basis.target} · P{percentile} benchmark in each terminal segment")
        tree, overview, details = st.tabs(["Decision tree", "Overview", "Model details"], key="results")
        with tree:
            node_id = 0
            if result is not None:
                node_id = show_scrollable_figure(svg, result, f"tree_viewer_{analysis_id}", report.nodes)
            else:
                st.info("No complete transactions are available to fit the CART tree.")
            visible_transactions = show_node_transactions(result, basis, report, node_id, analysis_id)

        with overview:
            if pricing:
                show_pricing_charts(basis, report, percentile)
            st.subheader("Terminal node summary")
            segment_summary = report.segments.copy()
            if pricing:
                segment_summary = segment_summary[list(SEGMENT_COLUMNS)]
            if result is not None:
                original_summary = result.terminal_summary.set_index("TerminalNode").drop(columns="Transactions")
                model_rows = result.model_df
                name = target_label(result.target_variable)
                original_summary.loc["Total"] = {
                    f"Mean_{name}": model_rows[result.target_variable].mean(),
                    f"Median_{name}": model_rows[result.target_variable].median(),
                    "Total_NetSales": model_rows["NetSales"].sum(min_count=1),
                    **{f"Avg_{target_label(other)}": model_rows[other].mean()
                       for other in result.target_columns if other != result.target_variable},
                }
                segment_summary = segment_summary.join(original_summary)
            segment_summary.index = segment_summary.index.astype(str)
            st.dataframe(pricing_table_style(segment_summary, target=basis.target),
                         width="stretch", column_config=SEGMENT_COLUMNS)
            st.subheader("Customer analysis")
            show_customer_analysis(portfolio, batch=False)
        with export.container(horizontal=True, horizontal_alignment="right"):
            st.download_button(
                "Pricing analysis" if pricing else "Download Segmentation (Excel)",
                data=partial(pricing_workbook, basis, report, visible_transactions, segment_summary,
                             portfolio.customer_tables),
                file_name=f"{'pricing-analysis' if pricing else 'segmentation'}-P{percentile}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                on_click="ignore", icon=":material/download:", width=150 if pricing else "content",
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
