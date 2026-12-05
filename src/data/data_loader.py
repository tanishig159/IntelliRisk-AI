"""
Reusable dataset loading and data-quality validation utilities for IntelliRisk AI.

Supports:
1. UCI Default of Credit Card Clients dataset (.xls / .xlsx / .csv)
2. Kaggle Credit Card Fraud Detection dataset (.csv / .xls / .xlsx)

Design principles:
- Never modify, move, rename, or silently drop rows/columns from raw datasets.
- Provide clear, actionable error messages when files or dependencies are missing.
- Return structured validation reports covering schema, missingness, duplicates,
  data types, target balance, and domain-specific data-quality checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CREDIT_DEFAULT_EXPECTED_COLUMNS,
    CREDIT_DEFAULT_HEADER_ROW,
    CREDIT_DEFAULT_ID_COL,
    CREDIT_DEFAULT_SHEET_NAME,
    CREDIT_DEFAULT_TARGET,
    FRAUD_EXPECTED_COLUMNS,
    FRAUD_TARGET,
    RAW_CREDIT_DEFAULT_PATH,
    RAW_FRAUD_PATH,
)


@dataclass
class DatasetValidationReport:
    """Structured data-quality and schema validation report for a dataset."""

    dataset_name: str
    file_path: str
    n_rows: int
    n_columns: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values_total: int
    missing_values_by_column: dict[str, int]
    infinite_values_total: int
    duplicate_rows_exact: int
    duplicate_rows_excluding_id: int | None
    duplicate_ids: int | None
    target_column: str
    target_distribution_counts: dict[Any, int]
    target_distribution_pct: dict[Any, float]
    missing_required_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    quality_notes: list[str] = field(default_factory=list)
    is_valid_schema: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validation report to a plain dictionary."""
        return asdict(self)

    def summary(self) -> str:
        """Render a human-readable multi-line validation summary."""
        lines = [
            f"=== Validation Report: {self.dataset_name} ===",
            f"Source file          : {self.file_path}",
            f"Dimensions           : {self.n_rows:,} rows x {self.n_columns} columns",
            f"Schema valid         : {self.is_valid_schema}",
            f"Missing values       : {self.missing_values_total:,}",
            f"Infinite values      : {self.infinite_values_total:,}",
            f"Exact duplicate rows : {self.duplicate_rows_exact:,}",
        ]
        if self.duplicate_rows_excluding_id is not None:
            lines.append(
                f"Duplicates (no ID)   : {self.duplicate_rows_excluding_id:,}"
            )
        if self.duplicate_ids is not None:
            lines.append(f"Duplicate IDs        : {self.duplicate_ids:,}")

        lines.append(f"Target column        : '{self.target_column}'")
        for cls_val, count in self.target_distribution_counts.items():
            pct = self.target_distribution_pct.get(cls_val, 0.0)
            lines.append(f"  - Class {cls_val}: {count:,} ({pct:.3f}%)")

        if self.missing_required_columns:
            lines.append(
                f"Missing required cols: {self.missing_required_columns}"
            )
        if self.unexpected_columns:
            lines.append(f"Unexpected columns   : {self.unexpected_columns}")
        if self.quality_notes:
            lines.append("Data-quality notes   :")
            for note in self.quality_notes:
                lines.append(f"  * {note}")
        return "\n".join(lines)


def load_csv_or_excel(
    file_path: str | Path,
    sheet_name: str | int | None = 0,
    header: int = 0,
) -> pd.DataFrame:
    """
    Load a CSV or Excel (.xls / .xlsx) file into a pandas DataFrame.

    Parameters
    ----------
    file_path : str | Path
        Path to the dataset file.
    sheet_name : str | int | None, default=0
        Excel sheet name or index (ignored for CSV files).
    header : int, default=0
        Zero-based row index to use as column names.

    Returns
    -------
    pd.DataFrame
        Loaded dataset without modifying columns or rows.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: '{path}'. "
            "Verify that the raw dataset is placed in its expected directory."
        )
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory/other: '{path}'.")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(path, header=header)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read CSV file '{path}': {exc}"
            ) from exc

    if suffix == ".xls":
        try:
            import xlrd  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"Reading legacy Excel file '{path}' requires 'xlrd>=2.0.1'. "
                "Install it with: pip install xlrd>=2.0.1"
            ) from exc
        try:
            return pd.read_excel(
                path, sheet_name=sheet_name, header=header, engine="xlrd"
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read .xls file '{path}': {exc}"
            ) from exc

    if suffix in {".xlsx", ".xlsm"}:
        try:
            import openpyxl  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                f"Reading Excel file '{path}' requires 'openpyxl'. "
                "Install it with: pip install openpyxl"
            ) from exc
        try:
            return pd.read_excel(
                path, sheet_name=sheet_name, header=header, engine="openpyxl"
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to read {suffix} file '{path}': {exc}"
            ) from exc

    raise ValueError(
        f"Unsupported dataset file format '{suffix}' for '{path}'. "
        "Supported formats are: .csv, .xls, .xlsx, .xlsm."
    )


def load_credit_default_data(
    file_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load the UCI Default of Credit Card Clients dataset.

    The raw .xls file stores generic variable codes (X1..X23, Y) on row 0 and
    human-readable feature names on row 1, so `header=1` is used when loading.
    """
    target_path = Path(file_path) if file_path is not None else RAW_CREDIT_DEFAULT_PATH
    return load_csv_or_excel(
        target_path,
        sheet_name=CREDIT_DEFAULT_SHEET_NAME,
        header=CREDIT_DEFAULT_HEADER_ROW,
    )


def load_fraud_data(file_path: str | Path | None = None) -> pd.DataFrame:
    """Load the Kaggle Credit Card Fraud Detection dataset."""
    target_path = Path(file_path) if file_path is not None else RAW_FRAUD_PATH
    return load_csv_or_excel(target_path, header=0)


def _check_base_quality(
    df: pd.DataFrame,
    dataset_name: str,
    file_path: str | Path,
    target_col: str,
    expected_columns: tuple[str, ...],
    id_col: str | None = None,
) -> DatasetValidationReport:
    """Run common schema, missing-value, duplicate, and target checks."""
    if df.empty:
        raise ValueError(f"Dataset '{dataset_name}' loaded with 0 rows.")

    actual_cols = list(df.columns)
    expected_set = set(expected_columns)
    actual_set = set(actual_cols)

    missing_required = [c for c in expected_columns if c not in actual_set]
    unexpected = [c for c in actual_cols if c not in expected_set]

    if target_col not in actual_set:
        raise ValueError(
            f"Target column '{target_col}' not found in '{dataset_name}'. "
            f"Available columns: {actual_cols}"
        )

    missing_series = df.isnull().sum()
    missing_by_col = {
        str(col): int(cnt) for col, cnt in missing_series.items() if cnt > 0
    }
    missing_total = int(missing_series.sum())

    numeric_df = df.select_dtypes(include=[np.number])
    inf_total = (
        int(np.isinf(numeric_df).sum().sum()) if not numeric_df.empty else 0
    )

    dup_exact = int(df.duplicated().sum())
    dup_excl_id: int | None = None
    dup_ids: int | None = None
    if id_col and id_col in df.columns:
        dup_ids = int(df[id_col].duplicated().sum())
        dup_excl_id = int(df.drop(columns=[id_col]).duplicated().sum())

    target_counts_raw = df[target_col].value_counts(dropna=False).sort_index()
    total_rows = len(df)
    target_counts = {
        (int(k) if isinstance(k, (np.integer, int)) else str(k)): int(v)
        for k, v in target_counts_raw.items()
    }
    target_pct = {
        k: round((v / total_rows) * 100.0, 4) for k, v in target_counts.items()
    }

    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    is_valid_schema = len(missing_required) == 0

    return DatasetValidationReport(
        dataset_name=dataset_name,
        file_path=str(file_path),
        n_rows=int(df.shape[0]),
        n_columns=int(df.shape[1]),
        columns=[str(c) for c in actual_cols],
        dtypes=dtypes,
        missing_values_total=missing_total,
        missing_values_by_column=missing_by_col,
        infinite_values_total=inf_total,
        duplicate_rows_exact=dup_exact,
        duplicate_rows_excluding_id=dup_excl_id,
        duplicate_ids=dup_ids,
        target_column=target_col,
        target_distribution_counts=target_counts,
        target_distribution_pct=target_pct,
        missing_required_columns=missing_required,
        unexpected_columns=unexpected,
        is_valid_schema=is_valid_schema,
    )


def validate_credit_default_data(
    df: pd.DataFrame,
    file_path: str | Path = RAW_CREDIT_DEFAULT_PATH,
) -> DatasetValidationReport:
    """
    Validate schema and domain integrity for the UCI Credit Default dataset.
    """
    report = _check_base_quality(
        df=df,
        dataset_name="UCI Default of Credit Card Clients",
        file_path=file_path,
        target_col=CREDIT_DEFAULT_TARGET,
        expected_columns=CREDIT_DEFAULT_EXPECTED_COLUMNS,
        id_col=CREDIT_DEFAULT_ID_COL,
    )
    notes: list[str] = []

    if set(df[CREDIT_DEFAULT_TARGET].dropna().unique()) - {0, 1}:
        notes.append(
            f"Unexpected target values in '{CREDIT_DEFAULT_TARGET}': "
            f"{sorted(df[CREDIT_DEFAULT_TARGET].unique().tolist())}"
        )

    if "EDUCATION" in df.columns:
        undoc_edu = sorted(set(df["EDUCATION"].unique()) - {1, 2, 3, 4})
        if undoc_edu:
            counts = {
                int(k): int((df["EDUCATION"] == k).sum()) for k in undoc_edu
            }
            notes.append(
                f"Undocumented EDUCATION codes present {counts} "
                "(documented: 1=grad, 2=univ, 3=high school, 4=others)."
            )

    if "MARRIAGE" in df.columns:
        undoc_mar = sorted(set(df["MARRIAGE"].unique()) - {1, 2, 3})
        if undoc_mar:
            counts = {
                int(k): int((df["MARRIAGE"] == k).sum()) for k in undoc_mar
            }
            notes.append(
                f"Undocumented MARRIAGE codes present {counts} "
                "(documented: 1=married, 2=single, 3=others)."
            )

    if "SEX" in df.columns:
        unexpected_sex = sorted(set(df["SEX"].unique()) - {1, 2})
        if unexpected_sex:
            notes.append(f"Unexpected SEX codes: {unexpected_sex}")

    if "AGE" in df.columns:
        min_age, max_age = int(df["AGE"].min()), int(df["AGE"].max())
        if min_age < 18 or max_age > 100:
            notes.append(f"Out-of-range AGE values detected: [{min_age}, {max_age}]")

    if "LIMIT_BAL" in df.columns and (df["LIMIT_BAL"] <= 0).any():
        notes.append(
            f"Non-positive LIMIT_BAL rows: {int((df['LIMIT_BAL'] <= 0).sum())}"
        )

    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7) if f"BILL_AMT{i}" in df.columns]
    neg_bills = {c: int((df[c] < 0).sum()) for c in bill_cols if (df[c] < 0).any()}
    if neg_bills:
        notes.append(
            f"Negative BILL_AMT balances (overpayments/credits): {neg_bills}"
        )

    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7) if f"PAY_AMT{i}" in df.columns]
    neg_pay_amts = {
        c: int((df[c] < 0).sum()) for c in pay_amt_cols if (df[c] < 0).any()
    }
    if neg_pay_amts:
        notes.append(f"Invalid negative PAY_AMT values: {neg_pay_amts}")

    if report.duplicate_rows_excluding_id and report.duplicate_rows_excluding_id > 0:
        notes.append(
            f"{report.duplicate_rows_excluding_id} rows share identical feature "
            "and target values when 'ID' is excluded."
        )

    report.quality_notes = notes
    return report


def validate_fraud_data(
    df: pd.DataFrame,
    file_path: str | Path = RAW_FRAUD_PATH,
) -> DatasetValidationReport:
    """
    Validate schema and domain integrity for the Kaggle Credit Card Fraud dataset.
    """
    report = _check_base_quality(
        df=df,
        dataset_name="Kaggle Credit Card Fraud Detection",
        file_path=file_path,
        target_col=FRAUD_TARGET,
        expected_columns=FRAUD_EXPECTED_COLUMNS,
        id_col=None,
    )
    notes: list[str] = []

    if set(df[FRAUD_TARGET].dropna().unique()) - {0, 1}:
        notes.append(
            f"Unexpected target values in '{FRAUD_TARGET}': "
            f"{sorted(df[FRAUD_TARGET].unique().tolist())}"
        )

    if "Amount" in df.columns:
        neg_amt = int((df["Amount"] < 0).sum())
        zero_amt = int((df["Amount"] == 0).sum())
        if neg_amt > 0:
            notes.append(f"Invalid negative Amount rows: {neg_amt}")
        if zero_amt > 0:
            notes.append(
                f"Zero-amount transactions: {zero_amt:,} "
                f"({zero_amt / len(df) * 100:.3f}%)"
            )

    if "Time" in df.columns and (df["Time"] < 0).any():
        notes.append(f"Invalid negative Time rows: {int((df['Time'] < 0).sum())}")

    if report.duplicate_rows_exact > 0:
        dup_by_class = (
            df[df.duplicated(keep="first")][FRAUD_TARGET]
            .value_counts()
            .to_dict()
        )
        notes.append(
            f"{report.duplicate_rows_exact:,} exact duplicate rows detected "
            f"(redundant rows by Class: { {int(k): int(v) for k, v in dup_by_class.items()} })."
        )

    fraud_count = report.target_distribution_counts.get(1, 0)
    non_fraud_count = report.target_distribution_counts.get(0, 0)
    if fraud_count > 0:
        ratio = non_fraud_count / fraud_count
        notes.append(
            f"Severe class imbalance: {ratio:.1f}:1 (genuine vs. fraudulent)."
        )

    report.quality_notes = notes
    return report


def load_and_validate_all() -> tuple[
    tuple[pd.DataFrame, DatasetValidationReport],
    tuple[pd.DataFrame, DatasetValidationReport],
]:
    """Load and validate both IntelliRisk AI datasets."""
    credit_df = load_credit_default_data()
    credit_report = validate_credit_default_data(credit_df)

    fraud_df = load_fraud_data()
    fraud_report = validate_fraud_data(fraud_df)

    return (credit_df, credit_report), (fraud_df, fraud_report)


if __name__ == "__main__":
    (_, credit_rep), (_, fraud_rep) = load_and_validate_all()
    print(credit_rep.summary())
    print()
    print(fraud_rep.summary())
