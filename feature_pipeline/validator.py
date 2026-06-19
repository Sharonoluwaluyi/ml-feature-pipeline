from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import pandas as pd

from .exceptions import SchemaViolationError, ValidationError


class NullStrategy(str, Enum):
    RAISE = "raise"
    DROP = "drop"
    FILL_MEAN = "fill_mean"
    FILL_MEDIAN = "fill_median"
    FILL_MODE = "fill_mode"
    FILL_CONSTANT = "fill_constant"
    IGNORE = "ignore"


class DType(str, Enum):
    FLOAT = "float"
    INT = "int"
    STRING = "string"
    BOOL = "bool"
    DATETIME = "datetime"
    CATEGORY = "category"
    ANY = "any"


DTYPE_MAP: Dict[DType, Tuple] = {
    DType.FLOAT: (float, np.floating),
    DType.INT: (int, np.integer),
    DType.STRING: (str, object),
    DType.BOOL: (bool, np.bool_),
    DType.DATETIME: (pd.Timestamp,),
    DType.CATEGORY: (pd.CategoricalDtype,),
    DType.ANY: (),
}


@dataclass
class ColumnSchema:
    name: str
    dtype: DType = DType.ANY
    nullable: bool = True
    null_strategy: NullStrategy = NullStrategy.RAISE
    fill_value: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[List[Any]] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    regex: Optional[str] = None
    custom_validator: Optional[Any] = None


@dataclass
class DataFrameSchema:
    columns: List[ColumnSchema] = field(default_factory=list)
    allow_extra_columns: bool = True
    require_all_columns: bool = True
    min_rows: Optional[int] = None
    max_rows: Optional[int] = None

    def add_column(self, col: ColumnSchema) -> "DataFrameSchema":
        self.columns.append(col)
        return self


@dataclass
class ValidationReport:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    rows_dropped: int = 0
    columns_coerced: int = 0

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.is_valid = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def __str__(self) -> str:
        lines = [f"ValidationReport(valid={self.is_valid})"]
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        for w in self.warnings:
            lines.append(f"  WARN:  {w}")
        return "\n".join(lines)


class SchemaValidator:
    def __init__(self, schema: DataFrameSchema, raise_on_error: bool = True) -> None:
        self.schema = schema
        self.raise_on_error = raise_on_error

    def validate(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, ValidationReport]:
        report = ValidationReport(is_valid=True)
        X = X.copy()

        X, report = self._check_row_bounds(X, report)
        X, report = self._check_required_columns(X, report)
        if not report.is_valid and self.raise_on_error:
            raise SchemaViolationError(str(report))

        for col_schema in self.schema.columns:
            if col_schema.name not in X.columns:
                continue
            X, report = self._validate_column(X, col_schema, report)

        if not self.schema.allow_extra_columns:
            defined_names = {c.name for c in self.schema.columns}
            extra = set(X.columns) - defined_names
            if extra:
                report.add_warning(f"Extra columns present (allow_extra_columns=False): {extra}")

        if not report.is_valid and self.raise_on_error:
            raise SchemaViolationError(str(report))

        return X, report

    def _check_row_bounds(self, X: pd.DataFrame, report: ValidationReport) -> Tuple[pd.DataFrame, ValidationReport]:
        if self.schema.min_rows is not None and len(X) < self.schema.min_rows:
            report.add_error(
                f"DataFrame has {len(X)} rows, expected at least {self.schema.min_rows}."
            )
        if self.schema.max_rows is not None and len(X) > self.schema.max_rows:
            report.add_error(
                f"DataFrame has {len(X)} rows, expected at most {self.schema.max_rows}."
            )
        return X, report

    def _check_required_columns(self, X: pd.DataFrame, report: ValidationReport) -> Tuple[pd.DataFrame, ValidationReport]:
        if self.schema.require_all_columns:
            defined_names = {c.name for c in self.schema.columns}
            missing = defined_names - set(X.columns)
            if missing:
                report.add_error(f"Missing required columns: {missing}")
        return X, report

    def _validate_column(
        self, X: pd.DataFrame, col_schema: ColumnSchema, report: ValidationReport
    ) -> Tuple[pd.DataFrame, ValidationReport]:
        col = col_schema.name
        series = X[col]

        null_mask = series.isna()
        if null_mask.any():
            if not col_schema.nullable:
                X, series, report = self._handle_nulls(X, series, col_schema, null_mask, report)
            elif col_schema.null_strategy != NullStrategy.IGNORE:
                X, series, report = self._handle_nulls(X, series, col_schema, null_mask, report)

        if col_schema.dtype != DType.ANY:
            X, series, report = self._check_dtype(X, series, col_schema, report)

        if col_schema.min_value is not None or col_schema.max_value is not None:
            X, report = self._check_range(X, series, col_schema, report)

        if col_schema.allowed_values is not None:
            invalid_mask = ~series.isin(col_schema.allowed_values) & ~series.isna()
            if invalid_mask.any():
                report.add_error(
                    f"Column '{col}' has {invalid_mask.sum()} values not in allowed set {col_schema.allowed_values}."
                )

        if col_schema.regex is not None and series.dtype == object:
            import re
            matches = series.dropna().astype(str).str.match(col_schema.regex)
            if not matches.all():
                count = (~matches).sum()
                report.add_error(
                    f"Column '{col}' has {count} values not matching pattern '{col_schema.regex}'."
                )

        if col_schema.custom_validator is not None:
            try:
                col_schema.custom_validator(series)
            except Exception as e:
                report.add_error(f"Column '{col}' failed custom validation: {e}")

        return X, report

    def _handle_nulls(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        col_schema: ColumnSchema,
        null_mask: pd.Series,
        report: ValidationReport,
    ) -> Tuple[pd.DataFrame, pd.Series, ValidationReport]:
        col = col_schema.name
        strategy = col_schema.null_strategy
        null_count = null_mask.sum()

        if strategy == NullStrategy.RAISE:
            report.add_error(
                f"Column '{col}' has {null_count} null value(s) and null_strategy=RAISE."
            )
            return X, series, report

        if strategy == NullStrategy.DROP:
            X = X[~null_mask].reset_index(drop=True)
            report.rows_dropped += null_count
            series = X[col]
            report.add_warning(f"Dropped {null_count} rows due to nulls in column '{col}'.")

        elif strategy == NullStrategy.FILL_MEAN:
            fill_val = series.mean()
            X[col] = series.fillna(fill_val)
            series = X[col]

        elif strategy == NullStrategy.FILL_MEDIAN:
            fill_val = series.median()
            X[col] = series.fillna(fill_val)
            series = X[col]

        elif strategy == NullStrategy.FILL_MODE:
            mode_vals = series.mode()
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else None
            X[col] = series.fillna(fill_val)
            series = X[col]

        elif strategy == NullStrategy.FILL_CONSTANT:
            X[col] = series.fillna(col_schema.fill_value)
            series = X[col]

        return X, series, report

    def _check_dtype(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        col_schema: ColumnSchema,
        report: ValidationReport,
    ) -> Tuple[pd.DataFrame, pd.Series, ValidationReport]:
        col = col_schema.name
        expected = col_schema.dtype

        if expected == DType.FLOAT:
            if not pd.api.types.is_float_dtype(series) and not pd.api.types.is_integer_dtype(series):
                try:
                    X[col] = series.astype(float)
                    series = X[col]
                    report.columns_coerced += 1
                except Exception:
                    report.add_error(f"Column '{col}' cannot be coerced to float.")

        elif expected == DType.INT:
            if not pd.api.types.is_integer_dtype(series):
                try:
                    X[col] = series.astype(int)
                    series = X[col]
                    report.columns_coerced += 1
                except Exception:
                    report.add_error(f"Column '{col}' cannot be coerced to int.")

        elif expected == DType.STRING:
            if not pd.api.types.is_string_dtype(series) and series.dtype != object:
                X[col] = series.astype(str)
                series = X[col]
                report.columns_coerced += 1

        elif expected == DType.BOOL:
            if not pd.api.types.is_bool_dtype(series):
                try:
                    X[col] = series.astype(bool)
                    series = X[col]
                    report.columns_coerced += 1
                except Exception:
                    report.add_error(f"Column '{col}' cannot be coerced to bool.")

        elif expected == DType.DATETIME:
            if not pd.api.types.is_datetime64_any_dtype(series):
                try:
                    X[col] = pd.to_datetime(series)
                    series = X[col]
                    report.columns_coerced += 1
                except Exception:
                    report.add_error(f"Column '{col}' cannot be coerced to datetime.")

        return X, series, report

    def _check_range(
        self,
        X: pd.DataFrame,
        series: pd.Series,
        col_schema: ColumnSchema,
        report: ValidationReport,
    ) -> Tuple[pd.DataFrame, ValidationReport]:
        col = col_schema.name
        numeric_series = pd.to_numeric(series, errors="coerce")

        if col_schema.min_value is not None:
            below = (numeric_series < col_schema.min_value) & ~numeric_series.isna()
            if below.any():
                report.add_error(
                    f"Column '{col}' has {below.sum()} values below min={col_schema.min_value}."
                )

        if col_schema.max_value is not None:
            above = (numeric_series > col_schema.max_value) & ~numeric_series.isna()
            if above.any():
                report.add_error(
                    f"Column '{col}' has {above.sum()} values above max={col_schema.max_value}."
                )

        return X, report
