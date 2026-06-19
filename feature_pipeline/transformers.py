from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler

from .base import BaseFeatureTransformer
from .exceptions import TransformerNotFittedError


class StandardScalerTransformer(BaseFeatureTransformer):
    def __init__(self, cols: Optional[List[str]] = None, with_mean: bool = True, with_std: bool = True) -> None:
        super().__init__(cols=cols)
        self.with_mean = with_mean
        self.with_std = with_std
        self._scalers: Dict[str, StandardScaler] = {}

    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "StandardScalerTransformer":
        target_cols = self._resolve_cols(X)
        numeric_cols = X[target_cols].select_dtypes(include=[np.number]).columns.tolist()
        self._scalers = {}
        for col in numeric_cols:
            scaler = StandardScaler(with_mean=self.with_mean, with_std=self.with_std)
            scaler.fit(X[[col]])
            self._scalers[col] = scaler
        self._fitted_cols = numeric_cols
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        for col, scaler in self._scalers.items():
            if col in result.columns:
                result[col] = scaler.transform(result[[col]])
        return result

    def get_params(self, deep: bool = True) -> dict:
        return {"cols": self.cols, "with_mean": self.with_mean, "with_std": self.with_std}

    def set_params(self, **params) -> "StandardScalerTransformer":
        for k, v in params.items():
            setattr(self, k, v)
        return self


class RobustScalerTransformer(BaseFeatureTransformer):
    def __init__(
        self,
        cols: Optional[List[str]] = None,
        quantile_range: Tuple[float, float] = (25.0, 75.0),
        with_centering: bool = True,
        with_scaling: bool = True,
    ) -> None:
        super().__init__(cols=cols)
        self.quantile_range = quantile_range
        self.with_centering = with_centering
        self.with_scaling = with_scaling
        self._scalers: Dict[str, RobustScaler] = {}

    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "RobustScalerTransformer":
        target_cols = self._resolve_cols(X)
        numeric_cols = X[target_cols].select_dtypes(include=[np.number]).columns.tolist()
        self._scalers = {}
        for col in numeric_cols:
            scaler = RobustScaler(
                quantile_range=self.quantile_range,
                with_centering=self.with_centering,
                with_scaling=self.with_scaling,
            )
            scaler.fit(X[[col]])
            self._scalers[col] = scaler
        self._fitted_cols = numeric_cols
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        for col, scaler in self._scalers.items():
            if col in result.columns:
                result[col] = scaler.transform(result[[col]])
        return result

    def get_params(self, deep: bool = True) -> dict:
        return {
            "cols": self.cols,
            "quantile_range": self.quantile_range,
            "with_centering": self.with_centering,
            "with_scaling": self.with_scaling,
        }

    def set_params(self, **params) -> "RobustScalerTransformer":
        for k, v in params.items():
            setattr(self, k, v)
        return self


class TargetEncoderTransformer(BaseFeatureTransformer):
    def __init__(
        self,
        cols: Optional[List[str]] = None,
        smoothing: float = 1.0,
        handle_unknown: str = "global_mean",
    ) -> None:
        super().__init__(cols=cols)
        self.smoothing = smoothing
        self.handle_unknown = handle_unknown
        self._encoding_maps: Dict[str, Dict] = {}
        self._global_mean: float = 0.0

    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TargetEncoderTransformer":
        if y is None:
            raise ValueError("TargetEncoderTransformer requires target y for fitting.")
        target_cols = self._resolve_cols(X)
        cat_cols = [c for c in target_cols if X[c].dtype == object or str(X[c].dtype) == "category"]
        self._global_mean = float(y.mean())
        self._encoding_maps = {}
        for col in cat_cols:
            stats = pd.concat([X[col], y.rename("__target__")], axis=1).groupby(col)["__target__"].agg(
                ["mean", "count"]
            )
            n = stats["count"]
            col_mean = stats["mean"]
            smoothed = (n * col_mean + self.smoothing * self._global_mean) / (n + self.smoothing)
            self._encoding_maps[col] = smoothed.to_dict()
        self._fitted_cat_cols = cat_cols
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        for col, mapping in self._encoding_maps.items():
            if col not in result.columns:
                continue
            encoded = result[col].map(mapping)
            if self.handle_unknown == "global_mean":
                encoded = encoded.fillna(self._global_mean)
            elif self.handle_unknown == "nan":
                pass
            else:
                encoded = encoded.fillna(0.0)
            result[col] = encoded
        return result

    def get_params(self, deep: bool = True) -> dict:
        return {"cols": self.cols, "smoothing": self.smoothing, "handle_unknown": self.handle_unknown}

    def set_params(self, **params) -> "TargetEncoderTransformer":
        for k, v in params.items():
            setattr(self, k, v)
        return self


class CyclicalEncoder(BaseFeatureTransformer):
    def __init__(self, col_periods: Optional[Dict[str, float]] = None) -> None:
        cols = list(col_periods.keys()) if col_periods else None
        super().__init__(cols=cols)
        self.col_periods = col_periods or {}
        self._output_cols: List[str] = []

    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CyclicalEncoder":
        self._output_cols = []
        for col in self.col_periods:
            self._output_cols.extend([f"{col}_sin", f"{col}_cos"])
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        for col, period in self.col_periods.items():
            if col not in result.columns:
                continue
            radians = 2.0 * np.pi * result[col].astype(float) / period
            result[f"{col}_sin"] = np.sin(radians)
            result[f"{col}_cos"] = np.cos(radians)
            result = result.drop(columns=[col])
        return result

    def get_params(self, deep: bool = True) -> dict:
        return {"col_periods": self.col_periods}

    def set_params(self, **params) -> "CyclicalEncoder":
        for k, v in params.items():
            setattr(self, k, v)
        return self


class PolynomialFeatureGenerator(BaseFeatureTransformer):
    def __init__(
        self,
        cols: Optional[List[str]] = None,
        degree: int = 2,
        include_bias: bool = False,
        interaction_only: bool = False,
    ) -> None:
        super().__init__(cols=cols)
        self.degree = degree
        self.include_bias = include_bias
        self.interaction_only = interaction_only
        self._poly: Optional[PolynomialFeatures] = None
        self._new_feature_names: List[str] = []

    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "PolynomialFeatureGenerator":
        target_cols = self._resolve_cols(X)
        numeric_cols = X[target_cols].select_dtypes(include=[np.number]).columns.tolist()
        self._numeric_cols = numeric_cols
        self._poly = PolynomialFeatures(
            degree=self.degree,
            include_bias=self.include_bias,
            interaction_only=self.interaction_only,
        )
        self._poly.fit(X[numeric_cols])
        self._new_feature_names = [
            f"poly_{'_'.join(c for c in name.split(' ') if c)}"
            for name in self._poly.get_feature_names_out(numeric_cols)
        ]
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        poly_arr = self._poly.transform(X[self._numeric_cols])
        poly_df = pd.DataFrame(poly_arr, columns=self._new_feature_names, index=X.index)
        remaining = X.drop(columns=self._numeric_cols)
        return pd.concat([remaining, poly_df], axis=1)

    def get_params(self, deep: bool = True) -> dict:
        return {
            "cols": self.cols,
            "degree": self.degree,
            "include_bias": self.include_bias,
            "interaction_only": self.interaction_only,
        }

    def set_params(self, **params) -> "PolynomialFeatureGenerator":
        for k, v in params.items():
            setattr(self, k, v)
        return self


class InteractionFeatureGenerator(BaseFeatureTransformer):
    def __init__(
        self,
        cols: Optional[List[str]] = None,
        operations: Optional[List[str]] = None,
    ) -> None:
        super().__init__(cols=cols)
        self.operations = operations or ["multiply", "divide", "add", "subtract"]
        self._pairs: List[Tuple[str, str]] = []

    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "InteractionFeatureGenerator":
        target_cols = self._resolve_cols(X)
        numeric_cols = X[target_cols].select_dtypes(include=[np.number]).columns.tolist()
        self._numeric_cols = numeric_cols
        self._pairs = list(combinations(numeric_cols, 2))
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X.copy()
        for col_a, col_b in self._pairs:
            if col_a not in result.columns or col_b not in result.columns:
                continue
            a = result[col_a]
            b = result[col_b]
            if "multiply" in self.operations:
                result[f"{col_a}_x_{col_b}"] = a * b
            if "divide" in self.operations:
                denominator = b.replace(0, np.nan)
                result[f"{col_a}_div_{col_b}"] = a / denominator
            if "add" in self.operations:
                result[f"{col_a}_plus_{col_b}"] = a + b
            if "subtract" in self.operations:
                result[f"{col_a}_minus_{col_b}"] = a - b
        return result

    def get_params(self, deep: bool = True) -> dict:
        return {"cols": self.cols, "operations": self.operations}

    def set_params(self, **params) -> "InteractionFeatureGenerator":
        for k, v in params.items():
            setattr(self, k, v)
        return self
