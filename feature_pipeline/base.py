from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .exceptions import TransformerNotFittedError


@dataclass
class TransformerMetadata:
    name: str
    version: str = "1.0.0"
    input_features: List[str] = field(default_factory=list)
    output_features: List[str] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)


class BaseFeatureTransformer(ABC, BaseEstimator, TransformerMixin):
    def __init__(self, cols: Optional[List[str]] = None) -> None:
        self.cols = cols
        self._is_fitted: bool = False
        self._fit_hash: Optional[str] = None

    @abstractmethod
    def _fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BaseFeatureTransformer":
        ...

    @abstractmethod
    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        ...

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BaseFeatureTransformer":
        X = self._validate_input(X)
        self._fit(X, y)
        self._is_fitted = True
        self._fit_hash = self._compute_data_fingerprint(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise TransformerNotFittedError(
                f"{self.__class__.__name__} must be fitted before calling transform."
            )
        X = self._validate_input(X)
        return self._transform(X)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None, **fit_params: Any) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def _validate_input(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(X).__name__}.")
        if self.cols is not None:
            missing = set(self.cols) - set(X.columns)
            if missing:
                raise ValueError(f"Columns not found in input DataFrame: {missing}")
        return X.copy()

    def _resolve_cols(self, X: pd.DataFrame) -> List[str]:
        if self.cols is not None:
            return self.cols
        return list(X.columns)

    def _compute_data_fingerprint(self, X: pd.DataFrame) -> str:
        shape_str = f"{X.shape}"
        col_str = ",".join(X.columns.tolist())
        try:
            val_str = str(pd.util.hash_pandas_object(X).sum())
        except Exception:
            val_str = str(X.values.sum())
        raw = shape_str + col_str + val_str
        return hashlib.sha256(raw.encode()).hexdigest()

    def get_config_hash(self) -> str:
        params = self.get_params(deep=True)
        serialized = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()

    def get_cache_key(self, X: pd.DataFrame) -> str:
        config_hash = self.get_config_hash()
        data_hash = self._compute_data_fingerprint(X)
        combined = config_hash + data_hash
        return hashlib.sha256(combined.encode()).hexdigest()

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def get_metadata(self) -> TransformerMetadata:
        return TransformerMetadata(
            name=self.__class__.__name__,
            input_features=self.cols or [],
        )
