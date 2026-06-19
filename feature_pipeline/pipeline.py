from __future__ import annotations

import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from .base import BaseFeatureTransformer
from .cache import LRUCache
from .exceptions import (
    CyclicDependencyError,
    StepNotFoundError,
    TransformerNotFittedError,
)


@dataclass
class PipelineStep:
    name: str
    transformer: BaseFeatureTransformer
    dependencies: List[str] = field(default_factory=list)
    use_cache: bool = True
    execution_time: Optional[float] = None


@dataclass
class ExecutionResult:
    step_name: str
    success: bool
    output: Optional[pd.DataFrame]
    error: Optional[Exception]
    from_cache: bool
    duration_seconds: float


class FeaturePipeline:
    def __init__(
        self,
        max_workers: int = 4,
        cache: Optional[LRUCache] = None,
        cache_ttl: Optional[float] = None,
    ) -> None:
        self.max_workers = max_workers
        self._cache = cache or LRUCache(max_size=256, default_ttl=cache_ttl)
        self._cache_ttl = cache_ttl
        self._steps: Dict[str, PipelineStep] = {}
        self._is_fitted: bool = False

    def add_step(
        self,
        name: str,
        transformer: BaseFeatureTransformer,
        deps: Optional[List[str]] = None,
        use_cache: bool = True,
    ) -> "FeaturePipeline":
        if deps:
            for dep in deps:
                if dep not in self._steps:
                    raise StepNotFoundError(
                        f"Dependency '{dep}' not found. Add it before '{name}'."
                    )
        self._steps[name] = PipelineStep(
            name=name,
            transformer=transformer,
            dependencies=deps or [],
            use_cache=use_cache,
        )
        self._validate_no_cycles()
        return self

    def _validate_no_cycles(self) -> None:
        order = self._topological_sort()
        if order is None:
            raise CyclicDependencyError("Circular dependency detected in pipeline steps.")

    def _topological_sort(self) -> Optional[List[str]]:
        in_degree: Dict[str, int] = {name: 0 for name in self._steps}
        adjacency: Dict[str, List[str]] = defaultdict(list)
        for name, step in self._steps.items():
            for dep in step.dependencies:
                adjacency[dep].append(name)
                in_degree[name] += 1
        queue: deque = deque([n for n, d in in_degree.items() if d == 0])
        order: List[str] = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbor in adjacency[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        if len(order) != len(self._steps):
            return None
        return order

    def _get_execution_levels(self) -> List[List[str]]:
        topo_order = self._topological_sort()
        if topo_order is None:
            raise CyclicDependencyError("Cannot execute: circular dependency detected.")
        level_map: Dict[str, int] = {}
        for name in topo_order:
            deps = self._steps[name].dependencies
            if not deps:
                level_map[name] = 0
            else:
                level_map[name] = max(level_map[d] for d in deps) + 1
        max_level = max(level_map.values(), default=0)
        levels: List[List[str]] = [[] for _ in range(max_level + 1)]
        for name, lvl in level_map.items():
            levels[lvl].append(name)
        return levels

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeaturePipeline":
        levels = self._get_execution_levels()
        intermediate: Dict[str, pd.DataFrame] = {}
        for level in levels:
            if len(level) == 1:
                name = level[0]
                step = self._steps[name]
                X_in = self._resolve_input(name, intermediate, X)
                step.transformer.fit(X_in, y=y)
                intermediate[name] = step.transformer.transform(X_in)
            else:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(level))) as executor:
                    futures = {}
                    for name in level:
                        step = self._steps[name]
                        X_in = self._resolve_input(name, intermediate, X)
                        futures[executor.submit(self._fit_step, step, X_in, y)] = name
                    for future in as_completed(futures):
                        name = futures[future]
                        step = self._steps[name]
                        X_in = self._resolve_input(name, intermediate, X)
                        future.result()
                        intermediate[name] = step.transformer.transform(X_in)
        self._is_fitted = True
        return self

    def _fit_step(self, step: PipelineStep, X_in: pd.DataFrame, y: Optional[pd.Series]) -> None:
        step.transformer.fit(X_in, y=y)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise TransformerNotFittedError("Pipeline must be fitted before calling transform.")
        levels = self._get_execution_levels()
        intermediate: Dict[str, pd.DataFrame] = {}
        final_output: Optional[pd.DataFrame] = None
        for level in levels:
            if len(level) == 1:
                name = level[0]
                result = self._transform_step(name, intermediate, X)
                intermediate[name] = result
                final_output = result
            else:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(level))) as executor:
                    futures = {
                        executor.submit(self._transform_step, name, intermediate, X): name
                        for name in level
                    }
                    for future in as_completed(futures):
                        name = futures[future]
                        intermediate[name] = future.result()
                        final_output = intermediate[name]
        return final_output if final_output is not None else X.copy()

    def _transform_step(
        self,
        name: str,
        intermediate: Dict[str, pd.DataFrame],
        original_X: pd.DataFrame,
    ) -> pd.DataFrame:
        step = self._steps[name]
        X_in = self._resolve_input(name, intermediate, original_X)
        if step.use_cache:
            cache_key = step.transformer.get_cache_key(X_in)
            found, cached_value = self._cache.get(cache_key)
            if found:
                return cached_value
        start = time.monotonic()
        result = step.transformer.transform(X_in)
        step.execution_time = time.monotonic() - start
        if step.use_cache:
            self._cache.put(cache_key, result, ttl=self._cache_ttl)
        return result

    def _resolve_input(
        self,
        name: str,
        intermediate: Dict[str, pd.DataFrame],
        original_X: pd.DataFrame,
    ) -> pd.DataFrame:
        step = self._steps[name]
        if not step.dependencies:
            return original_X.copy()
        if len(step.dependencies) == 1:
            dep = step.dependencies[0]
            return intermediate.get(dep, original_X).copy()
        frames = [intermediate.get(dep, original_X) for dep in step.dependencies]
        combined = frames[0].copy()
        for frame in frames[1:]:
            new_cols = [c for c in frame.columns if c not in combined.columns]
            combined = pd.concat([combined, frame[new_cols]], axis=1)
        return combined

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_step(self, name: str) -> PipelineStep:
        if name not in self._steps:
            raise StepNotFoundError(f"Step '{name}' not found in pipeline.")
        return self._steps[name]

    def remove_step(self, name: str) -> "FeaturePipeline":
        if name not in self._steps:
            raise StepNotFoundError(f"Step '{name}' not found.")
        for step in self._steps.values():
            if name in step.dependencies:
                raise ValueError(
                    f"Cannot remove '{name}': it is a dependency of '{step.name}'."
                )
        del self._steps[name]
        self._is_fitted = False
        return self

    @property
    def step_names(self) -> List[str]:
        return list(self._steps.keys())

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def cache_stats(self) -> dict:
        return self._cache.stats()

    def execution_summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "step": name,
                "transformer": step.transformer.__class__.__name__,
                "dependencies": step.dependencies,
                "execution_time_s": step.execution_time,
                "cache_enabled": step.use_cache,
            }
            for name, step in self._steps.items()
        ]

    def __repr__(self) -> str:
        steps_repr = ", ".join(self._steps.keys())
        return f"FeaturePipeline(steps=[{steps_repr}], fitted={self._is_fitted})"
