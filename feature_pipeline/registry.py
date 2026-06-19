from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .exceptions import DuplicateFeatureError, FeatureNotFoundError


@dataclass
class FeatureDefinition:
    name: str
    version: str
    description: str
    dtype: str
    dependencies: List[str] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    transformer_class: Optional[str] = None
    transformer_config: Optional[Dict[str, Any]] = None

    @property
    def qualified_name(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass
class LineageNode:
    feature_name: str
    version: str
    parents: List["LineageNode"] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature": self.feature_name,
            "version": self.version,
            "parents": [p.to_dict() for p in self.parents],
        }


class FeatureRegistry:
    def __init__(self) -> None:
        self._store: Dict[Tuple[str, str], FeatureDefinition] = {}
        self._name_to_versions: Dict[str, List[str]] = {}

    def register(
        self,
        name: str,
        version: str,
        description: str,
        dtype: str,
        dependencies: Optional[List[str]] = None,
        tags: Optional[Dict[str, str]] = None,
        transformer_class: Optional[str] = None,
        transformer_config: Optional[Dict[str, Any]] = None,
        overwrite: bool = False,
    ) -> FeatureDefinition:
        key = (name, version)
        if key in self._store and not overwrite:
            raise DuplicateFeatureError(
                f"Feature '{name}@{version}' already registered. Use overwrite=True to replace."
            )
        feature = FeatureDefinition(
            name=name,
            version=version,
            description=description,
            dtype=dtype,
            dependencies=dependencies or [],
            tags=tags or {},
            transformer_class=transformer_class,
            transformer_config=transformer_config,
        )
        self._store[key] = feature
        if name not in self._name_to_versions:
            self._name_to_versions[name] = []
        if version not in self._name_to_versions[name]:
            self._name_to_versions[name].append(version)
        return feature

    def get(self, name: str, version: Optional[str] = None) -> FeatureDefinition:
        if version is None:
            versions = self._name_to_versions.get(name)
            if not versions:
                raise FeatureNotFoundError(f"No feature named '{name}' found in registry.")
            version = versions[-1]
        key = (name, version)
        if key not in self._store:
            raise FeatureNotFoundError(f"Feature '{name}@{version}' not found in registry.")
        return self._store[key]

    def list_features(self, tag_filter: Optional[Dict[str, str]] = None) -> List[FeatureDefinition]:
        features = list(self._store.values())
        if tag_filter:
            features = [
                f for f in features
                if all(f.tags.get(k) == v for k, v in tag_filter.items())
            ]
        return features

    def list_versions(self, name: str) -> List[str]:
        if name not in self._name_to_versions:
            raise FeatureNotFoundError(f"No feature named '{name}' found in registry.")
        return list(self._name_to_versions[name])

    def get_lineage(self, name: str, version: Optional[str] = None) -> LineageNode:
        feature = self.get(name, version)
        parent_nodes = []
        for dep_qualified in feature.dependencies:
            if "@" in dep_qualified:
                dep_name, dep_version = dep_qualified.rsplit("@", 1)
            else:
                dep_name, dep_version = dep_qualified, None
            try:
                parent_nodes.append(self.get_lineage(dep_name, dep_version))
            except FeatureNotFoundError:
                parent_nodes.append(LineageNode(feature_name=dep_name, version=dep_version or "unknown"))
        return LineageNode(
            feature_name=feature.name,
            version=feature.version,
            parents=parent_nodes,
        )

    def get_all_dependencies(self, name: str, version: Optional[str] = None) -> List[str]:
        feature = self.get(name, version)
        all_deps: List[str] = []
        queue = list(feature.dependencies)
        visited = set()
        while queue:
            dep_qualified = queue.pop(0)
            if dep_qualified in visited:
                continue
            visited.add(dep_qualified)
            all_deps.append(dep_qualified)
            if "@" in dep_qualified:
                dep_name, dep_version = dep_qualified.rsplit("@", 1)
            else:
                dep_name, dep_version = dep_qualified, None
            try:
                dep_feature = self.get(dep_name, dep_version)
                queue.extend(dep_feature.dependencies)
            except FeatureNotFoundError:
                pass
        return all_deps

    def deregister(self, name: str, version: str) -> bool:
        key = (name, version)
        if key not in self._store:
            return False
        del self._store[key]
        if name in self._name_to_versions:
            self._name_to_versions[name] = [v for v in self._name_to_versions[name] if v != version]
            if not self._name_to_versions[name]:
                del self._name_to_versions[name]
        return True

    def search(self, query: str) -> List[FeatureDefinition]:
        query_lower = query.lower()
        return [
            f for f in self._store.values()
            if query_lower in f.name.lower() or query_lower in f.description.lower()
        ]

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"FeatureRegistry(features={len(self._store)})"
