# ml-feature-pipeline

An advanced ML feature engineering pipeline with a sklearn-compatible API, DAG-based execution, caching, and a feature registry.

## Architecture

```
feature_pipeline/
├── base.py          # Abstract base transformer (sklearn compatible)
├── pipeline.py      # DAG orchestrator with parallel execution
├── transformers.py  # Numerical, categorical, and temporal transformers
├── cache.py         # LRU + TTL cache for transformer outputs
├── registry.py      # Feature store with versioning and lineage
├── validator.py     # Pydantic-style schema validation
└── exceptions.py    # Domain exceptions
```

## Features

- **sklearn-compatible**: every transformer implements `fit()`, `transform()`, `fit_transform()`
- **DAG execution**: topological sort, circular dependency detection, parallel independent nodes
- **Transformers**: `StandardScalerTransformer`, `RobustScalerTransformer`, `TargetEncoderTransformer`, `CyclicalEncoder`, `PolynomialFeatureGenerator`, `InteractionFeatureGenerator`
- **Cache**: dict-backed LRU with configurable `max_size` and TTL; cache key = hash(transformer config + data fingerprint)
- **Feature Registry**: register features by name and version, query lineage and dependencies
- **Validator**: type checking, range validation, null handling strategies

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Pipeline Example

```python
from feature_pipeline.pipeline import FeaturePipeline
from feature_pipeline.transformers import (
    TargetEncoderTransformer,
    StandardScalerTransformer,
    InteractionFeatureGenerator,
)

pipeline = FeaturePipeline()
pipeline.add_step("encode", TargetEncoderTransformer(cols=["category"]))
pipeline.add_step("scale", StandardScalerTransformer(cols=["amount"]), deps=["encode"])
pipeline.add_step("interact", InteractionFeatureGenerator(cols=["amount", "score"]), deps=["scale"])

pipeline.fit(X_train, y=y_train)
X_out = pipeline.transform(X_test)
```
