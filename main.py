from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

from feature_pipeline import (
    ColumnSchema,
    CyclicalEncoder,
    DataFrameSchema,
    DType,
    FeaturePipeline,
    FeatureRegistry,
    InteractionFeatureGenerator,
    LRUCache,
    NullStrategy,
    PolynomialFeatureGenerator,
    RobustScalerTransformer,
    SchemaValidator,
    StandardScalerTransformer,
    TargetEncoderTransformer,
)


def generate_sample_data(n: int = 1_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    categories = ["electronics", "clothing", "food", "sports", "home"]
    regions = ["north", "south", "east", "west"]
    months = rng.integers(1, 13, size=n)
    hours = rng.integers(0, 24, size=n)
    df = pd.DataFrame(
        {
            "amount": rng.exponential(scale=100.0, size=n).round(2),
            "score": rng.normal(loc=50.0, scale=15.0, size=n).clip(0, 100).round(1),
            "age": rng.integers(18, 80, size=n).astype(float),
            "category": rng.choice(categories, size=n),
            "region": rng.choice(regions, size=n),
            "month": months.astype(float),
            "hour": hours.astype(float),
            "target": (
                rng.normal(loc=0, scale=1, size=n)
                + 0.5 * rng.normal(loc=0, scale=1, size=n)
            ),
        }
    )
    null_idx = rng.choice(n, size=int(n * 0.03), replace=False)
    df.loc[null_idx[:len(null_idx)//2], "amount"] = np.nan
    df.loc[null_idx[len(null_idx)//2:], "score"] = np.nan
    return df


def build_input_schema() -> DataFrameSchema:
    schema = DataFrameSchema(allow_extra_columns=True, require_all_columns=True, min_rows=1)
    schema.add_column(
        ColumnSchema(
            name="amount",
            dtype=DType.FLOAT,
            nullable=True,
            null_strategy=NullStrategy.FILL_MEDIAN,
            min_value=0.0,
        )
    )
    schema.add_column(
        ColumnSchema(
            name="score",
            dtype=DType.FLOAT,
            nullable=True,
            null_strategy=NullStrategy.FILL_MEAN,
            min_value=0.0,
            max_value=100.0,
        )
    )
    schema.add_column(
        ColumnSchema(
            name="age",
            dtype=DType.FLOAT,
            nullable=False,
            null_strategy=NullStrategy.RAISE,
            min_value=0.0,
            max_value=120.0,
        )
    )
    schema.add_column(
        ColumnSchema(
            name="category",
            dtype=DType.STRING,
            nullable=False,
            null_strategy=NullStrategy.RAISE,
            allowed_values=["electronics", "clothing", "food", "sports", "home"],
        )
    )
    schema.add_column(
        ColumnSchema(
            name="region",
            dtype=DType.STRING,
            nullable=False,
            null_strategy=NullStrategy.RAISE,
        )
    )
    schema.add_column(
        ColumnSchema(
            name="month",
            dtype=DType.FLOAT,
            nullable=False,
            null_strategy=NullStrategy.RAISE,
            min_value=1.0,
            max_value=12.0,
        )
    )
    schema.add_column(
        ColumnSchema(
            name="hour",
            dtype=DType.FLOAT,
            nullable=False,
            null_strategy=NullStrategy.RAISE,
            min_value=0.0,
            max_value=23.0,
        )
    )
    return schema


def build_registry() -> FeatureRegistry:
    registry = FeatureRegistry()

    registry.register(
        name="amount_scaled",
        version="1.0",
        description="Transaction amount after robust scaling.",
        dtype="float",
        dependencies=["amount"],
        tags={"domain": "financial", "stage": "scaled"},
        transformer_class="RobustScalerTransformer",
        transformer_config={"cols": ["amount"]},
    )
    registry.register(
        name="score_scaled",
        version="1.0",
        description="Customer score after standard scaling.",
        dtype="float",
        dependencies=["score"],
        tags={"domain": "customer", "stage": "scaled"},
        transformer_class="StandardScalerTransformer",
        transformer_config={"cols": ["score"]},
    )
    registry.register(
        name="category_encoded",
        version="1.0",
        description="Category smoothed target encoding.",
        dtype="float",
        dependencies=["category", "target"],
        tags={"domain": "catalog", "stage": "encoded"},
        transformer_class="TargetEncoderTransformer",
        transformer_config={"cols": ["category", "region"]},
    )
    registry.register(
        name="month_cyclical",
        version="1.0",
        description="Month encoded as sin/cos pair.",
        dtype="float",
        dependencies=["month"],
        tags={"domain": "temporal", "stage": "encoded"},
        transformer_class="CyclicalEncoder",
        transformer_config={"col_periods": {"month": 12.0, "hour": 24.0}},
    )
    registry.register(
        name="interaction_features",
        version="1.0",
        description="Pairwise interaction features between numericals.",
        dtype="float",
        dependencies=["amount_scaled@1.0", "score_scaled@1.0"],
        tags={"domain": "engineered", "stage": "interaction"},
        transformer_class="InteractionFeatureGenerator",
    )

    return registry


def print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def main() -> None:
    print_section("1. Data Generation")
    raw_data = generate_sample_data(n=1_200)
    print(f"Raw data shape : {raw_data.shape}")
    print(f"Null counts    :\n{raw_data.isnull().sum()[raw_data.isnull().sum() > 0]}")

    y = raw_data.pop("target")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        raw_data, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain shape: {X_train_raw.shape}  |  Test shape: {X_test_raw.shape}")

    print_section("2. Schema Validation")
    input_schema = build_input_schema()
    validator = SchemaValidator(schema=input_schema, raise_on_error=True)

    X_train_validated, train_report = validator.validate(X_train_raw)
    X_test_validated, test_report = validator.validate(X_test_raw)

    print(f"Train validation: {train_report}")
    print(f"Test validation : {test_report}")
    print(f"Train shape after validation: {X_train_validated.shape}")
    print(f"Test shape after validation : {X_test_validated.shape}")

    print_section("3. Feature Registry")
    registry = build_registry()
    print(f"Registered features: {len(registry)}")
    for feat in registry.list_features():
        print(f"  {feat.qualified_name:30s} | {feat.description}")

    print("\nLineage for 'interaction_features@1.0':")
    lineage = registry.get_lineage("interaction_features", "1.0")
    import json
    print(json.dumps(lineage.to_dict(), indent=2))

    print_section("4. Building Feature Pipeline")

    shared_cache = LRUCache(max_size=512, default_ttl=300.0)

    pipeline = FeaturePipeline(max_workers=4, cache=shared_cache, cache_ttl=300.0)

    pipeline.add_step(
        "encode_categoricals",
        TargetEncoderTransformer(cols=["category", "region"], smoothing=5.0),
        deps=[],
    )

    pipeline.add_step(
        "encode_temporal",
        CyclicalEncoder(col_periods={"month": 12.0, "hour": 24.0}),
        deps=[],
    )

    pipeline.add_step(
        "scale_robust",
        RobustScalerTransformer(cols=["amount"]),
        deps=["encode_categoricals"],
    )

    pipeline.add_step(
        "scale_standard",
        StandardScalerTransformer(cols=["score", "age"]),
        deps=["encode_categoricals"],
    )

    pipeline.add_step(
        "generate_interactions",
        InteractionFeatureGenerator(
            cols=["amount", "score", "age"],
            operations=["multiply", "divide"],
        ),
        deps=["scale_robust", "scale_standard"],
    )

    pipeline.add_step(
        "polynomial_features",
        PolynomialFeatureGenerator(
            cols=["amount", "score"],
            degree=2,
            interaction_only=True,
        ),
        deps=["generate_interactions"],
    )

    print(f"Pipeline steps: {pipeline.step_names}")

    print_section("5. Fitting Pipeline")
    pipeline.fit(X_train_validated, y=y_train)
    print("Pipeline fitted successfully.")

    print_section("6. Transforming Data")
    X_train_out = pipeline.transform(X_train_validated)
    X_test_out = pipeline.transform(X_test_validated)

    print(f"Train output shape : {X_train_out.shape}")
    print(f"Test output shape  : {X_test_out.shape}")
    print(f"\nOutput columns ({len(X_train_out.columns)}):")
    for col in sorted(X_train_out.columns):
        print(f"  {col}")

    print_section("7. Cache Statistics")
    stats = pipeline.cache_stats()
    for k, v in stats.items():
        print(f"  {k:<20}: {v}")

    print_section("8. Pipeline Execution Summary")
    for entry in pipeline.execution_summary():
        print(
            f"  [{entry['step']:30s}] "
            f"transformer={entry['transformer']:35s} "
            f"deps={entry['dependencies']} "
            f"time={entry['execution_time_s']:.4f}s" if entry["execution_time_s"] else
            f"  [{entry['step']:30s}] "
            f"transformer={entry['transformer']:35s} "
            f"deps={entry['dependencies']}"
        )

    print_section("9. Cache Hit Demo (second transform)")
    X_test_out_2 = pipeline.transform(X_test_validated)
    stats_after = pipeline.cache_stats()
    print(f"  Cache hit rate after second transform: {stats_after['hit_rate']:.2%}")
    print(f"  Outputs identical: {X_test_out.equals(X_test_out_2)}")

    print_section("10. Registry Search")
    results = registry.search("scaled")
    print(f"Search 'scaled' → {[r.qualified_name for r in results]}")

    financial_features = registry.list_features(tag_filter={"domain": "financial"})
    print(f"Financial features: {[f.qualified_name for f in financial_features]}")

    print_section("Done")
    print("Pipeline ran end-to-end successfully.")
    print(f"  Input features  : {X_train_raw.shape[1]}")
    print(f"  Output features : {X_train_out.shape[1]}")
    print(f"  Feature growth  : {X_train_out.shape[1] - X_train_raw.shape[1]:+d}")


if __name__ == "__main__":
    main()
