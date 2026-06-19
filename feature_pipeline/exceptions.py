class FeaturePipelineError(Exception):
    pass


class TransformerNotFittedError(FeaturePipelineError):
    pass


class CyclicDependencyError(FeaturePipelineError):
    pass


class StepNotFoundError(FeaturePipelineError):
    pass


class ValidationError(FeaturePipelineError):
    pass


class SchemaViolationError(ValidationError):
    pass


class CacheError(FeaturePipelineError):
    pass


class RegistryError(FeaturePipelineError):
    pass


class DuplicateFeatureError(RegistryError):
    pass


class FeatureNotFoundError(RegistryError):
    pass
