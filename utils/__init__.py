# Lazy re-exports: importing utils.images (used by the provenance tools) must not pull in torch.
_EXPORTS = {
    "InputValidator": "utils.validator", "ValidationError": "utils.validator",
    "QualityMetrics": "utils.metrics", "ProgressBar": "utils.progress",
}


def __getattr__(name):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'utils' has no attribute {name!r}")
