"""Experiment scripts: label-free representation screening and sensor-gap imputation benchmarks."""
# xgboost must be imported before torch: the reverse order segfaults on macOS
# (duplicate OpenMP runtimes). Harmless elsewhere.
try:
    import xgboost  # noqa: F401
except ImportError:
    pass
