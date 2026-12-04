import os as _os

# A HIP build loads the HIP runtime from the ROCm Python packages when they are installed.
if _os.path.exists(_os.path.join(_os.path.dirname(__file__), '_rocm_build.txt')):
    try:
        import rocm_sdk as _rocm_sdk
    except ImportError:
        pass
    else:
        _rocm_sdk.initialize_process(preload_shortnames=['amdhip64'])
        del _rocm_sdk
del _os

from .core import (
    FeaturesData, EFstrType, EShapCalcType, EFeaturesSelectionAlgorithm, EFeaturesSelectionGrouping,
    Pool, CatBoost, CatBoostClassifier, CatBoostRegressor, CatBoostRanker, CatBoostError, cv, sample_gaussian_process, train,
    sum_models, _have_equal_features, to_regressor, to_classifier, to_ranker, MultiRegressionCustomMetric,
    MultiRegressionCustomObjective, MultiTargetCustomMetric, MultiTargetCustomObjective
)  # noqa
from .version import VERSION as __version__  # noqa
__all__ = [
    'FeaturesData', 'EFstrType', 'EShapCalcType', 'EFeaturesSelectionAlgorithm', 'EFeaturesSelectionGrouping',
    'Pool', 'CatBoost', 'CatBoostClassifier', 'CatBoostRegressor', 'CatBoostRanker', 'CatBoostError', 'CatboostError',
    'cv', 'sample_gaussian_process', 'train', 'sum_models', '_have_equal_features',
    'to_regressor', 'to_classifier', 'to_ranker', 'MultiRegressionCustomMetric', 'MultiRegressionCustomObjective',
    'MultiTargetCustomMetric', 'MultiTargetCustomObjective'
]

# API compatibility alias.
CatboostError = CatBoostError

try:
    from .widget import MetricVisualizer, MetricsPlotter, XGBPlottingCallback, lgbm_plotting_callback  # noqa
    __all__.extend(['MetricVisualizer', 'MetricsPlotter', 'XGBPlottingCallback', 'lgbm_plotting_callback'])
except Exception:
    pass
