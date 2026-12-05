import os as _os

# A HIP build records the ROCm release it was built with. It loads the HIP runtime
# from the ROCm Python packages when they are installed, and its version carries
# that release and the port revision as a local version label, as the wheel's does.
_rocm_build = None
try:
    with open(_os.path.join(_os.path.dirname(__file__), '_rocm_build.txt')) as _f:
        _rocm_build = '.'.join(_f.read().strip().split('.')[:2])
    del _f
except OSError:
    pass
if _rocm_build is not None:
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
if _rocm_build is not None:
    from ._rocm_revision import REVISION as _rocm_revision
    __version__ += '+rocm{}.amd{}'.format(_rocm_build, _rocm_revision)
    del _rocm_revision
del _rocm_build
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
