"""Estimators the fixed scripts build that scikit-learn does not ship as-is.

Kept out of ``scripts/train.py``: that file runs as ``__main__``, so a class defined there would be
pickled as ``__main__.<name>`` and ``scripts/predict.py`` could not load the saved model.
"""

from __future__ import annotations

from typing import Any

from sklearn.calibration import CalibratedClassifierCV


class CalibratedSVC(CalibratedClassifierCV):
    """Calibrated probabilities, but the SVC's own labels.

    ``CalibratedClassifierCV.predict`` takes the argmax of the calibrated probabilities, which undoes
    ``class_weight="balanced"`` on a rare class. With ``ensemble=False`` the one inner estimator is the
    SVC fitted on all rows, so its ``predict`` is exactly what an unwrapped SVC would say.
    """

    def predict(self, X: Any) -> Any:
        return self.calibrated_classifiers_[0].estimator.predict(X)
