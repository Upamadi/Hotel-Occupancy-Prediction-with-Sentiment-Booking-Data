"""
Minimal pipeline tests — exercise the shared inference module end-to-end.

Run from the project root:

    pytest

The session-scoped ``bundle`` fixture trains the models on demand if the
joblib artifacts are missing, so a clean checkout passes without manual
setup.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import FEATURES, GB_MODEL_PATH, LR_MODEL_PATH, RF_MODEL_PATH  # noqa: E402
from predict import (  # noqa: E402
    ModelArtifactError,
    ModelBundle,
    _verify_consistency,
    load_bundle,
    predict_one,
)


SAMPLE_PAYLOAD = {
    "ADR": 200.0,
    "CancellationRate": 0.3,
    "MeanSentiment": 0.4,
    "ReviewCount": 5,
    "Sentiment_Lag1": 0.35,
    "HotelID": 1,
    "Month_of_year": 9,
    "OccupancyRate_Lag1": 0.55,
    "OccupancyRate_Lag2": 0.50,
    "OccupancyRate_Roll3": 0.52,
    "ReviewCount_Lag1": 4,
}


@pytest.fixture(scope="session")
def bundle() -> ModelBundle:
    if not all(p.exists() for p in (RF_MODEL_PATH, LR_MODEL_PATH, GB_MODEL_PATH)):
        subprocess.run(
            [sys.executable, "train.py"], cwd=PROJECT_ROOT, check=True
        )
    return load_bundle()


def test_load_bundle_returns_models_and_features(bundle: ModelBundle) -> None:
    assert bundle.rf is not None
    assert bundle.lr is not None
    assert bundle.gb is not None
    assert bundle.feature_order == FEATURES
    assert bundle.model_version


def test_predict_one_runs_on_sample_input(bundle: ModelBundle) -> None:
    result = predict_one(bundle, SAMPLE_PAYLOAD)
    assert 0.0 <= result.random_forest.clipped <= 1.0
    assert 0.0 <= result.linear_regression.clipped <= 1.0
    assert 0.0 <= result.gradient_boosting.clipped <= 1.0
    assert result.feature_order == FEATURES


def test_predict_one_is_deterministic(bundle: ModelBundle) -> None:
    first = predict_one(bundle, SAMPLE_PAYLOAD)
    second = predict_one(bundle, SAMPLE_PAYLOAD)
    assert first.random_forest.raw == pytest.approx(second.random_forest.raw)
    assert first.linear_regression.raw == pytest.approx(second.linear_regression.raw)
    assert first.gradient_boosting.raw == pytest.approx(second.gradient_boosting.raw)


def test_predict_one_is_name_based_not_positional(bundle: ModelBundle) -> None:
    """A reordered payload dict must produce the same prediction."""
    shuffled = {k: SAMPLE_PAYLOAD[k] for k in reversed(list(SAMPLE_PAYLOAD))}
    assert list(shuffled) != list(SAMPLE_PAYLOAD)
    a = predict_one(bundle, shuffled)
    b = predict_one(bundle, SAMPLE_PAYLOAD)
    assert a.random_forest.raw == pytest.approx(b.random_forest.raw)
    assert a.linear_regression.raw == pytest.approx(b.linear_regression.raw)
    assert a.gradient_boosting.raw == pytest.approx(b.gradient_boosting.raw)


def test_feature_mismatch_raises(bundle: ModelBundle) -> None:
    wrong_order = ["WRONG", "ORDER", "ADR", "CancellationRate", "X"]
    with pytest.raises(ModelArtifactError, match="Feature mismatch"):
        _verify_consistency(bundle.estimators, wrong_order, {})
