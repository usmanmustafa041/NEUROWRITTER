from datetime import datetime, timezone
import numpy as np
import pytest
from neurowriter.components.inference import CNNInferenceComponent
from neurowriter.components.lime_explainer import LimeExplainabilityComponent
from neurowriter.components.preprocessing import EEGPreprocessingComponent
from neurowriter.domain import EEGData
from pathlib import Path


def sample_eeg(seconds=30, rate=128):
    rng = np.random.default_rng(7)
    signals = rng.normal(0, 1, (3, seconds * rate)).astype(np.float32)
    if seconds >= 11:
        signals[0, rate * 10:rate * 11] += 4 * np.sin(np.linspace(0, 40 * np.pi, rate))
    return EEGData(signals, ["F7", "T3", "T4"], rate, seconds)


def test_preprocessing_segments_and_normalizes():
    result = EEGPreprocessingComponent().preprocess(sample_eeg())
    assert result.segments.shape == (3, 3, 1280)
    assert np.isfinite(result.segments).all()


def test_inference_is_deterministic():
    processed = EEGPreprocessingComponent().preprocess(sample_eeg())
    component = CNNInferenceComponent()
    first, features = component.predict(processed)
    second, _ = component.predict(processed)
    assert first.segment_probabilities == second.segment_probabilities
    assert features.shape == (3, 9)


def test_lime_returns_local_feature_evidence():
    processed = EEGPreprocessingComponent().preprocess(sample_eeg())
    model = CNNInferenceComponent()
    prediction, features = model.predict(processed)
    result = LimeExplainabilityComponent().explain(processed, prediction, features, model)
    assert result.method == "LIME"
    assert result.important_features
    assert "LIME" in result.summary


def test_too_short_recording_is_rejected():
    with pytest.raises(ValueError, match="at least"):
        EEGPreprocessingComponent().preprocess(sample_eeg(seconds=5))


def test_bundled_trained_cnn_loads_and_predicts():
    artifact = Path(__file__).parents[1] / "models" / "synthetic_cnn.npz"
    model = CNNInferenceComponent(str(artifact))
    assert model.model_kind == "trained synthetic 1D CNN"
    probability = model.predict_probabilities(np.ones((2, 12)))
    assert probability.shape == (2, 2)
    assert np.allclose(probability.sum(axis=1), 1)
