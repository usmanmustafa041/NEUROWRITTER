from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from ..domain import Prediction, ProcessedEEG


class CNNInferenceComponent:
    """Model boundary supporting bundled NumPy CNN weights or an external Keras model."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model = None
        self.numpy_weights: dict[str, np.ndarray] | None = None
        if model_path and Path(model_path).exists():
            if Path(model_path).suffix.lower() == ".npz":
                weights = np.load(model_path)
                self.numpy_weights = {name: weights[name] for name in weights.files}
            else:
                from tensorflow.keras.models import load_model
                self.model = load_model(model_path)

    def _features(self, segments: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(np.square(segments), axis=2))
        line_length = np.mean(np.abs(np.diff(segments, axis=2)), axis=2)
        peak = np.max(np.abs(segments), axis=2)
        return np.concatenate([rms, line_length, peak], axis=1)

    def predict_probabilities(self, flat_features: np.ndarray) -> np.ndarray:
        if self.numpy_weights is not None:
            w = self.numpy_weights
            model_input = flat_features
            if "feature_mean" in w and w["feature_mean"].shape[0] == flat_features.shape[1]:
                model_input = (flat_features - w["feature_mean"]) / np.maximum(w["feature_std"], 1e-6)
            windows = np.lib.stride_tricks.sliding_window_view(model_input, 3, axis=1)
            activation = np.maximum(0, np.einsum("nlk,fk->nlf", windows, w["conv_w"]) + w["conv_b"])
            pooled = activation.mean(axis=1)
            z = np.clip(pooled @ w["dense_w"] + float(w["dense_b"][0]), -20, 20)
            result = 1.0 / (1.0 + np.exp(-z))
        elif self.model is not None:
            result = np.asarray(self.model.predict(flat_features, verbose=0)).reshape(-1)
        else:
            # Emergency deterministic fallback used only if no model artifact exists.
            energy = np.mean(flat_features, axis=1)
            z = np.clip(0.85 * (energy - 1.05), -12, 12)
            result = 1.0 / (1.0 + np.exp(-z))
        result = np.clip(result, 1e-5, 1 - 1e-5)
        return np.column_stack([1 - result, result])

    @property
    def model_kind(self) -> str:
        if self.numpy_weights is not None:
            source = self.numpy_weights.get("source")
            if source is not None and str(source[0]) == "CHB-MIT":
                return "CHB-MIT pilot 1D CNN"
            return "trained synthetic 1D CNN"
        if self.model is not None:
            return "trained Keras model"
        return "untrained fallback scorer"

    def predict(self, data: ProcessedEEG) -> tuple[Prediction, np.ndarray]:
        features = self._features(data.segments)
        probabilities = self.predict_probabilities(features)[:, 1]
        overall = float(np.max(probabilities))
        threshold = float(self.numpy_weights.get("threshold", np.array([0.5]))[0]) if self.numpy_weights else 0.5
        positive = overall >= threshold
        prediction = Prediction(
            "Epileptic activity detected" if positive else "No epileptic activity detected",
            overall if positive else 1 - overall,
            probabilities.tolist(),
            datetime.now(timezone.utc),
        )
        return prediction, features
