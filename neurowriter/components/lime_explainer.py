import numpy as np
from ..config import settings
from ..domain import Explanation, LimeFeature, Prediction, ProcessedEEG
from .inference import CNNInferenceComponent


class LimeExplainabilityComponent:
    """LIME-only model-agnostic explanations for channel/segment features."""

    def explain(self, data: ProcessedEEG, prediction: Prediction, features: np.ndarray,
                model: CNNInferenceComponent) -> Explanation:
        n_channels = len(data.channel_names)
        names = ([f"{c} RMS" for c in data.channel_names] +
                 [f"{c} line length" for c in data.channel_names] +
                 [f"{c} peak amplitude" for c in data.channel_names])
        background = features
        if len(background) < 4:
            rng = np.random.default_rng(42)
            center = np.mean(features, axis=0, keepdims=True)
            synthetic = center + rng.normal(0, 0.05, (4, features.shape[1]))
            background = np.vstack([features, synthetic])
        segment_index = int(np.argmax(prediction.segment_probabilities))
        # LIME: perturb the local instance, weight samples by proximity, and fit
        # an interpretable weighted ridge surrogate to the black-box probability.
        rng = np.random.default_rng(42)
        instance = features[segment_index].astype(float)
        scale = np.maximum(np.std(background, axis=0), .05)
        samples = np.tile(instance, (settings.lime_samples, 1))
        replace = rng.random(samples.shape) < .5
        donors = background[rng.integers(0, len(background), settings.lime_samples)]
        noise = rng.normal(0, scale * .08, samples.shape)
        samples = np.where(replace, donors + noise, samples)
        samples[0] = instance
        distances = np.sqrt(np.mean(((samples - instance) / scale) ** 2, axis=1))
        weights = np.exp(-(distances ** 2) / (.75 ** 2))
        target = model.predict_probabilities(samples)[:, 1]
        design = np.column_stack([np.ones(len(samples)), (samples - instance) / scale])
        weighted_design = design * np.sqrt(weights)[:, None]
        weighted_target = target * np.sqrt(weights)
        ridge = np.eye(design.shape[1]) * 1e-3; ridge[0, 0] = 0
        coefficients = np.linalg.solve(weighted_design.T @ weighted_design + ridge,
                                       weighted_design.T @ weighted_target)[1:]
        feature_ids = np.argsort(np.abs(coefficients))[-min(8, len(coefficients)):][::-1]
        mapped = []
        for feature_id in feature_ids:
            weight = coefficients[feature_id]
            channel = data.channel_names[feature_id % n_channels]
            mapped.append(LimeFeature(names[feature_id], float(weight), channel, segment_index))
        mapped.sort(key=lambda item: abs(item.weight), reverse=True)
        highlighted = np.argsort(prediction.segment_probabilities)[-min(3, len(prediction.segment_probabilities)):][::-1].tolist()
        channels = list(dict.fromkeys(x.channel for x in mapped[:3]))
        start = segment_index * data.segment_seconds
        summary = (
            f"LIME identified {', '.join(channels)} as the strongest local contributors around "
            f"{start:.0f}-{start + data.segment_seconds:.0f} seconds. Positive weights support the "
            "epileptic class; negative weights oppose it."
        )
        return Explanation("LIME", summary, mapped, highlighted)
