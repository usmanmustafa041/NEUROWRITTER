import numpy as np
from lime.lime_tabular import LimeTabularExplainer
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
        explainer = LimeTabularExplainer(
            background, feature_names=names, class_names=["non-epileptic", "epileptic"],
            mode="classification", discretize_continuous=True, random_state=42,
        )
        segment_index = int(np.argmax(prediction.segment_probabilities))
        exp = explainer.explain_instance(
            features[segment_index], model.predict_probabilities,
            num_features=min(8, features.shape[1]), num_samples=settings.lime_samples,
        )
        mapped = []
        for feature_id, weight in exp.local_exp[1]:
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
