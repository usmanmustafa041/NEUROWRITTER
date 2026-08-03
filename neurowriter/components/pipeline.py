from pathlib import Path
from ..domain import AnalysisBundle
from .inference import CNNInferenceComponent
from .lime_explainer import LimeExplainabilityComponent
from .preprocessing import EEGPreprocessingComponent


class AnalysisPipeline:
    def __init__(self, preprocessing: EEGPreprocessingComponent, inference: CNNInferenceComponent,
                 explainer: LimeExplainabilityComponent) -> None:
        self.preprocessing = preprocessing
        self.inference = inference
        self.explainer = explainer

    def run(self, path: Path) -> AnalysisBundle:
        raw = self.preprocessing.load(path)
        processed = self.preprocessing.preprocess(raw)
        prediction, features = self.inference.predict(processed)
        explanation = self.explainer.explain(processed, prediction, features, self.inference)
        return AnalysisBundle(prediction, explanation, path)

