from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np


@dataclass
class EEGData:
    signals: np.ndarray
    channel_names: list[str]
    sampling_rate: float
    duration_seconds: float


@dataclass
class ProcessedEEG:
    segments: np.ndarray
    channel_names: list[str]
    sampling_rate: float
    segment_seconds: float


@dataclass
class Prediction:
    label: str
    confidence: float
    segment_probabilities: list[float]
    predicted_at: datetime


@dataclass
class LimeFeature:
    feature: str
    weight: float
    channel: str
    segment_index: int


@dataclass
class Explanation:
    method: str
    summary: str
    important_features: list[LimeFeature]
    highlighted_segments: list[int]


@dataclass
class AnalysisBundle:
    prediction: Prediction
    explanation: Explanation
    recording_path: Path

