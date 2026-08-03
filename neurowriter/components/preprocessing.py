from pathlib import Path
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from ..config import settings
from ..domain import EEGData, ProcessedEEG


class EEGPreprocessingComponent:
    """Reads EDF, band-pass filters, resamples, normalizes, and windows EEG."""

    def load(self, path: Path) -> EEGData:
        try:
            import pyedflib
            reader = pyedflib.EdfReader(str(path))
            try:
                names = reader.getSignalLabels()
                rates = np.asarray(reader.getSampleFrequencies(), dtype=float)
                target_rate = float(np.min(rates))
                channels = []
                for i, rate in enumerate(rates):
                    signal = reader.readSignal(i).astype(np.float32)
                    if rate != target_rate:
                        signal = resample_poly(signal, int(target_rate), int(rate)).astype(np.float32)
                    channels.append(signal)
                length = min(map(len, channels))
                signals = np.stack([x[:length] for x in channels])
                return EEGData(signals, list(names), target_rate, length / target_rate)
            finally:
                reader.close()
        except Exception as exc:
            raise ValueError("Selected EDF file is corrupted or could not be read.") from exc

    def preprocess(self, eeg: EEGData) -> ProcessedEEG:
        rate = eeg.sampling_rate
        low = settings.highpass_hz
        high = min(settings.lowpass_hz, rate / 2 - 0.5)
        if high <= low:
            raise ValueError("EEG sampling rate is too low for preprocessing.")
        sos = butter(4, [low, high], btype="bandpass", fs=rate, output="sos")
        filtered = sosfiltfilt(sos, eeg.signals, axis=1).astype(np.float32)
        if rate != settings.target_frequency:
            filtered = resample_poly(filtered, settings.target_frequency, int(rate), axis=1).astype(np.float32)
            rate = float(settings.target_frequency)
        median = np.median(filtered, axis=1, keepdims=True)
        scale = np.median(np.abs(filtered - median), axis=1, keepdims=True) * 1.4826
        normalized = (filtered - median) / np.maximum(scale, 1e-6)
        width = int(settings.segment_seconds * rate)
        count = normalized.shape[1] // width
        if count < 1:
            raise ValueError(f"EEG recording must contain at least {settings.segment_seconds} seconds of data.")
        segments = normalized[:, :count * width].reshape(normalized.shape[0], count, width).transpose(1, 0, 2)
        return ProcessedEEG(segments, eeg.channel_names, rate, settings.segment_seconds)

