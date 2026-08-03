from pathlib import Path
import numpy as np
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
                        old_t = np.arange(len(signal)) / rate
                        new_t = np.arange(int(len(signal) * target_rate / rate)) / target_rate
                        signal = np.interp(new_t, old_t, signal).astype(np.float32)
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
        frequencies = np.fft.rfftfreq(eeg.signals.shape[1], d=1.0 / rate)
        spectrum = np.fft.rfft(eeg.signals, axis=1)
        spectrum[:, (frequencies < low) | (frequencies > high)] = 0
        filtered = np.fft.irfft(spectrum, n=eeg.signals.shape[1], axis=1).astype(np.float32)
        if rate != settings.target_frequency:
            old_t = np.arange(filtered.shape[1]) / rate
            new_t = np.arange(int(filtered.shape[1] * settings.target_frequency / rate)) / settings.target_frequency
            filtered = np.stack([np.interp(new_t, old_t, channel) for channel in filtered]).astype(np.float32)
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
