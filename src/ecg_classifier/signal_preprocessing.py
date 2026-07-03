
import numpy as np
from scipy.signal import butter, sosfiltfilt


def highpass_filter(signal, cutoff=0.05, fs=500, order=3):
    sos = butter(order, cutoff, btype='highpass', fs=fs, output='sos')
    if signal.ndim == 1:
        return sosfiltfilt(sos, signal).astype(np.float32)
    return np.array(
        [sosfiltfilt(sos, signal[i]) for i in range(signal.shape[0])],
        dtype=np.float32
    )


def robust_normalize(signal, method="mad", clip_sigma=10.0, per_lead=True):
    signal = np.asarray(signal)

    def _scale(centered_abs):
        if method == "mad":
            return float(np.median(centered_abs) * 1.4826)
        if method == "percentile":
            return float(np.percentile(centered_abs, 99))
        raise ValueError(f"Unknown method: {method}")

    if per_lead:
        normalized = np.zeros_like(signal, dtype=np.float32)
        for i in range(signal.shape[0]):
            lead = signal[i].astype(np.float64)
            centered = lead - np.median(lead)
            scale = _scale(np.abs(centered))
            if scale < 1e-8:
                scale = 1.0
            normalized[i] = np.clip(centered / scale, -clip_sigma, clip_sigma).astype(np.float32)
        return normalized

    arr = signal.astype(np.float64)
    centered = arr - np.median(arr)
    scale = _scale(np.abs(centered))
    if scale < 1e-8:
        scale = 1.0
    return np.clip(centered / scale, -clip_sigma, clip_sigma).astype(np.float32)


def preprocess_signal(ecg_12leads, fs=500, highpass_cutoff=0.05,
                      norm_method="mad", clip_sigma=10.0, per_lead=True):
    signal = ecg_12leads.astype(np.float32)
    signal = highpass_filter(signal, cutoff=highpass_cutoff, fs=fs)
    signal = robust_normalize(signal, method=norm_method, clip_sigma=clip_sigma,
                              per_lead=per_lead)
    return signal
