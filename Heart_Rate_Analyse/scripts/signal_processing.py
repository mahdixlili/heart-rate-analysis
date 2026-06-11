"""Signal processing: contact detection, POS rPPG, filtering."""

import numpy as np
from scipy import signal as sp_signal
from typing import Optional


# ── Finger / face contact detection ──────────────────────────────────────────

# def detect_contact(channels: dict[str, np.ndarray], var_threshold: float = 5.0) -> np.ndarray:
#     """Return boolean mask: True where valid skin contact is detected."""
#     stacked = np.column_stack(list(channels.values()))
#     variance = np.var(stacked, axis=1)
#     # rolling std over 30-sample window
#     kernel = np.ones(30) / 30
#     smooth_var = np.convolve(variance, kernel, mode="same")
#     return smooth_var > var_threshold
#

# ── Bandpass filter ───────────────────────────────────────────────────────────

def bandpass_filter(sig: np.ndarray, fs: float,
                    low: float = 0.67, high: float = 3.0, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    low_n, high_n = low / nyq, high / nyq
    low_n = max(1e-4, min(low_n, 0.999))
    high_n = max(1e-4, min(high_n, 0.999))
    b, a = sp_signal.butter(order, [low_n, high_n], btype="band")
    return sp_signal.filtfilt(b, a, sig)


# ── Detrend + Z-score ─────────────────────────────────────────────────────────

def preprocess_channel(sig: np.ndarray, fs: float) -> np.ndarray:
    """detrend → z-score → bandpass."""
    detrended = sp_signal.detrend(sig)
    std = detrended.std()
    if std < 1e-10:
        return detrended
    z = (detrended - detrended.mean()) / std
    return bandpass_filter(z, fs)


# ── POS algorithm (Wang et al. 2017) ─────────────────────────────────────────

def pos_algorithm(rgb: np.ndarray) -> np.ndarray:
    """
    rgb: (N, 3) float array [R, G, B] normalised by mean.
    Returns 1-D rPPG signal.
    """
    # temporal normalisation
    mean_rgb = rgb.mean(axis=0, keepdims=True)
    mean_rgb = np.where(mean_rgb == 0, 1e-8, mean_rgb)
    Cn = rgb / mean_rgb          # (N, 3)

    # projection matrix
    P = np.array([[0, 1, -1],
                  [-2, 1, 1]], dtype=np.float64)   # (2, 3)

    S = (P @ Cn.T)# (2, N)
    # tune alpha
    std0, std1 = S[0].std(), S[1].std()
    alpha = std0 / (std1 + 1e-8)
    h = S[0] + alpha * S[1]
    return h


def windowed_pos(rgb: np.ndarray, fs: float,
                 win_len: float = 1.6, step: float = None) -> np.ndarray:
    """Windowed POS with overlap-add."""
    N = len(rgb)
    W = int(win_len * fs)
    W = max(W, 2)
    step = step or W // 2
    output = np.zeros(N)
    weight = np.zeros(N)
    window = np.hanning(W)

    for start in range(0, N - W + 1, step):
        seg = rgb[start:start + W].astype(np.float64)
        h = pos_algorithm(seg) * window
        output[start:start + W] += h
        weight[start:start + W] += window

    mask = weight > 0
    output[mask] /= weight[mask]
    return output


# ── SNR per channel ───────────────────────────────────────────────────────────

def channel_snr(sig: np.ndarray, fs: float,
                hr_low: float = 0.67, hr_high: float = 3.0) -> float:
    freqs, psd = sp_signal.welch(sig, fs=fs, nperseg=min(256, len(sig)))
    hr_mask = (freqs >= hr_low) & (freqs <= hr_high)
    signal_power = psd[hr_mask].sum()
    noise_power = psd[~hr_mask].sum()
    if noise_power < 1e-12:
        return 0.0
    return 10 * np.log10(signal_power / noise_power)


def select_best_channel(channels: dict[str, np.ndarray], fs: float) -> tuple[str, np.ndarray]:
    """Return channel name and signal with highest SNR."""
    best = max(channels.items(), key=lambda kv: channel_snr(kv[1], fs))
    return best


# ── Full pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    channels: dict[str, np.ndarray],
    fs: float,
    color_space: str = "RGB",
    use_windowed_pos: bool = True,
    win_len: float = 16.0,
    step: Optional[float] = None,
    last_n_seconds: Optional[float] = None,
) -> dict:
    """
    Returns dict with keys: rppg, contact_mask, best_channel, preprocessed_channels
    """
    # optionally trim to last N seconds
    n_total = len(next(iter(channels.values())))
    if last_n_seconds is not None:
        n_keep = min(n_total, int(last_n_seconds * fs))
        channels = {k: v[-n_keep:] for k, v in channels.items()}

    # contact_mask = detect_contact(channels)

    # preprocess each channel
    processed = {k: preprocess_channel(v, fs) for k, v in channels.items()}

    if color_space == "RGB":
        n = len(next(iter(processed.values())))

        rgb = np.column_stack([
            processed.get("R", np.zeros(n)),
            processed.get("G", np.zeros(n)),
            processed.get("B", np.zeros(n))
        ])
        if use_windowed_pos:
            rppg = windowed_pos(rgb, fs, win_len=min(win_len, len(rgb)/fs - 0.1))
        else:
            rppg = pos_algorithm(rgb)
        rppg = bandpass_filter(rppg, fs)
    else:
        # for YUV use Y channel (luminance carries most rPPG info)
        best_name, _ = select_best_channel(processed, fs)
        rppg = processed[best_name]

    best_name, _ = select_best_channel(processed, fs)

    return {
        "rppg": rppg,
        "best_channel": best_name,
        "preprocessed_channels": processed,
    }