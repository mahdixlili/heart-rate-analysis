"""Heart rate and HRV feature extraction."""

import numpy as np
from scipy import signal as sp_signal
from scipy.ndimage import uniform_filter1d
from typing import Optional


def detect_peaks(sig: np.ndarray, fs: float,
                 min_bpm: float = 40, max_bpm: float = 180) -> np.ndarray:
    """Probabilistic peak detection with artifact rejection."""
    min_dist = int(fs * 60 / max_bpm)
    min_dist = max(min_dist, 1)

    # adaptive height threshold (75th percentile)
    height = np.percentile(sig, 75)
    peaks, props = sp_signal.find_peaks(
        sig,
        distance=min_dist,
        height=height,
        prominence = 0.1 * np.ptp(sig) if np.ptp(sig) > 0 else None
    )

    # reject physiologically implausible intervals
    if len(peaks) > 1:
        rr = np.diff(peaks) / fs * 1000  # ms
        valid_rr = (rr >= 60000 / max_bpm) & (rr <= 60000 / min_bpm)
        # keep peaks whose preceding RR is valid
        keep = np.ones(len(peaks), dtype=bool)
        for i, v in enumerate(valid_rr):
            if not v:
                keep[i + 1] = False
        peaks = peaks[keep]

    return peaks


def compute_bpm(peaks: np.ndarray, fs: float, n_samples: int) -> dict:
    if len(peaks) < 2:
        return {"mean_bpm": 0.0, "instantaneous_bpm": np.array([]),
                "valid_peak_ratio": 0.0}

    rr_samples = np.diff(peaks)
    rr_sec = rr_samples / fs
    inst_bpm = 60.0 / rr_sec
    mean_bpm = float(np.mean(inst_bpm))

    # valid peak ratio: peaks inside physiological range
    valid = (inst_bpm >= 40) & (inst_bpm <= 180)
    valid_peak_ratio = float(valid.sum() / len(inst_bpm))

    return {
        "mean_bpm": round(mean_bpm, 2),
        "instantaneous_bpm": inst_bpm[valid],
        "valid_peak_ratio": valid_peak_ratio,
    }


def compute_hrv(peaks: np.ndarray, fs: float) -> dict:
    if len(peaks) < 3:
        return {"rmssd": 0.0, "sdnn": 0.0, "cv": 0.0, "nn_intervals": np.array([])}

    rr_ms = np.diff(peaks) / fs * 1000.0
    diff_rr = np.diff(rr_ms)
    rmssd = float(np.sqrt(np.mean(diff_rr ** 2)))
    sdnn = float(np.std(rr_ms))
    cv = float(sdnn / np.mean(rr_ms)) if np.mean(rr_ms) > 0 else 0.0

    return {"rmssd": round(rmssd, 2), "sdnn": round(sdnn, 2),
            "cv": round(cv, 4), "nn_intervals": rr_ms}


def extract_features(rppg: np.ndarray, fs: float, timestamps: np.ndarray) -> dict:
    peaks = detect_peaks(rppg, fs)
    bpm_info = compute_bpm(peaks, fs, len(rppg))
    hrv_info = compute_hrv(peaks, fs)
    duration = timestamps[-1] - timestamps[0] if len(timestamps) > 1 else 0.0

    return {
        "peaks": peaks,
        "duration_sec": round(float(duration), 2),
        "n_peaks": len(peaks),
        **bpm_info,
        **hrv_info,
    }
