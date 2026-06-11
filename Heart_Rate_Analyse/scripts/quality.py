"""Composite quality score and spectral analysis."""

import numpy as np
from scipy import signal as sp_signal


BAND_HR     = (0.67, 3.0)
BAND_MOTION = (0.10, 0.67)
BAND_NOISE  = (3.0,  10.0)


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> float:
    mask = (freqs >= low) & (freqs <= high)
    return float(psd[mask].sum())


def spectral_analysis(rppg: np.ndarray, fs: float) -> dict:
    nperseg = min(512, len(rppg))
    freqs, psd = sp_signal.welch(rppg, fs=fs, nperseg=nperseg)

    p_hr     = band_power(freqs, psd, *BAND_HR)
    p_motion = band_power(freqs, psd, *BAND_MOTION)
    p_noise  = band_power(freqs, psd, *BAND_NOISE)
    p_total  = psd.sum() + 1e-12

    # dominant frequency in HR band
    hr_mask = (freqs >= BAND_HR[0]) & (freqs <= BAND_HR[1])
    dom_freq = float(freqs[hr_mask][np.argmax(psd[hr_mask])]) if hr_mask.any() else 0.0

    return {
        "freqs": freqs, "psd": psd,
        "power_hr": p_hr, "power_motion": p_motion, "power_noise": p_noise,
        "power_ratio_hr": p_hr / p_total,
        "dominant_freq_hz": dom_freq,
        "dominant_bpm": round(dom_freq * 60, 1),
    }


def compute_quality_score(
    rppg: np.ndarray,
    fs: float,
    features: dict,
) -> dict:
    spec = spectral_analysis(rppg, fs)

    # 1. bandwidth-corrected SNR (0-40)
    p_total = spec["power_hr"] + spec["power_motion"] + spec["power_noise"] + 1e-12
    bw_snr = spec["power_hr"] / p_total
    snr_score = min(40.0, bw_snr * 40.0 / 0.8)   # 80% HR power → full score

    # 2. interval CV score (0-25): lower CV = better
    cv = features.get("cv", 1.0)
    cv_score = max(0.0, 25.0 * (1 - min(cv / 0.25, 1.0)))

    # 3. valid peak ratio score (0-20)
    vpr = features.get("valid_peak_ratio", 0.0)
    vpr_score = vpr * 20.0

    # 4. spectral distribution score (0-15)
    noise_ratio = spec["power_noise"] / p_total
    dist_score = max(0.0, 15.0 * (1 - noise_ratio / 0.3))

    total = snr_score + cv_score + vpr_score + dist_score

    return {
        "q_score": round(min(total, 100.0), 1),
        "snr_score": round(snr_score, 2),
        "cv_score": round(cv_score, 2),
        "vpr_score": round(vpr_score, 2),
        "dist_score": round(dist_score, 2),
        **spec,
    }
