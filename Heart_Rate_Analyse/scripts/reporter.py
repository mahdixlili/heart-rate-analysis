"""PDF report generator with Persian/English bilingual support."""

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
from datetime import datetime


# ── Language strings ──────────────────────────────────────────────────────────

LABELS = {
    "en": {
        "title": "Heart Rate Analysis Report",
        "file": "File", "duration": "Duration (s)", "fps": "FPS",
        "bpm": "Mean BPM", "rmssd": "HRV-RMSSD (ms)", "sdnn": "SDNN (ms)",
        "q_score": "Quality Score", "peaks": "Detected Peaks",
        "dom_bpm": "Dominant BPM (spectral)",
        "sec_plot": "Preprocessed rPPG Signal",
        "sec_psd": "Power Spectral Density",
        "sec_hist": "RR-Interval Distribution",
        "sec_dashboard": "Quality Metrics",
        "band_hr": "HR Band (0.67–3 Hz)",
        "band_motion": "Motion Band (0.1–0.67 Hz)",
        "band_noise": "Noise Band (3–10 Hz)",
    },
    "fa": {
        "title": "گزارش تحلیل ضربان قلب",
        "file": "فایل", "duration": "مدت (ثانیه)", "fps": "FPS",
        "bpm": "ضربان متوسط (BPM)", "rmssd": "HRV-RMSSD (ms)", "sdnn": "SDNN (ms)",
        "q_score": "امتیاز کیفیت", "peaks": "پیک‌های شناسایی‌شده",
        "dom_bpm": "BPM غالب (طیفی)",
        "sec_plot": "سیگنال rPPG پیش‌پردازش‌شده",
        "sec_psd": "چگالی طیف توان",
        "sec_hist": "توزیع فاصله RR",
        "sec_dashboard": "معیارهای کیفیت",
        "band_hr": "باند ضربان (0.67–3 Hz)",
        "band_motion": "باند حرکت (0.1–0.67 Hz)",
        "band_noise": "باند نویز (3–10 Hz)",
    },
}


def _make_report(
    filename: str,
    timestamps: np.ndarray,
    rppg: np.ndarray,
    features: dict,
    quality: dict,
    processed_channels: dict,
    fps: float,
    language: str = "en",
) -> plt.Figure:
    L = LABELS.get(language, LABELS["en"])
    fig = plt.figure(figsize=(14, 18))
    fig.patch.set_facecolor("#0f1117")
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35)

    color_text = "white"
    color_accent = "#00d4ff"
    color_grid = "#2a2a3e"

    def _style_ax(ax):
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors=color_text, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(color_grid)

    # ── Title & metadata ──────────────────────────────────────────────────────
    fig.text(0.5, 0.97, L["title"], ha="center", va="top",
             color=color_accent, fontsize=16, fontweight="bold")

    meta_lines = [
        f"{L['file']}: {filename}",
        f"{L['duration']}: {features['duration_sec']}s  |  {L['fps']}: {fps:.1f}",
        f"{L['bpm']}: {features['mean_bpm']}  |  {L['dom_bpm']}: {quality['dominant_bpm']}",
        f"{L['rmssd']}: {features['rmssd']} ms  |  {L['sdnn']}: {features['sdnn']} ms",
        f"{L['q_score']}: {quality['q_score']}/100  |  {L['peaks']}: {features['n_peaks']}",
    ]
    fig.text(0.5, 0.945, "\n".join(meta_lines), ha="center", va="top",
             color=color_text, fontsize=8, linespacing=1.6,
             family="monospace")

    t = timestamps[:len(rppg)]

    # ── Panel 1: rPPG signal ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    _style_ax(ax1)
    ax1.plot(t, rppg, color=color_accent, lw=0.8, label="rPPG")
    peaks = features.get("peaks", np.array([]))
    if len(peaks):
        ax1.scatter(t[peaks[peaks < len(t)]], rppg[peaks[peaks < len(rppg)]],
                    color="red", s=20, zorder=5, label="peaks")
    ax1.set_xlabel("Time (s)", color=color_text, fontsize=8)
    ax1.set_ylabel("Amplitude", color=color_text, fontsize=8)
    ax1.set_title(L["sec_plot"], color=color_accent, fontsize=10)
    ax1.legend(fontsize=7, facecolor="#1a1a2e", labelcolor=color_text)

    # ── Panel 2: PSD ──────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    _style_ax(ax2)
    freqs, psd = quality["freqs"], quality["psd"]
    ax2.semilogy(freqs, psd, color="#ff6b6b", lw=0.9)
    ax2.axvspan(0.67, 3.0, alpha=0.15, color="green", label=L["band_hr"])
    ax2.axvspan(0.10, 0.67, alpha=0.10, color="yellow", label=L["band_motion"])
    ax2.axvspan(3.0, 10.0, alpha=0.08, color="red", label=L["band_noise"])
    ax2.set_xlim(0, 10)
    ax2.set_xlabel("Frequency (Hz)", color=color_text, fontsize=8)
    ax2.set_ylabel("PSD", color=color_text, fontsize=8)
    ax2.set_title(L["sec_psd"], color=color_accent, fontsize=10)
    ax2.legend(fontsize=6, facecolor="#1a1a2e", labelcolor=color_text)

    # ── Panel 3: RR histogram ─────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    _style_ax(ax3)
    nn = features.get("nn_intervals", np.array([]))
    if len(nn) > 1:
        ax3.hist(nn, bins=min(30, len(nn)), color="#a29bfe", edgecolor="#1a1a2e")
    ax3.set_xlabel("RR Interval (ms)", color=color_text, fontsize=8)
    ax3.set_ylabel("Count", color=color_text, fontsize=8)
    ax3.set_title(L["sec_hist"], color=color_accent, fontsize=10)

    # ── Panel 4: channel signals ──────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, :])
    _style_ax(ax4)
    colors_ch = {"R": "#ff4757", "G": "#2ed573", "B": "#1e90ff",
                 "Y": "#ffd32a", "U": "#0fbcf9", "V": "#f53b57"}
    for ch_name, ch_sig in processed_channels.items():
        c = t[:len(ch_sig)]
        ax4.plot(c, ch_sig, color=colors_ch.get(ch_name, "white"),
                 lw=0.6, label=ch_name, alpha=0.85)
    ax4.set_xlabel("Time (s)", color=color_text, fontsize=8)
    ax4.set_ylabel("Normalised Amplitude", color=color_text, fontsize=8)
    ax4.set_title("Preprocessed Channels", color=color_accent, fontsize=10)
    ax4.legend(fontsize=7, facecolor="#1a1a2e", labelcolor=color_text)

    # ── Panel 5: Quality dashboard ────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[3, 0])
    _style_ax(ax5)
    components = {
        "SNR": quality["snr_score"],
        "CV": quality["cv_score"],
        "VPR": quality["vpr_score"],
        "Dist": quality["dist_score"],
    }
    bars = ax5.bar(list(components.keys()), list(components.values()),
                   color=["#00d4ff", "#a29bfe", "#2ed573", "#ffd32a"])
    ax5.set_ylim(0, 45)
    ax5.set_ylabel("Component Score", color=color_text, fontsize=8)
    ax5.set_title(f"{L['sec_dashboard']}  |  Total: {quality['q_score']}/100",color=color_accent, fontsize=10)
    for bar, val in zip(bars, components.values()):
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1f}", ha="center", color=color_text, fontsize=8)

    # ── Panel 6: Band power pie ───────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[3, 1])
    _style_ax(ax6)
    sizes = [quality["power_hr"], quality["power_motion"], quality["power_noise"]]
    labels_pie = [L["band_hr"], L["band_motion"], L["band_noise"]]
    ax6.pie(sizes, labels=labels_pie, autopct="%1.1f%%",
            colors=["#2ed573", "#ffd32a", "#ff4757"],
            textprops={"color": color_text, "fontsize": 7})

    # timestamp footer
    fig.text(0.99, 0.01, f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
             ha="right", color="#555577", fontsize=7)

    return fig


def save_report(
    output_path: str | Path,
    filename: str,
    timestamps: np.ndarray,
    rppg: np.ndarray,
    features: dict,
    quality: dict,
    processed_channels: dict,
    fps: float,
    language: str = "en",
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = _make_report(filename, timestamps, rppg, features,
                       quality, processed_channels, fps, language)
    with PdfPages(str(output_path)) as pdf:
        pdf.savefig(
            fig,
            bbox_inches="tight",
            facecolor=fig.get_facecolor()
        )

    plt.close(fig)

    # also save PNG preview
    png_path = output_path.with_suffix(".png")
    fig2 = _make_report(filename, timestamps, rppg, features,
                        quality, processed_channels, fps, language)
    fig2.savefig(str(png_path), dpi=150, bbox_inches="tight",
                 facecolor=fig2.get_facecolor())
    plt.close(fig2)

    return output_path, png_path
