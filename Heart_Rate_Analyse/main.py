"""
Heart Rate Analysis System — CLI entry point.

Usage:
    python scripts/main.py --file data/RGBA_640x480_crop128_30fps.txt
    python scripts/main.py --all
    python scripts/main.py --all --lang fa --mode partial --workers 4
"""

import argparse
import time
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import traceback

# allow running as script from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.loader import load_file
from scripts.signal_processing import run_pipeline
from scripts.feature_extraction import extract_features
from scripts.quality import compute_quality_score, spectral_analysis
from scripts.reporter import save_report


DATA_DIR   = Path("data")
REPORT_DIR = Path("reports")


def analyse_file(
    filepath: Path,
    mode: str = "full",
    lang: str = "en",
    last_n: float = None,
    win_len: float = 16.0,
) -> dict:
    t0 = time.perf_counter()

    sd = load_file(filepath, mode=mode)
    pipeline = run_pipeline(
        sd.channels, sd.fps,
        color_space=sd.color_space,
        last_n_seconds=last_n,
        win_len=win_len,
    )

    rppg = pipeline["rppg"]
    timestamps = sd.timestamps[:len(rppg)]

    features = extract_features(rppg, sd.fps, timestamps)
    quality  = compute_quality_score(rppg, sd.fps, features)

    stem = Path(filepath).stem
    pdf_path, png_path = save_report(
        REPORT_DIR / f"{stem}.pdf",
        filename=sd.filename,
        timestamps=timestamps,
        rppg=rppg,
        features=features,
        quality=quality,
        processed_channels=pipeline["preprocessed_channels"],
        fps=sd.fps,
        language=lang,
    )

    elapsed = time.perf_counter() - t0
    result = {
        "file": sd.filename,
        "color_space": sd.color_space,
        "fps": round(sd.fps, 2),
        "duration_sec": features["duration_sec"],
        "mean_bpm": features["mean_bpm"],
        "dominant_bpm": quality["dominant_bpm"],
        "rmssd_ms": features["rmssd"],
        "sdnn_ms": features["sdnn"],
        "q_score": quality["q_score"],
        "n_peaks": features["n_peaks"],
        "valid_peak_ratio": round(features["valid_peak_ratio"], 3),
        "processing_time_s": round(elapsed, 3),
        "rows_per_sec": round(sd.meta["rows"] / elapsed, 0),
        "report_pdf": str(pdf_path),
        "report_png": str(png_path),
    }
    return result


def _worker(args):
    return analyse_file(*args)


def main():
    # اگر هیچ آرگومانی داده نشد، از کاربر بپرس
    if len(sys.argv) == 1:
        file_path = input("مسیر فایل CSV را وارد کنید: ").strip()
        if file_path:
            sys.argv.extend(["--file", file_path])
        else:
            print("هیچ فایلی وارد نشد.")
            return


    parser = argparse.ArgumentParser(
        description="Heart Rate Analysis System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--file",    type=str,   help="Single file path")
    parser.add_argument("--all",     action="store_true", help="Process all files in data/")
    parser.add_argument("--mode",    type=str,   default="full",
                        choices=["full", "partial", "chunked"])
    parser.add_argument("--lang",    type=str,   default="en", choices=["en", "fa"])
    parser.add_argument("--last",    type=float, default=None,
                        help="Analyse only last N seconds")
    parser.add_argument("--win_len", type=float, default=16.0,
                        help="POS window length in seconds")
    parser.add_argument("--workers", type=int,   default=1,
                        help="Parallel worker processes")
    parser.add_argument("--out_json", type=str,  default=None,
                        help="Save summary JSON to path")
    args = parser.parse_args()

    files: list[Path] = []
    if args.file:
        files = [Path(args.file)]
    elif args.all:
        files = sorted(DATA_DIR.glob("*.txt"))
    else:
        parser.print_help()
        sys.exit(0)

    if not files:
        print("No .txt files found in data/")
        sys.exit(1)

    REPORT_DIR.mkdir(exist_ok=True)

    task_args = [(f, args.mode, args.lang, args.last, args.win_len) for f in files]

    results = []
    t_total = time.perf_counter()

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(_worker, a): a[0] for a in task_args}
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                    results.append(r)
                    _print_result(r)
                except Exception as e:
                    print(f"  ERROR {futures[fut].name}: {e}")
    else:
        for a in task_args:
            try:
                r = analyse_file(*a)
                results.append(r)
                _print_result(r)


            except Exception as e:
                print(f"  ERROR {a[0].name}: {e}")
                traceback.print_exc()

    total_elapsed = time.perf_counter() - t_total
    print(f"\n{'='*60}")
    print(f"Processed {len(results)}/{len(files)} files in {total_elapsed:.2f}s")
    print(f"Reports saved to: {REPORT_DIR.resolve()}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2))
        print(f"Summary saved to: {args.out_json}")

def _print_result(r: dict):
    print(
        f"\n[{r['color_space']}] {r['file']}\n"
        f"  BPM: {r['mean_bpm']}  (spectral: {r['dominant_bpm']})\n"
        f"  HRV RMSSD: {r['rmssd_ms']} ms  SDNN: {r['sdnn_ms']} ms\n"
        f"  Q-Score: {r['q_score']}/100  |  Peaks: {r['n_peaks']}  "
        f"VPR: {r['valid_peak_ratio']:.1%}\n"
        f"  Time: {r['processing_time_s']}s  "
        f"({r['rows_per_sec']:.0f} rows/s)"
    )


if __name__ == "__main__":
    main()
