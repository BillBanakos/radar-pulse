#!/usr/bin/env python3
"""Reproducible benchmark & ground-truth validation tool for RadarPulse.

Modes:
  1) Evaluate saved .npz recording(s) (with optional BR/HR references or oximeter CSV):
       python benchmark.py recording.npz --br-ref 15
       python benchmark.py recording.npz --br-ref 15 --hr-csv oximeter.csv --plot report.png

  2) Simultaneous 1-chirp vs 8-chirp coherent averaging A/B test (on identical captures):
       python benchmark.py --ab-sim
       python benchmark.py --ab-hw --duration 20

Oximeter CSV format (for synchronized heart-rate validation):
    time_s,hr_bpm
    10,76
    20,78
    ...
"""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

import fmcw_vitals as fv
import live_vitals as lv
from radio import PlutoRadio
from vitals_engine import LiveConfig, VitalsEngine, dechirp_capture_avg, load_recording


def evaluate_recording(path: str | Path, profile: str = "ideal",
                       br_ref: float | None = None, hr_ref: float | None = None,
                       hr_csv: str | Path | None = None) -> tuple[dict, list]:
    T, Z, chosen = load_recording(path, profile=profile)
    eng = VitalsEngine(LiveConfig())
    snaps = []
    for t_end in np.arange(1.0, float(T[-1]) + 1e-6, 1.0):
        m = T <= t_end
        if np.sum(m) >= 2:
            snaps.append(eng.update(T[m], Z[m]))

    counts = {}
    for s in snaps:
        counts[s.status] = counts.get(s.status, 0) + 1
    n = max(1, len(snaps))

    br_vals = np.array([s.br_bpm for s in snaps if s.br_bpm is not None], dtype=float)
    hr_vals = np.array([s.hr_bpm for s in snaps if s.hr_bpm is not None], dtype=float)
    mrads = np.array([s.phase_mrad for s in snaps if s.phase_mrad is not None], dtype=float)

    summary = dict(
        file=str(path),
        profile=chosen,
        duration_s=round(float(T[-1]), 1),
        updates=len(snaps),
        pct_ok=round(100.0 * counts.get("ok", 0) / n, 1),
        pct_moving=round(100.0 * counts.get("moving", 0) / n, 1),
        pct_breath_hold=round(100.0 * counts.get("breath_hold", 0) / n, 1),
        pct_no_person=round(100.0 * counts.get("no person", 0) / n, 1),
        br_mean=round(float(np.mean(br_vals)), 2) if len(br_vals) else None,
        br_std=round(float(np.std(br_vals)), 2) if len(br_vals) else None,
        br_max_err=round(float(np.max(np.abs(br_vals - br_ref))), 2) if (len(br_vals) and br_ref is not None) else None,
        hr_shown_updates=int(len(hr_vals)),
        hr_mean=round(float(np.mean(hr_vals)), 2) if len(hr_vals) else None,
        hr_max_err=round(float(np.max(np.abs(hr_vals - hr_ref))), 2) if (len(hr_vals) and hr_ref is not None) else None,
        median_mrad=round(float(np.median(mrads)), 2) if len(mrads) else None,
    )

    if hr_csv is not None:
        ox_t, ox_hr = [], []
        with open(hr_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ox_t.append(float(row["time_s"]))
                ox_hr.append(float(row["hr_bpm"]))
        ox_t, ox_hr = np.array(ox_t), np.array(ox_hr)
        errs_shown, errs_raw = [], []
        for s in snaps:
            if len(ox_t) and ox_t[0] <= s.timestamp_s <= ox_t[-1]:
                ref_h = float(np.interp(s.timestamp_s, ox_t, ox_hr))
                if s.hr_bpm is not None:
                    errs_shown.append(s.hr_bpm - ref_h)
                if s.hr_raw_bpm is not None:
                    errs_raw.append(s.hr_raw_bpm - ref_h)
        summary["oximeter_hr_mae_shown"] = round(float(np.mean(np.abs(errs_shown))), 2) if errs_shown else None
        summary["oximeter_hr_bias_shown"] = round(float(np.mean(errs_shown)), 2) if errs_shown else None
        summary["oximeter_hr_mae_raw"] = round(float(np.mean(np.abs(errs_raw))), 2) if errs_raw else None
        summary["oximeter_hr_bias_raw"] = round(float(np.mean(errs_raw)), 2) if errs_raw else None

    return summary, snaps


def save_report_plot(snaps: list, out_path: str | Path, title: str,
                     br_ref: float | None = None, hr_ref: float | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ts = np.array([s.timestamp_s for s in snaps])
    br = np.array([s.br_bpm if s.br_bpm is not None else np.nan for s in snaps])
    hr = np.array([s.hr_bpm if s.hr_bpm is not None else np.nan for s in snaps])
    mr = np.array([s.phase_mrad if s.phase_mrad is not None else np.nan for s in snaps])
    wf = np.array([s.spec_db for s in snaps]).T
    freqs = snaps[-1].spec_freqs

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, facecolor="#0b1120")
    for ax in axes:
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    axes[0].imshow(wf, aspect="auto", origin="lower", cmap="viridis",
                   extent=[ts[0], ts[-1], freqs[0], freqs[-1]], vmin=0, vmax=24)
    axes[0].plot(ts, br / 60.0, color="#ffffff", lw=1.6, label="Tracked BR")
    axes[0].set_ylabel("Freq (Hz)", color="#e2e8f0")
    axes[0].set_title(title, color="#f8fafc", fontsize=11, loc="left")
    axes[0].legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    axes[1].plot(ts, br, color="#38bdf8", lw=2.0, label="Radar BR (/min)")
    if br_ref is not None:
        axes[1].axhline(br_ref, color="#34d399", ls="--", lw=1.2, label=f"Ref BR ({br_ref:.1f})")
    axes[1].set_ylabel("Breathing (/min)", color="#e2e8f0")
    axes[1].grid(True, alpha=0.2, color="#94a3b8")
    axes[1].legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    axes[2].plot(ts, mr, color="#fbbf24", lw=1.6, label="3-8 Hz residual (mrad)")
    axes[2].axhline(1.5, color="#fb7185", ls="--", lw=1.2, label="Motion threshold (1.5 mrad)")
    axes[2].set_ylabel("Motion (mrad)", color="#e2e8f0")
    axes[2].set_xlabel("Time (s)", color="#e2e8f0")
    axes[2].grid(True, alpha=0.2, color="#94a3b8")
    axes[2].legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved benchmark plot to {out_path}")


def run_ab_chirp_test(hardware: bool, duration_s: float = 20.0, uri: str = "ip:192.168.2.1",
                      fc: float = 5.8e9, rx_gain: float = 40.0) -> dict:
    """Compare 1-chirp vs 8-chirp coherent averaging on the EXACT SAME raw captures."""
    if hardware and not (lv.ISM_LO_HZ <= fc <= lv.ISM_HI_HZ):
        raise SystemExit(f"STOP: carrier {fc/1e6:.1f} MHz is outside 5725-5875 MHz ISM band.")

    cfg, tx, group, refs, n_rx = lv.build_ideal_fmcw(30.72e6, 20e6, fc)
    if hardware:
        radio = PlutoRadio(uri, fc, cfg.fs, 0.8 * cfg.fs, n_rx,
                           tx_gain=0, rx_gain=rx_gain, channels=2, tx_gain2=-5, rx_gain2=45)
    else:
        radio = lv.make_sim_radio(cfg.fs, fc, n_rx, 20.0, scenario="normal", seed=0)

    n_cap = int(round(duration_s * 20.0))
    Z1, Z8, T = [], [], []
    try:
        radio.start_tx(tx)
        t0 = radio.now()
        t_next = t0
        for i in range(n_cap):
            if hardware:
                while radio.now() < t_next:
                    time.sleep(0.001)
                t_next += 0.05
            t = radio.now() - t0
            rx = radio.capture()
            z1, _ = fv.dechirp_capture(rx, tx, refs, group, cfg, which=i)
            z8, _ = dechirp_capture_avg(rx, tx, refs, group, cfg)
            Z1.append(z1[0])
            Z8.append(z8[0])
            T.append(t)
    finally:
        radio.stop()
        if hasattr(radio, "s") and hasattr(radio.s, "rx_destroy_buffer"):
            radio.s.rx_destroy_buffer()

    Z1, Z8, T = np.array(Z1), np.array(Z8), np.array(T)
    v1 = fv.vitals(Z1, T, fc)
    v8 = fv.vitals(Z8, T, fc)
    gain_db = 20.0 * np.log10((v1["phase_mrad"] + 1e-12) / (v8["phase_mrad"] + 1e-12))

    label = "HARDWARE (Pluto+ 5.8 GHz)" if hardware else "SIMULATION (SimRadio)"
    print(f"\n=== 1-Chirp vs 8-Chirp Coherent Averaging A/B ({label}, {duration_s:.0f} s) ===")
    print(f"  1-chirp: BR={v1['br']:6.2f} /min  HR={v1['hr']:6.2f} bpm  3-8 Hz={v1['phase_mrad']:.3f} mrad")
    print(f"  8-chirp: BR={v8['br']:6.2f} /min  HR={v8['hr']:6.2f} bpm  3-8 Hz={v8['phase_mrad']:.3f} mrad")
    print(f"  Noise reduction: {v1['phase_mrad'] / max(v8['phase_mrad'], 1e-9):.2f}x ({gain_db:+.1f} dB)")
    return dict(
        mode="hardware" if hardware else "sim",
        one_chirp_mrad=round(float(v1["phase_mrad"]), 3),
        eight_chirp_mrad=round(float(v8["phase_mrad"]), 3),
        snr_gain_db=round(float(gain_db), 2),
        br_1=round(float(v1["br"]), 2),
        br_8=round(float(v8["br"]), 2),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RadarPulse benchmark and ground-truth validator.")
    ap.add_argument("recordings", nargs="*", help="One or more sensing_raw*.npz files to evaluate")
    ap.add_argument("--profile", default="ideal")
    ap.add_argument("--br-ref", type=float, default=None, help="Known breathing rate [/min]")
    ap.add_argument("--hr-ref", type=float, default=None, help="Known heart rate [bpm]")
    ap.add_argument("--hr-csv", type=str, default=None, help="Synchronized oximeter CSV (time_s,hr_bpm)")
    ap.add_argument("--plot", type=str, default=None, help="Save summary figure to this .png path")
    ap.add_argument("--json-out", type=str, default=None, help="Save JSON benchmark results")
    ap.add_argument("--ab-sim", action="store_true", help="Run 1-chirp vs 8-chirp A/B test in SimRadio")
    ap.add_argument("--ab-hw", action="store_true", help="Run 1-chirp vs 8-chirp A/B test on Pluto+ hardware")
    ap.add_argument("--duration", type=float, default=20.0, help="Duration [s] for --ab-sim / --ab-hw")
    ap.add_argument("--rx-gain", type=float, default=40.0, help="RX1 gain [dB] for --ab-hw")
    args = ap.parse_args(argv)

    out = {}
    if args.ab_sim:
        out["ab_sim"] = run_ab_chirp_test(hardware=False, duration_s=args.duration)
    if args.ab_hw:
        out["ab_hw"] = run_ab_chirp_test(hardware=True, duration_s=args.duration, rx_gain=args.rx_gain)

    if args.recordings:
        rows = []
        print("\n| Recording | Dur (s) | OK % | Moving % | Pause % | Away % | BR mean (/min) | BR max err | HR shown | 3-8 Hz (mrad) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rec in args.recordings:
            s, snaps = evaluate_recording(rec, profile=args.profile,
                                          br_ref=args.br_ref, hr_ref=args.hr_ref, hr_csv=args.hr_csv)
            rows.append(s)
            br_str = f"{s['br_mean']:.2f} ± {s['br_std']:.2f}" if s["br_mean"] is not None else "--"
            err_str = f"{s['br_max_err']:.2f}" if s["br_max_err"] is not None else "--"
            hr_str = f"{s['hr_mean']:.1f} ({s['hr_shown_updates']})" if s["hr_mean"] is not None else "--"
            mr_str = f"{s['median_mrad']:.2f}" if s["median_mrad"] is not None else "--"
            print(f"| `{Path(rec).name}` | {s['duration_s']:.1f} | {s['pct_ok']:.0f}% | {s['pct_moving']:.0f}% | "
                  f"{s['pct_breath_hold']:.0f}% | {s['pct_no_person']:.0f}% | {br_str} | {err_str} | {hr_str} | {mr_str} |")
            if args.hr_csv and s.get("oximeter_hr_mae_raw") is not None:
                print(f"  Oximeter HR comparison -> shown MAE: {s['oximeter_hr_mae_shown']} bpm "
                      f"(bias {s['oximeter_hr_bias_shown']}), raw MAE: {s['oximeter_hr_mae_raw']} bpm "
                      f"(bias {s['oximeter_hr_bias_raw']})")
            if args.plot and len(args.recordings) == 1:
                save_report_plot(snaps, args.plot, f"RadarPulse Benchmark — {Path(rec).name}",
                                 br_ref=args.br_ref, hr_ref=args.hr_ref)
        out["recordings"] = rows

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")

    if not args.ab_sim and not args.ab_hw and not args.recordings:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
