"""Real-time vital-signs & micro-Doppler processing engine for 5.8 GHz FMCW radar.

Provides BOTH:
1. Strictly gated locked readings (`br_bpm`, `hr_bpm`) — only populated when
   signal quality and stability pass strict confirmation rules (zero false
   readings on an empty chair).
2. Continuous live assessments (`br_est_bpm`, `hr_est_bpm`, confidence 0-100%,
   presence probability, breathing depth & regularity, motion-suppressed
   breathing during mild movement, cardiac harmonic check, and Doppler activity)
   so the dashboard always shows an honest real-time assessment.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import threading
import numpy as np
from scipy.signal import butter, filtfilt, firwin, sosfiltfilt

import fmcw_vitals as fv


def dechirp_capture_avg(rx, tx, refs, group, cfg: fv.FmcwCfg):
    """Coherently dechirp and average ALL chirps of group 0 ('ideal') in one capture."""
    rx = np.atleast_2d(rx)
    rx = fv.remove_cfo(rx, tx, cfg)
    L = len(tx)
    assert rx.shape[1] >= L + cfg.n_period, "capture too short"
    d0 = fv.align(rx[0][:L], tx)
    has_ref = rx.shape[0] > 1
    d1 = fv.align(rx[1][:L], tx, hint=d0) if has_ref else None

    i0 = int(round(cfg.t_skip * cfg.fs))
    n = np.arange(i0 + 1, cfg.n_chirp - 1)
    ks = np.flatnonzero(group == 0)
    r0 = refs[0]

    acc = 0.0 + 0.0j
    for k in ks:
        a0 = int(np.floor(k * cfg.n_period + d0)) % L
        zk = np.mean(rx[0][a0 + n] * np.conj(fv._chirp_ref(r0, k, d0, cfg)[n]))
        if has_ref:
            a1 = int(np.floor(k * cfg.n_period + d1)) % L
            zrk = np.mean(rx[1][a1 + n] * np.conj(fv._chirp_ref(tx, k, d1, cfg)[n]))
            zk = zk * np.conj(zrk) / (np.abs(zrk) + 1e-30)
        acc += zk
    return np.array([acc / len(ks)], dtype=complex), d0


def load_recording(path: str | Path, profile: str = "ideal") -> tuple[np.ndarray, np.ndarray, str]:
    """Load (T, Z, profile_name) from a saved sensing_raw*.npz recording."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Recording not found: {path}")
    data = np.load(path, allow_pickle=False)
    if "Z" not in data or "T" not in data:
        raise ValueError(f"{path.name} must contain 'Z' and 'T' arrays.")
    T = np.asarray(data["T"], dtype=float).ravel()
    Z_raw = np.asarray(data["Z"], dtype=complex)
    if Z_raw.ndim == 1:
        Z = Z_raw
        chosen = profile
    else:
        profiles = [str(p) for p in data["profiles"]] if "profiles" in data else []
        if profile in profiles:
            idx = profiles.index(profile)
            chosen = profile
        elif not profiles and Z_raw.shape[1] == 1:
            idx = 0
            chosen = profile
        else:
            raise ValueError(
                f"Profile '{profile}' not found in {path.name} (available: {profiles})"
            )
        if chosen.endswith("x"):
            raise ValueError(
                f"Profile '{chosen}' contains added decorrelated noise; use 'ideal', 'A100', or 'B100'."
            )
        Z = Z_raw[:, idx]
    if len(T) != len(Z):
        raise ValueError(f"Length mismatch in {path.name}: len(T)={len(T)} vs len(Z)={len(Z)}")
    if len(T) > 0 and T[0] != 0.0:
        T = T - T[0]
    return T, Z, chosen


@dataclass
class LiveConfig:
    fc: float = 5.8e9
    fs_slow: float = 20.0
    buffer_s: float = 60.0
    window_s: float = 30.0
    min_br_window_s: float = 12.0
    min_hr_window_s: float = 20.0
    motion_window_s: float = 3.0
    min_samples: int = 304
    nfft: int = 2 ** 14
    # Motion & activity thresholds
    moving_mrad: float = 1.5
    large_motion_mrad: float = 8.0
    # Breathing confirmation
    br_band: tuple = (0.1, 0.6)
    br_snr_db_min: float = 10.5
    br_confirm_s: float = 5.0
    br_min_confirm_updates: int = 5
    br_max_step_bpm: float = 2.5
    br_max_span_bpm: float = 4.0
    # Breath-hold / apnea watch
    apnea_rms_ratio: float = 0.28
    apnea_min_s: float = 5.0
    apnea_max_s: float = 45.0
    # Honest heart-rate confirmation
    hr_band: tuple = (0.8, 2.5)
    hr_snr_db_min: float = 12.0
    hr_confirm_s: float = 5.0
    hr_min_confirm_updates: int = 5
    hr_max_spread_bpm: float = 3.5
    # Filter & waterfall bands
    noise_band: tuple = (3.0, 8.0)
    trace_band: tuple = (0.1, 0.8)
    spec_band: tuple = (0.05, 2.5)
    spec_bins: int = 96


@dataclass
class VitalsSnapshot:
    status: str                  # "measuring" | "moving" | "no person" | "ok" | "breath_hold"
    status_detail: str
    activity: str                # "still" | "fidgeting" | "large_motion"
    # Strictly gated locked readings (None when unconfirmed)
    br_bpm: float | None
    hr_bpm: float | None
    # Continuous live assessments (populated as soon as ~5 s of data exist)
    br_est_bpm: float | None
    hr_est_bpm: float | None
    br_conf: int                 # 0..100
    hr_conf: int                 # 0..100
    hr_harmonic_note: str | None # e.g. "near 4x BR" if overlapping a breathing harmonic
    last_clean_br_bpm: float | None
    # Extra physical radar metrics
    presence_pct: int            # 0..100 continuous presence likelihood
    br_depth_rel: float          # Chest excursion RMS [rel. units]
    br_depth_label: str          # "Flat" | "Shallow" | "Normal" | "Deep"
    br_regularity_pct: int       # 0..100 breathing rhythm regularity
    doppler_rate_mrads: float    # Instantaneous phase-change rate [mrad/s]
    assessment: str              # Plain-English continuous assessment
    # Diagnostics & raw peaks
    br_raw_bpm: float | None
    hr_raw_bpm: float | None
    br_snr_db: float | None
    hr_snr_db: float | None
    phase_mrad: float | None
    apnea_duration_s: float
    n_bad: int
    trace_t: np.ndarray
    trace_y: np.ndarray
    iq_i: np.ndarray
    iq_q: np.ndarray
    spec_freqs: np.ndarray
    spec_db: np.ndarray
    window_filled_s: float
    timestamp_s: float


class SlowTimeBuffer:
    """Thread-safe ring buffer for the last `buffer_s` seconds of (t, z)."""

    def __init__(self, buffer_s: float = 60.0):
        self.buffer_s = float(buffer_s)
        self._lock = threading.Lock()
        self._t: deque[float] = deque()
        self._z: deque[complex] = deque()

    def append(self, t: float, z: complex) -> None:
        t = float(t)
        z = complex(z)
        with self._lock:
            self._t.append(t)
            self._z.append(z)
            cutoff = t - (self.buffer_s + 1.0)
            while len(self._t) > 2 and self._t[0] < cutoff:
                self._t.popleft()
                self._z.popleft()

    def clear(self) -> None:
        with self._lock:
            self._t.clear()
            self._z.clear()

    def snapshot(self, window_s: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if not self._t:
                return np.empty(0, dtype=float), np.empty(0, dtype=complex)
            t_arr = np.fromiter(self._t, dtype=float, count=len(self._t))
            z_arr = np.fromiter(self._z, dtype=complex, count=len(self._z))
        if window_s is not None and len(t_arr) >= 2:
            t_start = t_arr[-1] - window_s
            idx = int(np.searchsorted(t_arr, t_start, side="left"))
            if idx > 0:
                idx -= 1
            t_arr = t_arr[idx:]
            z_arr = z_arr[idx:]
        return t_arr, z_arr


def _parabolic_peak_freq(spec_amp: np.ndarray, freqs: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    idx = int(mask[int(np.argmax(spec_amp[mask]))])
    pos = float(idx)
    if 0 < idx < len(spec_amp) - 1:
        a, b, c = np.log(spec_amp[idx - 1:idx + 2] + 1e-30)
        denom = a - 2.0 * b + c
        if denom < 0.0:
            pos = idx + 0.5 * (a - c) / denom
    df = freqs[1] - freqs[0]
    return float(pos * df), idx


def _clamp_motion_steps(x: np.ndarray, k_sigma: float = 3.5) -> np.ndarray:
    """Suppress sudden body-motion jumps by clamping sample-to-sample derivatives."""
    if len(x) < 10:
        return x
    dx = np.diff(x)
    med = float(np.median(dx))
    mad = float(np.median(np.abs(dx - med))) * 1.4826 + 1e-9
    lim = k_sigma * mad
    dx_c = np.clip(dx - med, -lim, lim) + med
    return np.concatenate(([x[0]], x[0] + np.cumsum(dx_c)))


def _harmonic_check(hr_bpm: float | None, br_bpm: float | None) -> str | None:
    if hr_bpm is None or br_bpm is None or br_bpm <= 4.0:
        return None
    for mult in (2, 3, 4, 5, 6):
        if abs(hr_bpm - mult * br_bpm) <= 2.5:
            return f"near {mult}x BR"
    return None


class VitalsEngine:
    """Stateful real-time processor for slow-time 5.8 GHz radar samples."""

    def __init__(self, cfg: LiveConfig | None = None):
        self.cfg = cfg or LiveConfig()
        fs = self.cfg.fs_slow
        self._h_hr = firwin(101, self.cfg.hr_band[0], fs=fs, pass_zero=False)
        self._h_trace = firwin(101, list(self.cfg.trace_band), fs=fs, pass_zero=False)
        self._sos_trace = butter(2, list(self.cfg.trace_band), btype="bandpass", fs=fs, output="sos")
        self._sos_noise = butter(4, list(self.cfg.noise_band), btype="bandpass", fs=fs, output="sos")
        self._sos_hr_short = butter(4, self.cfg.hr_band[0], btype="highpass", fs=fs, output="sos")
        self._sos_iq = butter(2, 2.5, btype="lowpass", fs=fs, output="sos")
        self._spec_grid = np.linspace(self.cfg.spec_band[0], self.cfg.spec_band[1], self.cfg.spec_bins)

        self._br_hist: deque[tuple[float, float, float]] = deque()
        self._hr_hist: deque[tuple[float, float, float]] = deque()
        self._br_rms_baseline: deque[float] = deque(maxlen=25)
        self._recent_br_est: deque[float] = deque(maxlen=12)
        self._last_motion_t: float | None = None
        self._last_clean_br: float | None = None
        self._was_present: bool = False
        self._pause_start_t: float | None = None

    def reset(self) -> None:
        self._br_hist.clear()
        self._hr_hist.clear()
        self._br_rms_baseline.clear()
        self._recent_br_est.clear()
        self._last_motion_t = None
        self._last_clean_br = None
        self._was_present = False
        self._pause_start_t = None

    def _compute_trace(self, tu: np.ndarray, zu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(zu) < 2:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)
        mean_z = np.mean(zu)
        z_norm = zu / (mean_z if abs(mean_z) > 1e-30 else 1.0)
        phi = np.unwrap(np.angle(z_norm))
        phi = phi - np.mean(phi)
        if len(phi) >= self.cfg.min_samples:
            y = filtfilt(self._h_trace, 1, phi)
        elif len(phi) >= 24:
            y = sosfiltfilt(self._sos_trace, phi)
        else:
            y = phi
        return tu - tu[-1], y * 1e3

    def _compute_iq_arc(self, zu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(zu) < 4:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)
        max_n = int(round(10.0 * self.cfg.fs_slow))
        seg = zu[-max_n:] if len(zu) > max_n else zu
        mean_z = np.mean(seg)
        rel = (seg / (mean_z if abs(mean_z) > 1e-30 else 1.0)) - 1.0
        if len(rel) >= 24:
            ri = sosfiltfilt(self._sos_iq, rel.real)
            rq = sosfiltfilt(self._sos_iq, rel.imag)
        else:
            ri, rq = rel.real, rel.imag
        step = max(1, len(ri) // 100)
        return ri[::step] * 1e3, rq[::step] * 1e3

    def _compute_motion_mrad(self, tu: np.ndarray, zu: np.ndarray) -> float | None:
        if len(tu) < 32:
            return None
        t_cut = tu[-1] - self.cfg.motion_window_s
        i0 = int(np.searchsorted(tu, t_cut, side="left"))
        seg = zu[i0:]
        if len(seg) < 32:
            seg = zu[-32:]
        mean_z = np.mean(seg)
        ph = np.angle(seg / (mean_z if abs(mean_z) > 1e-30 else 1.0))
        return float(np.std(sosfiltfilt(self._sos_noise, ph)) * 1e3)

    def _compute_doppler_rate(self, zu: np.ndarray) -> float:
        """Instantaneous RMS phase-change rate [mrad/s] over the last ~0.5 s."""
        if len(zu) < 6:
            return 0.0
        seg = zu[-12:]
        mean_z = np.mean(seg)
        ph = np.unwrap(np.angle(seg / (mean_z if abs(mean_z) > 1e-30 else 1.0)))
        dph = np.diff(ph) * self.cfg.fs_slow * 1e3
        return float(np.sqrt(np.mean(dph ** 2)))

    def _iq_power_spectrum(self, zu: np.ndarray, robust: bool = False) -> tuple[np.ndarray, np.ndarray]:
        fs = self.cfg.fs_slow
        nfft = self.cfg.nfft
        n_ax = np.linspace(-1.0, 1.0, len(zu))
        w = np.hanning(len(zu))
        P = np.zeros(nfft // 2 + 1, dtype=float)
        for x in (zu.real, zu.imag):
            xs = _clamp_motion_steps(x) if robust else x
            x_dt = xs - np.polyval(np.polyfit(n_ax, xs, 3), n_ax)
            P += np.abs(np.fft.rfft(x_dt * w, nfft)) ** 2
        f = np.fft.rfftfreq(nfft, 1.0 / fs)
        return f, P

    def _waterfall_slice(self, zu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(zu) < 80:
            return self._spec_grid, np.zeros_like(self._spec_grid)
        max_n = int(round(20.0 * self.cfg.fs_slow))
        seg = zu[-max_n:] if len(zu) > max_n else zu
        f, P = self._iq_power_spectrum(seg)
        lo, hi = self.cfg.spec_band
        m = (f >= lo) & (f <= hi)
        med = float(np.median(P[m])) + 1e-30
        P_interp = np.interp(self._spec_grid, f[m], P[m])
        db = 10.0 * np.log10((P_interp + 1e-30) / med)
        return self._spec_grid, np.clip(db, -3.0, 30.0)

    def _br_spectrum(self, zu: np.ndarray, robust: bool = False) -> tuple[float, float]:
        f, P = self._iq_power_spectrum(zu, robust=robust)
        lo, hi = self.cfg.br_band
        k = np.flatnonzero((f >= lo) & (f <= hi))
        br_hz, idx = _parabolic_peak_freq(np.sqrt(P), f, k)
        snr_db = float(10.0 * np.log10((P[idx] + 1e-30) / (np.median(P[k]) + 1e-30)))
        return 60.0 * br_hz, snr_db

    def _hr_spectrum(self, zu: np.ndarray, short_ok: bool = False, robust: bool = False) -> tuple[float, float]:
        fs = self.cfg.fs_slow
        nfft = self.cfg.nfft
        w = np.hanning(len(zu))
        P = np.zeros(nfft // 2 + 1, dtype=float)
        for x in (zu.real, zu.imag):
            xs = _clamp_motion_steps(x) if robust else x
            x0 = xs - np.mean(xs)
            if len(x0) >= self.cfg.min_samples and not short_ok:
                xh = filtfilt(self._h_hr, 1, x0)
            else:
                xh = sosfiltfilt(self._sos_hr_short, x0)
            P += np.abs(np.fft.rfft(xh * w, nfft)) ** 2
        f = np.fft.rfftfreq(nfft, 1.0 / fs)
        lo, hi = self.cfg.hr_band
        k = np.flatnonzero((f >= lo) & (f <= hi))
        hr_hz, idx = _parabolic_peak_freq(np.sqrt(P), f, k)
        snr_db = float(10.0 * np.log10((P[idx] + 1e-30) / (np.median(P[k]) + 1e-30)))
        return 60.0 * hr_hz, snr_db

    def _prune_hist(self, hist: deque, t_now: float, max_age_s: float) -> None:
        cutoff = t_now - max_age_s - 0.25
        while len(hist) > 1 and hist[0][0] < cutoff:
            hist.popleft()

    def _depth_info(self, trace_y: np.ndarray) -> tuple[float, str]:
        if len(trace_y) < 40:
            return 0.0, "Flat"
        rms = float(np.std(trace_y[-160:]))
        if rms < 0.8:
            return rms, "Flat"
        if rms < 3.0:
            return rms, "Shallow"
        if rms < 15.0:
            return rms, "Normal"
        return rms, "Deep"

    def _regularity_pct(self) -> int:
        if len(self._recent_br_est) < 3:
            return 0
        std = float(np.std(self._recent_br_est))
        return int(np.clip(round(100.0 - std * 22.0), 0, 100))

    @staticmethod
    def _snr_to_conf(snr_db: float | None, lo: float, hi: float, penalty: float = 1.0) -> int:
        if snr_db is None:
            return 0
        raw = (snr_db - lo) / max(hi - lo, 1e-6)
        return int(np.clip(round(100.0 * np.clip(raw, 0.0, 1.0) * penalty), 0, 100))

    def _presence_score(self, status: str, br_snr_db: float | None, motion_mrad: float | None,
                        depth_rms: float) -> int:
        if status in ("ok", "breath_hold"):
            return int(np.clip(round(75 + (br_snr_db or 12.0)), 80, 100))
        if status == "moving":
            return int(np.clip(round(70 + min(30.0, (motion_mrad or 2.0) * 5.0)), 70, 100))
        score = 0.0
        if br_snr_db is not None:
            score += max(0.0, (br_snr_db - 6.0) * 7.5)
        if depth_rms > 1.2:
            score += min(30.0, (depth_rms - 1.2) * 8.0)
        return int(np.clip(round(score), 0, 95))

    def _empty_snap(self, ts: float, detail: str, n_bad: int = 0) -> VitalsSnapshot:
        empty = np.empty(0, dtype=float)
        return VitalsSnapshot(
            status="measuring", status_detail=detail, activity="still",
            br_bpm=None, hr_bpm=None, br_est_bpm=None, hr_est_bpm=None,
            br_conf=0, hr_conf=0, hr_harmonic_note=None, last_clean_br_bpm=self._last_clean_br,
            presence_pct=0, br_depth_rel=0.0, br_depth_label="Flat", br_regularity_pct=0,
            doppler_rate_mrads=0.0, assessment=detail,
            br_raw_bpm=None, hr_raw_bpm=None, br_snr_db=None, hr_snr_db=None,
            phase_mrad=None, apnea_duration_s=0.0, n_bad=n_bad,
            trace_t=empty, trace_y=empty, iq_i=empty, iq_q=empty,
            spec_freqs=self._spec_grid, spec_db=np.zeros_like(self._spec_grid),
            window_filled_s=0.0, timestamp_s=ts,
        )

    def update(self, t_arr: np.ndarray, z_arr: np.ndarray) -> VitalsSnapshot:
        cfg = self.cfg
        if len(t_arr) < 2 or t_arr[-1] <= t_arr[0]:
            ts = float(t_arr[-1]) if len(t_arr) else 0.0
            return self._empty_snap(ts, "Waiting for radar signal...")

        t_end = float(t_arr[-1])
        if self._last_motion_t is not None and t_end < self._last_motion_t:
            self.reset()

        i0 = int(np.searchsorted(t_arr, t_end - cfg.window_s, side="left"))
        t_win = t_arr[i0:]
        z_win = z_arr[i0:]
        z_clean, n_bad = fv.despike(z_win) if len(z_win) >= 15 else (z_win, 0)

        tu = np.arange(t_win[0], t_win[-1], 1.0 / cfg.fs_slow)
        if len(tu) < 2:
            return self._empty_snap(t_end, "Starting capture...", n_bad=n_bad)

        zu = np.interp(tu, t_win, z_clean.real) + 1j * np.interp(tu, t_win, z_clean.imag)
        full_span = float(tu[-1] - tu[0])
        trace_t, trace_y = self._compute_trace(tu, zu)
        iq_i, iq_q = self._compute_iq_arc(zu)
        spec_freqs, spec_db = self._waterfall_slice(zu)
        motion_mrad = self._compute_motion_mrad(tu, zu)
        doppler_rate = self._compute_doppler_rate(zu)
        depth_rms, depth_label = self._depth_info(trace_y)

        activity = "still"
        if motion_mrad is not None:
            if motion_mrad > cfg.large_motion_mrad:
                activity = "large_motion"
            elif motion_mrad > cfg.moving_mrad:
                activity = "fidgeting"

        # Always compute continuous live estimates once >= 5 s (BR) / >= 8 s (HR) exist
        br_est: float | None = None
        br_est_snr: float | None = None
        hr_est: float | None = None
        hr_est_snr: float | None = None
        use_robust = activity != "still"
        if full_span >= 5.0 and len(zu) >= 90:
            br_est, br_est_snr = self._br_spectrum(zu, robust=use_robust)
        if full_span >= 8.0 and len(zu) >= 140:
            hr_est, hr_est_snr = self._hr_spectrum(zu, short_ok=True, robust=use_robust)

        # 1) Motion state (still outputs continuous motion-suppressed assessments!)
        if motion_mrad is not None and motion_mrad > cfg.moving_mrad:
            self._last_motion_t = t_end
            self._br_hist.clear()
            self._hr_hist.clear()
            self._was_present = False
            self._pause_start_t = None
            self._br_rms_baseline.clear()

            # Mild fidgeting keeps moderate-confidence robust estimate; heavy motion marks low conf
            pen = 0.55 if activity == "fidgeting" else 0.22
            br_conf = self._snr_to_conf(br_est_snr, 6.0, 22.0, penalty=pen)
            hr_conf = self._snr_to_conf(hr_est_snr, 8.0, 22.0, penalty=pen * 0.7)
            harm = _harmonic_check(hr_est, br_est)
            pres = self._presence_score("moving", br_est_snr, motion_mrad, depth_rms)
            if activity == "fidgeting":
                detail = f"Fidgeting ({motion_mrad:.2f} mrad)"
                assess = (f"Light motion — tracking breathing (~{br_est:.1f} /min, reduced conf)"
                          if br_est is not None else "Light motion detected — estimating...")
            else:
                detail = f"Large movement ({motion_mrad:.2f} mrad)"
                last_txt = f" · last clean {self._last_clean_br:.1f} /min" if self._last_clean_br else ""
                assess = f"Active movement ({doppler_rate:.0f} mrad/s){last_txt}"

            return VitalsSnapshot(
                status="moving", status_detail=detail, activity=activity,
                br_bpm=None, hr_bpm=None,
                br_est_bpm=br_est, hr_est_bpm=hr_est,
                br_conf=br_conf, hr_conf=hr_conf, hr_harmonic_note=harm,
                last_clean_br_bpm=self._last_clean_br,
                presence_pct=pres, br_depth_rel=depth_rms, br_depth_label=depth_label,
                br_regularity_pct=self._regularity_pct(), doppler_rate_mrads=doppler_rate,
                assessment=assess,
                br_raw_bpm=br_est, hr_raw_bpm=hr_est,
                br_snr_db=br_est_snr, hr_snr_db=hr_est_snr,
                phase_mrad=motion_mrad, apnea_duration_s=0.0, n_bad=n_bad,
                trace_t=trace_t, trace_y=trace_y, iq_i=iq_i, iq_q=iq_q,
                spec_freqs=spec_freqs, spec_db=spec_db, window_filled_s=0.0, timestamp_s=t_end,
            )

        # 2) Breath-hold / apnea check
        short_rms = float(np.std(trace_y[-120:])) if len(trace_y) >= 80 else None
        if self._was_present and short_rms is not None and len(self._br_rms_baseline) >= 4:
            base_rms = float(np.median(self._br_rms_baseline))
            ratio = short_rms / (base_rms + 1e-9)
            if ratio < cfg.apnea_rms_ratio:
                if self._pause_start_t is None:
                    self._pause_start_t = t_end
                pause_elapsed = t_end - self._pause_start_t
                if pause_elapsed >= cfg.apnea_max_s:
                    self._was_present = False
                    self._pause_start_t = None
                    self._br_rms_baseline.clear()
                elif pause_elapsed >= cfg.apnea_min_s:
                    pause_disp = pause_elapsed + 3.0
                    hr_hold_val = None
                    hr_hold_est = hr_est
                    hr_hold_snr = hr_est_snr
                    flat_n = min(len(zu), int(round(min(pause_disp, 15.0) * cfg.fs_slow)))
                    if flat_n >= 120:
                        hr_h, snr_h = self._hr_spectrum(zu[-flat_n:], short_ok=True)
                        hr_hold_est, hr_hold_snr = hr_h, snr_h
                        if snr_h > cfg.hr_snr_db_min:
                            hr_hold_val = hr_h
                    hr_conf = self._snr_to_conf(hr_hold_snr, 7.0, 20.0)
                    assess = f"Breath pause ({pause_disp:.0f} s)" + (
                        f" · clean HR ~{hr_hold_est:.0f} bpm" if hr_hold_est else ""
                    )
                    return VitalsSnapshot(
                        status="breath_hold", status_detail=assess, activity="still",
                        br_bpm=None, hr_bpm=hr_hold_val,
                        br_est_bpm=0.0, hr_est_bpm=hr_hold_est,
                        br_conf=0, hr_conf=hr_conf, hr_harmonic_note=None,
                        last_clean_br_bpm=self._last_clean_br,
                        presence_pct=92, br_depth_rel=short_rms, br_depth_label="Flat",
                        br_regularity_pct=self._regularity_pct(), doppler_rate_mrads=doppler_rate,
                        assessment=assess,
                        br_raw_bpm=br_est, hr_raw_bpm=hr_hold_est,
                        br_snr_db=br_est_snr, hr_snr_db=hr_hold_snr,
                        phase_mrad=motion_mrad, apnea_duration_s=pause_disp, n_bad=n_bad,
                        trace_t=trace_t, trace_y=trace_y, iq_i=iq_i, iq_q=iq_q,
                        spec_freqs=spec_freqs, spec_db=spec_db,
                        window_filled_s=full_span, timestamp_s=t_end,
                    )
            elif ratio >= cfg.apnea_rms_ratio * 1.35:
                self._pause_start_t = None

        # 3) Clean post-motion slice for locked breathing & HR
        clean_start = tu[0] if self._last_motion_t is None else max(tu[0], self._last_motion_t)
        ic = int(np.searchsorted(tu, clean_start, side="left"))
        tu_c = tu[ic:]
        zu_c = zu[ic:]
        clean_span = float(tu_c[-1] - tu_c[0]) if len(tu_c) >= 2 else 0.0

        if clean_span < cfg.min_br_window_s - 0.15 or len(zu_c) < 200:
            need = cfg.min_br_window_s
            br_c = self._snr_to_conf(br_est_snr, 6.0, 20.0, penalty=min(0.65, clean_span / need))
            hr_c = self._snr_to_conf(hr_est_snr, 8.0, 22.0, penalty=0.45)
            harm = _harmonic_check(hr_est, br_est)
            pres = self._presence_score("measuring", br_est_snr, motion_mrad, depth_rms)
            assess = (f"Warming up ({clean_span:.0f}/{need:.0f} s) · early BR ~{br_est:.1f} /min"
                      if br_est is not None else f"Acquiring baseline ({clean_span:.0f}/{need:.0f} s)")
            return VitalsSnapshot(
                status="measuring",
                status_detail=f"Locking on ({min(clean_span, need):.0f} / {need:.0f} s)",
                activity="still", br_bpm=None, hr_bpm=None,
                br_est_bpm=br_est, hr_est_bpm=hr_est,
                br_conf=br_c, hr_conf=hr_c, hr_harmonic_note=harm,
                last_clean_br_bpm=self._last_clean_br,
                presence_pct=pres, br_depth_rel=depth_rms, br_depth_label=depth_label,
                br_regularity_pct=self._regularity_pct(), doppler_rate_mrads=doppler_rate,
                assessment=assess,
                br_raw_bpm=br_est, hr_raw_bpm=hr_est,
                br_snr_db=br_est_snr, hr_snr_db=hr_est_snr,
                phase_mrad=motion_mrad, apnea_duration_s=0.0, n_bad=n_bad,
                trace_t=trace_t, trace_y=trace_y, iq_i=iq_i, iq_q=iq_q,
                spec_freqs=spec_freqs, spec_db=spec_db,
                window_filled_s=clean_span, timestamp_s=t_end,
            )

        br_raw, br_snr_db = self._br_spectrum(zu_c)
        hr_raw = hr_est
        hr_snr_db = hr_est_snr
        if clean_span >= cfg.min_hr_window_s - 0.15 and len(zu_c) >= cfg.min_samples:
            hr_raw, hr_snr_db = self._hr_spectrum(zu_c)

        # 4) Breathing confirmation
        self._br_hist.append((t_end, br_raw, br_snr_db))
        self._prune_hist(self._br_hist, t_end, cfg.br_confirm_s)
        if clean_span >= cfg.min_hr_window_s - 0.15 and hr_raw is not None and hr_snr_db is not None:
            self._hr_hist.append((t_end, hr_raw, hr_snr_db))
            self._prune_hist(self._hr_hist, t_end, cfg.hr_confirm_s)

        br_vals = [b for _, b, _ in self._br_hist]
        br_snrs = [s for _, _, s in self._br_hist]
        hist_span = self._br_hist[-1][0] - self._br_hist[0][0]
        all_snr_ok = all(s > cfg.br_snr_db_min for s in br_snrs)
        steps_ok = all(abs(br_vals[i] - br_vals[i - 1]) < cfg.br_max_step_bpm for i in range(1, len(br_vals)))
        span_ok = (max(br_vals) - min(br_vals) < cfg.br_max_span_bpm) if len(br_vals) >= 2 else True
        br_quality_ok = all_snr_ok and steps_ok and span_ok
        confirmed = (len(self._br_hist) >= cfg.br_min_confirm_updates
                     and hist_span >= cfg.br_confirm_s - 0.6)
        harm = _harmonic_check(hr_raw, br_raw)

        if not confirmed and br_quality_ok:
            br_c = self._snr_to_conf(br_snr_db, 6.0, 20.0, penalty=0.75)
            hr_c = self._snr_to_conf(hr_snr_db, 8.0, 22.0, penalty=0.55)
            pres = self._presence_score("measuring", br_snr_db, motion_mrad, depth_rms)
            return VitalsSnapshot(
                status="measuring",
                status_detail=f"Confirming breathing ({len(self._br_hist)}/{cfg.br_min_confirm_updates})",
                activity="still", br_bpm=None, hr_bpm=None,
                br_est_bpm=br_raw, hr_est_bpm=hr_raw,
                br_conf=br_c, hr_conf=hr_c, hr_harmonic_note=harm,
                last_clean_br_bpm=self._last_clean_br,
                presence_pct=pres, br_depth_rel=depth_rms, br_depth_label=depth_label,
                br_regularity_pct=self._regularity_pct(), doppler_rate_mrads=doppler_rate,
                assessment=f"Confirming breathing (~{br_raw:.1f} /min, SNR {br_snr_db:.1f} dB)",
                br_raw_bpm=br_raw, hr_raw_bpm=hr_raw,
                br_snr_db=br_snr_db, hr_snr_db=hr_snr_db,
                phase_mrad=motion_mrad, apnea_duration_s=0.0, n_bad=n_bad,
                trace_t=trace_t, trace_y=trace_y, iq_i=iq_i, iq_q=iq_q,
                spec_freqs=spec_freqs, spec_db=spec_db,
                window_filled_s=clean_span, timestamp_s=t_end,
            )

        if not (confirmed and br_quality_ok):
            br_c = self._snr_to_conf(br_snr_db, 6.0, 20.0, penalty=0.35)
            hr_c = self._snr_to_conf(hr_snr_db, 8.0, 22.0, penalty=0.25)
            pres = self._presence_score("no person", br_snr_db, motion_mrad, depth_rms)
            assess = ("Room appears empty (noise floor)" if pres < 25
                      else f"Weak/irregular breathing (~{br_raw:.1f} /min, low conf)")
            return VitalsSnapshot(
                status="no person", status_detail="Away / no clear breathing",
                activity="still", br_bpm=None, hr_bpm=None,
                br_est_bpm=br_raw, hr_est_bpm=hr_raw,
                br_conf=br_c, hr_conf=hr_c, hr_harmonic_note=harm,
                last_clean_br_bpm=self._last_clean_br,
                presence_pct=pres, br_depth_rel=depth_rms, br_depth_label=depth_label,
                br_regularity_pct=self._regularity_pct(), doppler_rate_mrads=doppler_rate,
                assessment=assess,
                br_raw_bpm=br_raw, hr_raw_bpm=hr_raw,
                br_snr_db=br_snr_db, hr_snr_db=hr_snr_db,
                phase_mrad=motion_mrad, apnea_duration_s=0.0, n_bad=n_bad,
                trace_t=trace_t, trace_y=trace_y, iq_i=iq_i, iq_q=iq_q,
                spec_freqs=spec_freqs, spec_db=spec_db,
                window_filled_s=clean_span, timestamp_s=t_end,
            )

        # 5) Confirmed present & breathing!
        self._was_present = True
        self._last_clean_br = br_raw
        self._recent_br_est.append(br_raw)
        if short_rms is not None and self._pause_start_t is None:
            self._br_rms_baseline.append(short_rms)

        hr_shown: float | None = None
        if len(self._hr_hist) >= cfg.hr_min_confirm_updates:
            hr_span = self._hr_hist[-1][0] - self._hr_hist[0][0]
            hr_vals = [h for _, h, _ in self._hr_hist]
            hr_snrs = [s for _, _, s in self._hr_hist]
            if (hr_span >= cfg.hr_confirm_s - 0.6
                    and all(s > cfg.hr_snr_db_min for s in hr_snrs)
                    and (max(hr_vals) - min(hr_vals) < cfg.hr_max_spread_bpm)):
                hr_shown = hr_raw

        br_c = self._snr_to_conf(br_snr_db, 8.0, 22.0)
        hr_c = self._snr_to_conf(hr_snr_db, 7.0, 20.0, penalty=1.0 if hr_shown is not None else 0.55)
        pres = self._presence_score("ok", br_snr_db, motion_mrad, depth_rms)
        reg = self._regularity_pct()
        hr_part = (f" · HR {hr_shown:.0f} bpm" if hr_shown is not None
                   else (f" · HR est ~{hr_raw:.0f} bpm ({hr_c}% conf)" if hr_raw is not None else ""))
        assess = f"Present · {depth_label.lower()} breathing {br_raw:.1f} /min{hr_part}"

        return VitalsSnapshot(
            status="ok",
            status_detail=f"Present · breathing ({min(clean_span, cfg.window_s):.0f} s window)",
            activity="still", br_bpm=br_raw, hr_bpm=hr_shown,
            br_est_bpm=br_raw, hr_est_bpm=hr_raw,
            br_conf=br_c, hr_conf=hr_c, hr_harmonic_note=harm,
            last_clean_br_bpm=self._last_clean_br,
            presence_pct=pres, br_depth_rel=depth_rms, br_depth_label=depth_label,
            br_regularity_pct=reg, doppler_rate_mrads=doppler_rate,
            assessment=assess,
            br_raw_bpm=br_raw, hr_raw_bpm=hr_raw,
            br_snr_db=br_snr_db, hr_snr_db=hr_snr_db,
            phase_mrad=motion_mrad, apnea_duration_s=0.0, n_bad=n_bad,
            trace_t=trace_t, trace_y=trace_y, iq_i=iq_i, iq_q=iq_q,
            spec_freqs=spec_freqs, spec_db=spec_db,
            window_filled_s=clean_span, timestamp_s=t_end,
        )
