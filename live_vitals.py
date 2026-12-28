#!/usr/bin/env python3
"""Live breathing and heart-rate radar monitor for Pluto+ SDR.

Modes:
  Hardware (default):
      python live_vitals.py
      python live_vitals.py --pace 15 --save results/live_run1

  Simulation (no radio needed; true values 16.2 /min and 70.2 bpm):
      python live_vitals.py --sim
      python live_vitals.py --sim --sim-scenario empty
      python live_vitals.py --sim --sim-scenario moving

  Replay saved sensing_raw.npz recordings:
      python live_vitals.py --replay sens5.npz
      python live_vitals.py --replay sens5.npz --speed 5
      python live_vitals.py --replay sens5.npz --headless

Student experiment, not a medical device.
"""
import argparse
from pathlib import Path
import signal
import sys
import threading
import time
import numpy as np

import fmcw_vitals as fv
from radio import PlutoRadio, SimRadio
from vitals_engine import (
    LiveConfig, SlowTimeBuffer, VitalsEngine, VitalsSnapshot,
    dechirp_capture_avg, load_recording,
)

# ISM band limits for 5.8 GHz antennas (Section 2)
ISM_LO_HZ = 5725e6
ISM_HI_HZ = 5875e6


def build_ideal_fmcw(fs: float, bw: float, fc: float):
    """Build the single-profile ('ideal') 8-chirp cyclic Tx waveform (no noise files)."""
    cfg = fv.FmcwCfg(fs=fs, bw=bw, fc=fc, k_chirps=8)
    n_buf = cfg.k_chirps * cfg.n_period
    phis_tx = [np.zeros(n_buf, dtype=float)]
    tx, group = fv.build_tx(cfg, phis_tx)
    refs = fv.make_refs(tx, phis_tx, [None], group, cfg)
    n_rx = n_buf + 2 * cfg.n_period
    return cfg, tx, group, refs, n_rx


def make_sim_radio(fs: float, fc: float, n_rx: int, rate: float,
                   no_ref: bool = False, scenario: str = "normal", seed: int = 0) -> SimRadio:
    """Create a SimRadio matching run_sensing.py (or empty / moving test scenarios)."""
    lam = fv.C0 / fc
    d0 = 40.37

    if scenario == "normal":
        # Same truth as run_sensing.py: BR = 16.2 /min, HR = 70.2 bpm
        truth = dict(R0=1.0, fb=0.27, Ab=4e-3, fh=1.17, Ah=0.25e-3)

        def chest(t):
            return (truth["R0"]
                    + truth["Ab"] * np.sin(2 * np.pi * truth["fb"] * t)
                    + truth["Ah"] * np.sin(2 * np.pi * truth["fh"] * t))

        def paths(t):
            R = chest(t)
            ant = [
                (d0, 1.0),
                (d0 + 2 * R / fv.C0 * fs, 10 ** (-25 / 20) * np.exp(-4j * np.pi * R / lam)),
                (d0 + 7.0 / fv.C0 * fs, 10 ** (-28 / 20) * np.exp(1j * 1.3)),
            ]
            loop = [(d0 + 0.05, 0.5 * np.exp(0.4j))]
            return ant if no_ref else [ant, loop]

        return SimRadio(fs, n_rx, paths, snr_db=35.0, fc=fc, frame_dt=1.0 / rate, seed=seed)

    if scenario == "empty":
        # Empty chair: static leakage + wall only, no person
        def paths(t):
            ant = [
                (d0, 1.0),
                (d0 + 7.0 / fv.C0 * fs, 10 ** (-28 / 20) * np.exp(1j * 1.3)),
            ]
            loop = [(d0 + 0.05, 0.5 * np.exp(0.4j))]
            return ant if no_ref else [ant, loop]

        return SimRadio(fs, n_rx, paths, snr_db=35.0, fc=fc, frame_dt=1.0 / rate, seed=seed)

    if scenario == "moving":
        # Person shifting / fidgeting (large irregular motion raising 3-8 Hz residual > 1.5 mrad)
        rng_m = np.random.default_rng(seed + 101)
        # Pre-generate broadband body motion (0.2-6 Hz)
        f_m = rng_m.uniform(0.3, 6.5, size=25)
        p_m = rng_m.uniform(0, 2 * np.pi, size=25)
        a_m = rng_m.uniform(0.6e-3, 1.4e-3, size=25)

        def paths(t):
            R = 1.0 + 4e-3 * np.sin(2 * np.pi * 0.22 * t) + float(np.sum(a_m * np.sin(2 * np.pi * f_m * t + p_m)))
            ant = [
                (d0, 1.0),
                (d0 + 2 * R / fv.C0 * fs, 10 ** (-25 / 20) * np.exp(-4j * np.pi * R / lam)),
                (d0 + 7.0 / fv.C0 * fs, 10 ** (-28 / 20) * np.exp(1j * 1.3)),
            ]
            loop = [(d0 + 0.05, 0.5 * np.exp(0.4j))]
            return ant if no_ref else [ant, loop]

        return SimRadio(fs, n_rx, paths, snr_db=35.0, fc=fc, frame_dt=1.0 / rate, seed=seed)

    if scenario == "breath_hold":
        # Normal breathing (15 /min, 72 bpm) with a 14 s breath-hold at t=28..42 s
        def paths(t):
            env = 0.0 if (28.0 <= t <= 42.0) else 1.0
            R = (1.0
                 + env * 4e-3 * np.sin(2 * np.pi * 0.25 * t)
                 + 0.25e-3 * np.sin(2 * np.pi * 1.20 * t))
            ant = [
                (d0, 1.0),
                (d0 + 2 * R / fv.C0 * fs, 10 ** (-25 / 20) * np.exp(-4j * np.pi * R / lam)),
                (d0 + 7.0 / fv.C0 * fs, 10 ** (-28 / 20) * np.exp(1j * 1.3)),
            ]
            loop = [(d0 + 0.05, 0.5 * np.exp(0.4j))]
            return ant if no_ref else [ant, loop]

        return SimRadio(fs, n_rx, paths, snr_db=35.0, fc=fc, frame_dt=1.0 / rate, seed=seed)

    raise ValueError(f"Unknown sim scenario: {scenario}")


def beeper(stop: threading.Event, half: float) -> None:
    """High beep = breathe in, low beep = breathe out, every `half` seconds."""
    try:
        from winsound import Beep
    except ImportError:
        def Beep(f, ms):
            print("\a", end="", flush=True)
    t0, i = time.monotonic(), 0
    while not stop.wait(max(0.0, t0 + i * half - time.monotonic())):
        Beep(880 if i % 2 == 0 else 440, 150)
        i += 1


class LiveController:
    """Coordinates Thread 1 (acquisition/replay), Thread 2 (1 Hz vitals), and GUI state."""

    def __init__(self, args):
        self.args = args
        self.cfg_live = LiveConfig(fc=args.fc, fs_slow=20.0, buffer_s=60.0, window_s=args.window)
        self.buf = SlowTimeBuffer(buffer_s=self.cfg_live.buffer_s)
        self.engine = VitalsEngine(self.cfg_live)

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.reset_event = threading.Event()
        self.acq_done = threading.Event()
        self._step_ready = threading.Event()
        self._step_done = threading.Event()

        self._state_lock = threading.Lock()
        self._snapshot: VitalsSnapshot | None = None
        self._error: str | None = None
        self._rx_info: str = ""
        self._elapsed_s: float = 0.0
        self._cap_rate_hz: float = 0.0
        self._history: list[VitalsSnapshot] = []
        self._waterfall: list[dict] = []   # last 120 waterfall columns (60 s @ 2 Hz)
        self._br_trend: list[dict] = []    # last 300 points (~10 min @ 0.5 Hz)
        self._events: list[dict] = []      # timestamped event log (last 40)
        self._state_secs: dict[str, float] = {
            "ok": 0.0, "moving": 0.0, "breath_hold": 0.0, "no person": 0.0, "measuring": 0.0
        }
        self._apnea_count: int = 0
        self._motion_count: int = 0
        self._prev_status: str | None = None
        self._prev_snap_t: float | None = None
        self._last_apnea_dur: float = 0.0
        self._update_seq: int = 0
        self._saved_path: Path | None = None
        self._recording: bool = bool(args.save)
        self.avg_chirps: bool = not getattr(args, "single_chirp", False)

        # Recording buffer (--save or live UI Record toggle)
        self._rec_t: list[float] = []
        self._rec_z: list[complex] = []

        self._acq_thread: threading.Thread | None = None
        self._proc_thread: threading.Thread | None = None
        self._pace_thread: threading.Thread | None = None
        self._pace_stop = threading.Event()

        if args.replay:
            self.mode_label = f"REPLAY: {Path(args.replay).name}"
            self.is_hardware = False
        elif args.sim:
            tag = "" if args.sim_scenario == "normal" else f" ({args.sim_scenario})"
            self.mode_label = f"SIMULATION{tag}"
            self.is_hardware = False
        else:
            self.mode_label = "LIVE HARDWARE (Pluto+)"
            self.is_hardware = True
        self._fast_sync = (not self.is_hardware) and (float(args.speed) == 0.0)

    def start(self) -> None:
        if self.is_hardware and not (ISM_LO_HZ <= self.args.fc <= ISM_HI_HZ):
            raise SystemExit(
                f"STOP: carrier {self.args.fc / 1e6:.1f} MHz is outside the 5725-5875 MHz ISM band. "
                "Do not transmit through the antennas outside this band."
            )

        if self.args.pace and self.is_hardware:
            print(f"Pacing beeps active: {self.args.pace:g} breaths/min (high = in, low = out)", flush=True)
            self._pace_thread = threading.Thread(
                target=beeper, args=(self._pace_stop, 30.0 / self.args.pace), daemon=True, name="beeper"
            )
            self._pace_thread.start()

        self._acq_thread = threading.Thread(target=self._run_acquisition, daemon=True, name="acquisition")
        self._proc_thread = threading.Thread(target=self._run_processing, daemon=True, name="processing")
        self._acq_thread.start()
        self._proc_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self._pace_stop.set()
        self._step_ready.set()
        self._step_done.set()
        if self._acq_thread is not None and self._acq_thread.is_alive():
            self._acq_thread.join(timeout=5.0)
        if self._proc_thread is not None and self._proc_thread.is_alive():
            self._proc_thread.join(timeout=2.0)

    def toggle_pause(self) -> bool:
        if self.pause_event.is_set():
            self.pause_event.clear()
            return False
        self.pause_event.set()
        return True

    def request_reset(self) -> None:
        self.reset_event.set()
        self.buf.clear()
        with self._state_lock:
            self.engine.reset()
            self._snapshot = None
            self._waterfall.clear()
            self._br_trend.clear()
            self._events.clear()
            for k in self._state_secs:
                self._state_secs[k] = 0.0
            self._apnea_count = 0
            self._motion_count = 0
            self._prev_status = None
            self._prev_snap_t = None
            self._last_apnea_dur = 0.0

    def toggle_recording(self) -> dict:
        """Start or stop live recording to results/rec_<timestamp>/sensing_raw*.npz."""
        with self._state_lock:
            if not self._recording:
                self._rec_t.clear()
                self._rec_z.clear()
                self._recording = True
                return dict(recording=True, saved_path=None)
            self._recording = False
            rec_t = list(self._rec_t)
            rec_z = list(self._rec_z)
            self._rec_t.clear()
            self._rec_z.clear()

        saved = self._write_recording(rec_t, rec_z)
        return dict(recording=False, saved_path=str(saved) if saved else None)

    def _write_recording(self, rec_t: list[float], rec_z: list[complex], out_dir: Path | None = None) -> Path | None:
        if not rec_t:
            return None
        if out_dir is None:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_dir = Path("results") / f"rec_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = "sensing_raw_sim.npz" if self.args.sim else "sensing_raw.npz"
        out_file = out_dir / fname
        T = np.asarray(rec_t, dtype=float)
        T = T - T[0]
        Z = np.asarray(rec_z, dtype=complex)[:, None]
        np.savez(out_file, Z=Z, T=T, profiles=np.array(["ideal"]))
        with self._state_lock:
            self._saved_path = out_file
        print(f"Saved {len(T)} captures ({T[-1]:.1f} s) to {out_file}", flush=True)
        return out_file

    def get_state(self) -> dict:
        with self._state_lock:
            return dict(
                snapshot=self._snapshot,
                error=self._error,
                rx_info=self._rx_info,
                elapsed_s=self._elapsed_s,
                cap_rate_hz=self._cap_rate_hz,
                paused=self.pause_event.is_set(),
                done=self.acq_done.is_set(),
                recording=self._recording,
                saved_path=self._saved_path,
                update_seq=self._update_seq,
                avg_chirps=self.avg_chirps,
                state_secs=dict(self._state_secs),
                apnea_count=self._apnea_count,
                motion_count=self._motion_count,
                br_trend=list(self._br_trend),
                events=list(self._events),
            )

    def get_waterfall(self) -> list[dict]:
        with self._state_lock:
            return list(self._waterfall)

    def get_history(self) -> list[VitalsSnapshot]:
        with self._state_lock:
            return list(self._history)

    def _set_error(self, msg: str) -> None:
        with self._state_lock:
            self._error = msg
        self.stop_event.set()

    def _save_recording_if_requested(self) -> None:
        with self._state_lock:
            if not self._recording or not self._rec_t:
                return
            rec_t = list(self._rec_t)
            rec_z = list(self._rec_z)
            self._rec_t.clear()
            self._rec_z.clear()
            self._recording = False
        out_dir = Path(self.args.save) if self.args.save else None
        self._write_recording(rec_t, rec_z, out_dir=out_dir)

    def _sync_fast_step(self) -> None:
        """In speed=0 (fast/headless) mode, let Thread 2 process each 1 s update."""
        self._step_done.clear()
        self._step_ready.set()
        while not self._step_done.wait(timeout=0.05):
            if self.stop_event.is_set():
                break

    # ------------------------------------------------- Thread 1: acquisition
    def _run_acquisition(self) -> None:
        try:
            if self.args.replay:
                self._run_replay_loop()
            else:
                self._run_radio_loop()
        except BaseException as exc:
            self._set_error(f"{type(exc).__name__}: {exc}")
        finally:
            self._save_recording_if_requested()
            self.acq_done.set()
            self._step_ready.set()

    def _run_replay_loop(self) -> None:
        T, Z, chosen = load_recording(self.args.replay, profile=self.args.profile)
        with self._state_lock:
            self._rx_info = f"Replay profile: {chosen} ({len(T)} captures, {T[-1]:.1f} s)"
        speed = float(self.args.speed)
        t_wall_start = time.monotonic()
        t_rec_start = float(T[0]) if len(T) else 0.0
        pause_offset = 0.0
        next_sync_t = t_rec_start + 1.0

        for i in range(len(T)):
            if self.stop_event.is_set():
                break
            if self.reset_event.is_set():
                self.reset_event.clear()
                t_wall_start = time.monotonic()
                t_rec_start = float(T[i])
                pause_offset = 0.0
                next_sync_t = t_rec_start + 1.0

            if self.pause_event.is_set():
                t_p0 = time.monotonic()
                while self.pause_event.is_set() and not self.stop_event.is_set():
                    time.sleep(0.05)
                pause_offset += time.monotonic() - t_p0
                if self.stop_event.is_set():
                    break

            t_rec = float(T[i])
            if speed > 0.0:
                target_wall = t_wall_start + pause_offset + (t_rec - t_rec_start) / speed
                wait = target_wall - time.monotonic()
                if wait > 0.0:
                    self.stop_event.wait(wait)
                    if self.stop_event.is_set():
                        break

            self.buf.append(t_rec, Z[i])
            with self._state_lock:
                self._elapsed_s = t_rec
                if i >= 10:
                    dt = T[i] - T[i - 10]
                    self._cap_rate_hz = 10.0 / dt if dt > 0 else 0.0

            if self._fast_sync and t_rec >= next_sync_t - 1e-6:
                while next_sync_t <= t_rec + 1e-6:
                    next_sync_t += 1.0
                self._sync_fast_step()

    def _run_radio_loop(self) -> None:
        a = self.args
        cfg, tx, group, refs, n_rx = build_ideal_fmcw(a.fs, a.bw, a.fc)
        radio = None
        try:
            if a.sim:
                radio = make_sim_radio(
                    a.fs, a.fc, n_rx, a.rate,
                    no_ref=a.no_ref, scenario=a.sim_scenario, seed=a.seed,
                )
            else:
                radio = PlutoRadio(
                    a.uri, a.fc, a.fs, 0.8 * a.fs, n_rx,
                    tx_gain=a.tx_gain, rx_gain=a.rx_gain,
                    channels=1 if a.no_ref else 2,
                    tx_gain2=a.tx_gain2, rx_gain2=a.rx_gain2,
                )

            radio.start_tx(tx)
            x0 = np.atleast_2d(radio.capture())
            parts = []
            for idx, ch in enumerate(x0):
                lev = float(10.0 * np.log10(np.mean(np.abs(ch) ** 2) + 1e-20))
                pk = float(np.max(np.abs(ch)))
                label = "RX1" if idx == 0 else "RX2"
                parts.append(f"{label} {lev:.1f} dBFS (pk {pk:.2f})")
                if not a.sim and (lev < -45.0 or pk > 0.95):
                    raise RuntimeError(
                        f"RX{idx + 1} level is too {'low' if lev < -45.0 else 'high'} "
                        f"({lev:.1f} dBFS, peak {pk:.3f}). Check connections and gains."
                    )
                if not a.sim and pk > 0.70:
                    print(f"  NOTE: RX{idx + 1} peak {pk:.2f} is high — lower --rx-gain"
                          f"{'2' if idx == 1 else ''} by 5 dB if 3-8 Hz residual is high.", flush=True)
            rx_summary = "  |  ".join(parts)
            print(f"Started {self.mode_label}: {rx_summary}", flush=True)
            with self._state_lock:
                self._rx_info = rx_summary

            speed = float(a.speed) if a.sim else 1.0
            dt_target = (1.0 / a.rate) / speed if speed > 0.0 else 0.0
            t0 = radio.now()
            t_wall_next = time.monotonic()
            recent_t: list[float] = []
            next_sync_t = 1.0
            i = 0

            while not self.stop_event.is_set():
                if self.pause_event.is_set():
                    while self.pause_event.is_set() and not self.stop_event.is_set():
                        time.sleep(0.05)
                    if self.stop_event.is_set():
                        break
                    # After a pause, flush queued kernel buffers and restart clean
                    if hasattr(radio, "_flush"):
                        radio._flush()
                    self.buf.clear()
                    with self._state_lock:
                        self.engine.reset()
                        self._snapshot = None
                    t_wall_next = time.monotonic()

                if self.reset_event.is_set():
                    self.reset_event.clear()
                    if hasattr(radio, "_flush"):
                        radio._flush()

                if dt_target > 0.0:
                    wait = t_wall_next - time.monotonic()
                    if wait > 0.002:
                        time.sleep(wait - 0.001)
                    while time.monotonic() < t_wall_next and not self.stop_event.is_set():
                        pass
                    t_wall_next += dt_target
                    # Prevent drift burst if processing lagged behind
                    now_wall = time.monotonic()
                    if t_wall_next < now_wall - 0.5:
                        t_wall_next = now_wall

                if self.stop_event.is_set():
                    break

                t_cap = radio.now() - t0
                rx = radio.capture()
                if self.avg_chirps:
                    z, _ = dechirp_capture_avg(rx, tx, refs, group, cfg)
                else:
                    z, _ = fv.dechirp_capture(rx, tx, refs, group, cfg, which=i)
                z0 = complex(z[0])
                self.buf.append(t_cap, z0)
                with self._state_lock:
                    if self._recording:
                        self._rec_t.append(t_cap)
                        self._rec_z.append(z0)

                recent_t.append(t_cap)
                if len(recent_t) > 20:
                    recent_t.pop(0)
                with self._state_lock:
                    self._elapsed_s = t_cap
                    if len(recent_t) >= 2 and recent_t[-1] > recent_t[0]:
                        self._cap_rate_hz = (len(recent_t) - 1) / (recent_t[-1] - recent_t[0])

                i += 1
                if self._fast_sync and t_cap >= next_sync_t - 1e-6:
                    while next_sync_t <= t_cap + 1e-6:
                        next_sync_t += 1.0
                    self._sync_fast_step()
                if a.duration > 0 and t_cap >= a.duration:
                    break
        finally:
            if radio is not None:
                try:
                    radio.stop()
                    if hasattr(radio, "s") and hasattr(radio.s, "rx_destroy_buffer"):
                        radio.s.rx_destroy_buffer()
                except Exception as exc:
                    print(f"Warning while stopping radio: {exc}", file=sys.stderr)

    def _store_snapshot(self, snap: VitalsSnapshot) -> None:
        wf_col = dict(
            t=round(snap.timestamp_s, 2),
            db=[round(float(v), 2) for v in snap.spec_db],
            br_hz=round(snap.br_bpm / 60.0, 4) if snap.br_bpm is not None else None,
            status=snap.status,
        )
        with self._state_lock:
            # Accumulate session time per state
            dt = 0.0
            if self._prev_snap_t is not None and snap.timestamp_s >= self._prev_snap_t:
                dt = min(snap.timestamp_s - self._prev_snap_t, 2.0)
            self._prev_snap_t = snap.timestamp_s
            if snap.status in self._state_secs:
                self._state_secs[snap.status] += dt

            # Log state transition events
            prev = self._prev_status
            if snap.status == "breath_hold":
                self._last_apnea_dur = max(self._last_apnea_dur, snap.apnea_duration_s)
            if snap.status != prev:
                t_fmt = f"{int(snap.timestamp_s // 60):02d}:{snap.timestamp_s % 60:04.1f}"
                if prev == "breath_hold" and self._last_apnea_dur > 0:
                    self._events.append(dict(
                        t=t_fmt, kind="info",
                        msg=f"Breath pause ended ({self._last_apnea_dur:.1f} s)",
                    ))
                    self._last_apnea_dur = 0.0
                if snap.status == "ok":
                    self._events.append(dict(
                        t=t_fmt, kind="ok",
                        msg=f"Breathing locked ({snap.br_bpm:.1f} /min)",
                    ))
                elif snap.status == "breath_hold":
                    self._apnea_count += 1
                    self._events.append(dict(
                        t=t_fmt, kind="alert",
                        msg=f"Breath pause detected ({snap.apnea_duration_s:.0f} s)",
                    ))
                elif snap.status == "moving":
                    self._motion_count += 1
                    m_txt = f" ({snap.phase_mrad:.1f} mrad)" if snap.phase_mrad else ""
                    self._events.append(dict(
                        t=t_fmt, kind="warn",
                        msg=("Large movement / stand-up" if snap.activity == "large_motion" else "Motion detected") + m_txt,
                    ))
                elif snap.status == "no person" and prev is not None:
                    self._events.append(dict(t=t_fmt, kind="muted", msg="Away / no clear breathing"))
                if len(self._events) > 40:
                    self._events = self._events[-40:]
                self._prev_status = snap.status

            # Downsample BR trend (~every 2 s, keep last 300 = 10 min)
            if not self._br_trend or (snap.timestamp_s - self._br_trend[-1]["t"]) >= 1.9:
                self._br_trend.append(dict(
                    t=round(snap.timestamp_s, 1),
                    br=round(snap.br_bpm, 2) if snap.br_bpm is not None else None,
                    status=snap.status,
                ))
                if len(self._br_trend) > 300:
                    self._br_trend = self._br_trend[-300:]

            self._snapshot = snap
            self._history.append(snap)
            self._waterfall.append(wf_col)
            if len(self._waterfall) > 120:
                self._waterfall = self._waterfall[-120:]
            self._update_seq += 1

    # ------------------------------------------------- Thread 2: processing
    def _run_processing(self) -> None:
        """Runs 2 Hz updates (1 Hz in fast/headless sync) over the sliding window."""
        step_s = 1.0 if self._fast_sync else 0.5
        last_update_t = -1.0
        while not self.stop_event.is_set():
            if self._fast_sync:
                self._step_ready.wait(timeout=0.05)
                self._step_ready.clear()
                if self.stop_event.is_set():
                    break
                t_arr, z_arr = self.buf.snapshot(window_s=self.cfg_live.window_s + 0.5)
                if len(t_arr) >= 2 and float(t_arr[-1]) > last_update_t + 1e-6:
                    last_update_t = float(t_arr[-1])
                    self._store_snapshot(self.engine.update(t_arr, z_arr))
                self._step_done.set()
                if self.acq_done.is_set():
                    break
                continue

            if self.pause_event.is_set():
                time.sleep(0.05)
                continue

            t_arr, z_arr = self.buf.snapshot(window_s=self.cfg_live.window_s + 0.5)
            if len(t_arr) >= 2:
                t_now = float(t_arr[-1])
                if last_update_t < 0.0 or t_now < last_update_t or (t_now - last_update_t) >= step_s - 1e-6:
                    last_update_t = t_now
                    self._store_snapshot(self.engine.update(t_arr, z_arr))

            if self.acq_done.is_set():
                t_arr, z_arr = self.buf.snapshot(window_s=self.cfg_live.window_s + 0.5)
                if len(t_arr) >= 2 and float(t_arr[-1]) > last_update_t + 1e-6:
                    self._store_snapshot(self.engine.update(t_arr, z_arr))
                break

            time.sleep(0.02 if (self.args.replay or self.args.sim) and self.args.speed != 1.0 else 0.04)


# ----------------------------------------------------------- Headless runner
def run_headless(ctrl: LiveController) -> int:
    """Run without a GUI window and print every 1 s update."""
    ctrl.start()
    printed = 0
    header = (f"{'t [s]':>6s}  {'status':<10s}  {'BR (/min)':>9s}  {'HR (bpm)':>9s}  "
              f"{'BR SNR':>8s}  {'HR SNR':>8s}  {'3-8 Hz':>9s}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    try:
        while True:
            hist = ctrl.get_history()
            while printed < len(hist):
                s = hist[printed]
                br_s = f"{s.br_bpm:6.2f}" if s.br_bpm is not None else "    --"
                hr_s = f"{s.hr_bpm:6.2f}" if s.hr_bpm is not None else "    --"
                bsnr = f"{s.br_snr_db:5.1f} dB" if s.br_snr_db is not None else "      --"
                hsnr = f"{s.hr_snr_db:5.1f} dB" if s.hr_snr_db is not None else "      --"
                mrad = f"{s.phase_mrad:5.2f} mr" if s.phase_mrad is not None else "       --"
                print(f"{s.timestamp_s:6.1f}  {s.status:<10s}  {br_s:>9s}  {hr_s:>9s}  "
                      f"{bsnr:>8s}  {hsnr:>8s}  {mrad:>9s}", flush=True)
                printed += 1

            st = ctrl.get_state()
            if st["error"]:
                print(f"\nERROR: {st['error']}", file=sys.stderr, flush=True)
                return 1
            if st["done"] and (ctrl._proc_thread is None or not ctrl._proc_thread.is_alive()):
                # Drain any final snapshot
                hist = ctrl.get_history()
                while printed < len(hist):
                    s = hist[printed]
                    br_s = f"{s.br_bpm:6.2f}" if s.br_bpm is not None else "    --"
                    hr_s = f"{s.hr_bpm:6.2f}" if s.hr_bpm is not None else "    --"
                    bsnr = f"{s.br_snr_db:5.1f} dB" if s.br_snr_db is not None else "      --"
                    hsnr = f"{s.hr_snr_db:5.1f} dB" if s.hr_snr_db is not None else "      --"
                    mrad = f"{s.phase_mrad:5.2f} mr" if s.phase_mrad is not None else "       --"
                    print(f"{s.timestamp_s:6.1f}  {s.status:<10s}  {br_s:>9s}  {hr_s:>9s}  "
                          f"{bsnr:>8s}  {hsnr:>8s}  {mrad:>9s}", flush=True)
                    printed += 1
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)
    finally:
        ctrl.stop()

    hist = ctrl.get_history()
    if hist:
        counts = {}
        for s in hist:
            counts[s.status] = counts.get(s.status, 0) + 1
        br_shown = [s.br_bpm for s in hist if s.br_bpm is not None]
        hr_shown = [s.hr_bpm for s in hist if s.hr_bpm is not None]
        print("\nSummary:", flush=True)
        print("  Statuses:", ", ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
        if br_shown:
            print(f"  BR shown ({len(br_shown)} updates): "
                  f"mean {np.mean(br_shown):.2f}, range {min(br_shown):.2f}-{max(br_shown):.2f} /min", flush=True)
        else:
            print("  BR shown: none (--)", flush=True)
        if hr_shown:
            print(f"  HR shown ({len(hr_shown)} updates): "
                  f"mean {np.mean(hr_shown):.2f}, range {min(hr_shown):.2f}-{max(hr_shown):.2f} bpm", flush=True)
        else:
            print("  HR shown: none (--)", flush=True)
    return 0


# ----------------------------------------------------------- Live GUI runner
STATUS_STYLE = {
    "ok":        ("#16a34a", "#dcfce7", "OK"),
    "measuring": ("#b45309", "#fef3c7", "MEASURING"),
    "moving":    ("#dc2626", "#fee2e2", "MOVING"),
    "no person": ("#475569", "#e2e8f0", "NO PERSON"),
}


def run_gui(ctrl: LiveController) -> int:
    """Matplotlib live dashboard refreshed at 10 Hz; never touches the radio."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button

    ctrl.start()

    fig = plt.figure(figsize=(10.5, 6.4), facecolor="#f8fafc")
    try:
        fig.canvas.manager.set_window_title(f"Vitals Radar — {ctrl.mode_label}")
    except Exception:
        pass

    # Top banner
    fig.text(0.04, 0.945, ctrl.mode_label, fontsize=11, fontweight="bold",
             color="#0f172a", va="center")
    status_badge = fig.text(
        0.96, 0.945, "MEASURING", fontsize=11, fontweight="bold",
        color="#b45309", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef3c7", edgecolor="#b45309", lw=1.2),
    )

    # Three metric cards across the top
    card_specs = [
        (0.04, 0.70, 0.28, 0.20, "BREATHING RATE"),
        (0.36, 0.70, 0.28, 0.20, "HEART RATE (unverified)"),
        (0.68, 0.70, 0.28, 0.20, "STATUS & SIGNAL"),
    ]
    card_axes = []
    for x0, y0, w, h, title in card_specs:
        ax_c = fig.add_axes([x0, y0, w, h], facecolor="#ffffff")
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        for sp in ax_c.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(1.0)
        ax_c.text(0.06, 0.86, title, fontsize=8.5, fontweight="bold",
                  color="#64748b", transform=ax_c.transAxes, va="top")
        card_axes.append(ax_c)

    br_val_txt = card_axes[0].text(0.06, 0.44, "--", fontsize=30, fontweight="bold",
                                   color="#0f172a", transform=card_axes[0].transAxes, va="center")
    card_axes[0].text(0.94, 0.40, "/min", fontsize=12, color="#64748b",
                      ha="right", va="center", transform=card_axes[0].transAxes)
    br_sub_txt = card_axes[0].text(0.06, 0.12, "Peak SNR: --", fontsize=8.5,
                                   color="#64748b", transform=card_axes[0].transAxes, va="center")

    hr_val_txt = card_axes[1].text(0.06, 0.44, "--", fontsize=30, fontweight="bold",
                                   color="#0f172a", transform=card_axes[1].transAxes, va="center")
    card_axes[1].text(0.94, 0.40, "bpm", fontsize=12, color="#64748b",
                      ha="right", va="center", transform=card_axes[1].transAxes)
    hr_sub_txt = card_axes[1].text(0.06, 0.12, "Shown only when steady", fontsize=8.5,
                                   color="#64748b", transform=card_axes[1].transAxes, va="center")

    sig_main_txt = card_axes[2].text(0.06, 0.56, "Waiting for signal...", fontsize=11,
                                     fontweight="bold", color="#0f172a",
                                     transform=card_axes[2].transAxes, va="center")
    sig_sub1_txt = card_axes[2].text(0.06, 0.30, "3-8 Hz residual: --", fontsize=8.5,
                                     color="#475569", transform=card_axes[2].transAxes, va="center")
    sig_sub2_txt = card_axes[2].text(0.06, 0.12, "Window: 0 / 30 s", fontsize=8.5,
                                     color="#475569", transform=card_axes[2].transAxes, va="center")

    # Main chest-motion trace plot
    ax = fig.add_axes([0.08, 0.16, 0.88, 0.48], facecolor="#ffffff")
    ax.set_title("Chest-motion trace (band-passed phase of z / mean(z), relative units)",
                 fontsize=10, color="#334155", loc="left", pad=8)
    ax.set_xlabel("Time relative to now (s)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Chest motion (rel. units)", fontsize=9.5, color="#334155")
    ax.set_xlim(-ctrl.cfg_live.window_s, 0.0)
    ax.set_ylim(-2.5, 2.5)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    (trace_line,) = ax.plot([], [], lw=1.8, color="#2563eb")

    # Controls
    ax_pause = fig.add_axes([0.04, 0.03, 0.12, 0.055])
    ax_reset = fig.add_axes([0.175, 0.03, 0.11, 0.055])
    btn_pause = Button(ax_pause, "Pause", color="#e2e8f0", hovercolor="#cbd5e1")
    btn_reset = Button(ax_reset, "Reset", color="#e2e8f0", hovercolor="#cbd5e1")

    def on_pause(_event):
        paused = ctrl.toggle_pause()
        btn_pause.label.set_text("Resume" if paused else "Pause")

    def on_reset(_event):
        ctrl.request_reset()

    btn_pause.on_clicked(on_pause)
    btn_reset.on_clicked(on_reset)

    footer_txt = fig.text(
        0.31, 0.068,
        "Student experiment — not a medical device.",
        fontsize=8.5, color="#64748b", va="center",
    )
    info_txt = fig.text(
        0.31, 0.035, "", fontsize=8.5, color="#475569", ha="left", va="center"
    )

    def refresh(_frame):
        st = ctrl.get_state()
        snap: VitalsSnapshot | None = st["snapshot"]

        if st["error"]:
            status_badge.set_text("ERROR")
            status_badge.set_color("#dc2626")
            status_badge.set_bbox(dict(boxstyle="round,pad=0.35", facecolor="#fee2e2", edgecolor="#dc2626", lw=1.2))
            sig_main_txt.set_text("Acquisition stopped")
            sig_sub1_txt.set_text(st["error"][:46])
            sig_sub2_txt.set_text(st["error"][46:92])
            return (trace_line,)

        if snap is not None:
            fg, bg, label = STATUS_STYLE.get(snap.status, ("#475569", "#e2e8f0", snap.status.upper()))
            if st["paused"]:
                label = "PAUSED"
                fg, bg = "#475569", "#e2e8f0"
            status_badge.set_text(label)
            status_badge.set_color(fg)
            status_badge.set_bbox(dict(boxstyle="round,pad=0.35", facecolor=bg, edgecolor=fg, lw=1.2))

            br_val_txt.set_text(f"{snap.br_bpm:.1f}" if snap.br_bpm is not None else "--")
            hr_val_txt.set_text(f"{snap.hr_bpm:.0f}" if snap.hr_bpm is not None else "--")

            br_sub_txt.set_text(
                f"Peak SNR: {snap.br_snr_db:.1f} dB" if snap.br_snr_db is not None else "Peak SNR: --"
            )
            if snap.hr_bpm is not None and snap.hr_snr_db is not None:
                hr_sub_txt.set_text(f"Peak SNR: {snap.hr_snr_db:.1f} dB (steady)")
            elif snap.hr_snr_db is not None:
                hr_sub_txt.set_text(f"Peak SNR: {snap.hr_snr_db:.1f} dB (not steady)")
            else:
                hr_sub_txt.set_text("Shown only when steady")

            sig_main_txt.set_text(snap.status_detail)
            sig_sub1_txt.set_text(
                f"3-8 Hz residual: {snap.phase_mrad:.2f} mrad" if snap.phase_mrad is not None
                else "3-8 Hz residual: --"
            )
            sig_sub2_txt.set_text(
                f"Window: {min(snap.window_filled_s, ctrl.cfg_live.window_s):.0f} / {ctrl.cfg_live.window_s:.0f} s"
            )

            if len(snap.trace_t) >= 2:
                trace_line.set_data(snap.trace_t, snap.trace_y)
                span = max(float(np.max(np.abs(snap.trace_y))) * 1.25, 2.5)
                ax.set_ylim(-span, span)
        else:
            sig_sub2_txt.set_text(f"Elapsed: {st['elapsed_s']:.1f} s")

        done_tag = "  |  Finished" if st["done"] else ""
        rx_part = f"{st['rx_info']}  |  " if st["rx_info"] else ""
        info_txt.set_text(f"{rx_part}t={st['elapsed_s']:.1f} s ({st['cap_rate_hz']:.1f} Hz){done_tag}")
        return (trace_line,)

    # 10 Hz GUI refresh (100 ms), as specified in Section 6
    anim = FuncAnimation(fig, refresh, interval=100, blit=False, cache_frame_data=False)
    fig._anim_ref = anim  # prevent garbage collection

    def on_close(_event):
        ctrl.stop()

    fig.canvas.mpl_connect("close_event", on_close)

    # Allow clean Ctrl+C exit
    signal.signal(signal.SIGINT, lambda *_: plt.close(fig))

    try:
        plt.show()
    finally:
        ctrl.stop()

    st = ctrl.get_state()
    if st["error"]:
        print(f"ERROR: {st['error']}", file=sys.stderr)
        return 1
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Real-time breathing and heart-rate radar monitor (Pluto+ SDR)."
    )
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sim", action="store_true", help="Run with software SimRadio (no hardware)")
    src.add_argument("--replay", type=str, default=None, help="Replay a saved sensing_raw*.npz recording")

    ap.add_argument("--sim-scenario", choices=["normal", "empty", "moving", "breath_hold"], default="normal",
                    help="Simulation scenario when --sim is set (default: normal)")
    ap.add_argument("--single-chirp", action="store_true",
                    help="Use 1 chirp per capture instead of coherent 8-chirp averaging")
    ap.add_argument("--profile", default="ideal", help="Column to read in --replay mode (default: ideal)")
    ap.add_argument("--speed", type=float, default=None,
                    help="Playback speed multiplier for --replay / --sim (default: 1.0 GUI, 0 headless)")
    ap.add_argument("--headless", action="store_true",
                    help="Print 1 Hz updates to terminal without opening a GUI window")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="Stop after N seconds (0 = run continuously; default 60 in --headless --sim)")
    ap.add_argument("--window", type=float, default=30.0, help="Sliding window length [s] (default: 30)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for --sim")

    # Hardware / radio parameters (defaults = working setup from Section 2)
    ap.add_argument("--uri", default="ip:192.168.2.1", help="Pluto+ URI")
    ap.add_argument("--fc", type=float, default=5.8e9, help="Carrier frequency [Hz] (5725-5875 MHz)")
    ap.add_argument("--fs", type=float, default=30.72e6, help="Sample rate [Hz]")
    ap.add_argument("--bw", type=float, default=20e6, help="Chirp sweep bandwidth [Hz]")
    ap.add_argument("--rate", type=float, default=20.0, help="Slow-time capture rate [Hz]")
    ap.add_argument("--tx-gain", type=float, default=0.0, help="TX1 gain [dB] (default: 0)")
    ap.add_argument("--rx-gain", type=float, default=40.0, help="RX1 gain [dB] (default: 40)")
    ap.add_argument("--tx-gain2", type=float, default=-5.0, help="TX2 ref loop gain [dB] (default: -5)")
    ap.add_argument("--rx-gain2", type=float, default=45.0, help="RX2 ref loop gain [dB] (default: 45)")
    ap.add_argument("--no-ref", action="store_true", help="Single channel (no RX2 cable reference)")

    # Extras
    ap.add_argument("--pace", type=float, default=0.0,
                    help="Optional pacing beeps [breaths/min] in hardware mode")
    ap.add_argument("--save", type=str, default=None,
                    help="Optional folder to save sensing_raw.npz on exit")

    args = ap.parse_args(argv)
    if args.headless and args.sim and args.duration <= 0:
        args.duration = 60.0
    if args.speed is None:
        args.speed = 0.0 if (args.headless and (args.replay or args.sim)) else 1.0
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    ctrl = LiveController(args)
    if args.headless:
        return run_headless(ctrl)
    return run_gui(ctrl)


if __name__ == "__main__":
    raise SystemExit(main())
