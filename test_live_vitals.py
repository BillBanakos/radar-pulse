"""Automated tests for RadarPulse (DSP engine, replay, simulation, and Web API)."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.request
import numpy as np

import benchmark as bm
import fmcw_vitals as fv
import live_vitals as lv
import radar_pulse as rp
from vitals_engine import LiveConfig, VitalsEngine, load_recording


def _make_synthetic_slow_time(duration_s=60.0, fs_slow=20.0, br_bpm=None, hr_bpm=None,
                              br_amp_m=4e-3, hr_amp_m=0.25e-3, noise_std=6e-4,
                              extra_motion=False, transient_disturbance=False, seed=42):
    """Generate synthetic slow-time complex samples Z(t) mimicking 5.8 GHz radar."""
    rng = np.random.default_rng(seed)
    lam = fv.C0 / 5.8e9
    t = np.arange(0.0, duration_s, 1.0 / fs_slow)
    z = np.ones_like(t, dtype=complex) * np.exp(0.3j)
    if br_bpm is not None or hr_bpm is not None or extra_motion:
        disp = np.zeros_like(t)
        if br_bpm is not None:
            disp += br_amp_m * np.sin(2.0 * np.pi * (br_bpm / 60.0) * t + 0.5)
        if hr_bpm is not None:
            disp += hr_amp_m * np.sin(2.0 * np.pi * (hr_bpm / 60.0) * t + 1.1)
        if extra_motion:
            for fm in np.linspace(0.5, 6.5, 20):
                disp += 1.0e-3 * np.sin(2.0 * np.pi * fm * t + rng.uniform(0, 2 * np.pi))
        z = z + 0.03 * np.exp(-4j * np.pi * disp / lam)
    if transient_disturbance:
        mask = (t >= 25.0) & (t <= 28.0)
        z[mask] += 0.008 * np.exp(1j * 2.0 * np.pi * 0.25 * t[mask])
    z = z + noise_std * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
    return t, z


def _run_controller_fast(argv):
    args = lv.parse_args(argv)
    ctrl = lv.LiveController(args)
    ctrl.start()
    ctrl._acq_thread.join(timeout=60.0)
    ctrl._proc_thread.join(timeout=10.0)
    ctrl.stop()
    st = ctrl.get_state()
    if st["error"]:
        raise AssertionError(f"Controller error: {st['error']}")
    return ctrl.get_history(), st


class TestRadarPulse(unittest.TestCase):
    def test_sim_normal_finds_br_and_hr(self):
        """--sim finds 16.2 /min and 70.2 bpm and populates waterfall spectrum."""
        hist, _ = _run_controller_fast(["--sim", "--headless", "--duration", "40"])
        ok_snaps = [s for s in hist if s.status == "ok"]
        self.assertGreaterEqual(len(ok_snaps), 15)
        for s in ok_snaps:
            self.assertIsNotNone(s.br_bpm)
            self.assertLess(abs(s.br_bpm - 16.2), 0.5)
            self.assertEqual(len(s.spec_freqs), len(s.spec_db))
        hr_snaps = [s for s in ok_snaps if s.hr_bpm is not None]
        self.assertGreaterEqual(len(hr_snaps), 10)
        for s in hr_snaps:
            self.assertLess(abs(s.hr_bpm - 70.2), 0.5)

    def test_sim_empty_reports_no_person_and_no_rates(self):
        """Empty-chair simulation: status 'no person', never shows BR or HR."""
        hist, _ = _run_controller_fast(["--sim", "--sim-scenario", "empty", "--headless", "--duration", "40"])
        after_lock = [s for s in hist if s.timestamp_s >= 18.0]
        self.assertGreaterEqual(len(after_lock), 15)
        for s in hist:
            self.assertNotEqual(s.status, "ok")
            self.assertIsNone(s.br_bpm)
            self.assertIsNone(s.hr_bpm)
        self.assertTrue(all(s.status == "no person" for s in after_lock))

    def test_sim_moving_reports_moving_and_no_rates(self):
        """Moving-person simulation: status 'moving' quickly, never shows BR or HR."""
        hist, _ = _run_controller_fast(["--sim", "--sim-scenario", "moving", "--headless", "--duration", "30"])
        after_short = [s for s in hist if s.timestamp_s >= 4.0]
        self.assertGreaterEqual(len(after_short), 20)
        for s in hist:
            self.assertNotEqual(s.status, "ok")
            self.assertIsNone(s.br_bpm)
            self.assertIsNone(s.hr_bpm)
        self.assertTrue(all(s.status == "moving" for s in after_short))

    def test_natural_varying_breathing_tracks_continuously(self):
        """Non-steady breathing (11 -> 18 /min) stays tracked without dropping out."""
        rng = np.random.default_rng(1)
        lam = fv.C0 / 5.8e9
        t = np.arange(0.0, 60.0, 0.05)
        f_t = np.linspace(11.0 / 60.0, 18.0 / 60.0, len(t))
        phase_b = 2.0 * np.pi * np.cumsum(f_t) * 0.05
        z = (np.exp(0.2j) + 0.03 * np.exp(-4j * np.pi * (4e-3 * np.sin(phase_b)) / lam)
             + 6e-4 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t))))

        eng = VitalsEngine(LiveConfig())
        snaps = [eng.update(t[t <= te], z[t <= te]) for te in np.arange(1.0, 60.0, 0.5)]
        ok_snaps = [s for s in snaps if s.status == "ok"]
        self.assertGreaterEqual(len(ok_snaps), 70)
        # Rate increases naturally over the recording
        self.assertLess(ok_snaps[0].br_bpm, 13.5)
        self.assertGreater(ok_snaps[-1].br_bpm, 15.0)

    def test_stand_up_motion_fast_detect_and_recovery(self):
        """Mid-recording stand-up triggers moving in <=1s and recovers to ok cleanly."""
        rng = np.random.default_rng(2)
        lam = fv.C0 / 5.8e9
        t = np.arange(0.0, 65.0, 0.05)
        z = (np.exp(0.2j) + 0.03 * np.exp(-4j * np.pi * (4e-3 * np.sin(2 * np.pi * 0.25 * t)) / lam)
             + 6e-4 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t))))
        mm = (t >= 30.0) & (t <= 33.0)
        for fm in np.linspace(1.0, 6.5, 15):
            z[mm] += 0.03 * np.exp(-4j * np.pi * (1.2e-3 * np.sin(2 * np.pi * fm * t[mm])) / lam) - 0.03

        eng = VitalsEngine(LiveConfig())
        snaps = [eng.update(t[t <= te], z[t <= te]) for te in np.arange(1.0, 65.0, 0.5)]
        moving_ts = [s.timestamp_s for s in snaps if s.status == "moving"]
        self.assertTrue(len(moving_ts) >= 4)
        self.assertLessEqual(moving_ts[0], 31.0)
        self.assertLessEqual(moving_ts[-1], 36.5)
        recovered = [s for s in snaps if s.timestamp_s > 36.5 and s.status == "ok"]
        self.assertGreaterEqual(len(recovered), 15)
        self.assertLess(abs(recovered[-1].br_bpm - 15.0), 1.0)

    def test_replay_paced_12_and_15_bpm(self):
        """Replay mode accuracy for 12 /min and 15 /min multi-profile .npz recordings."""
        with tempfile.TemporaryDirectory() as tmp:
            for target_br in (12.0, 15.0):
                t, z_ideal = _make_synthetic_slow_time(duration_s=60.0, br_bpm=target_br, hr_bpm=None)
                Z = np.column_stack([z_ideal, z_ideal, z_ideal, np.zeros_like(z_ideal), np.zeros_like(z_ideal)])
                p = Path(tmp) / f"sens_{int(target_br)}.npz"
                np.savez(p, Z=Z, T=t, profiles=np.array(["ideal", "A100", "B100", "A100x", "B100x"]))

                hist, _ = _run_controller_fast(["--replay", str(p), "--headless"])
                ok_snaps = [s for s in hist if s.status == "ok"]
                self.assertGreaterEqual(len(ok_snaps), 30)
                for s in ok_snaps:
                    self.assertLess(abs(s.br_bpm - target_br), 1.0)
                    self.assertIsNone(s.hr_bpm)

    def test_empty_chair_with_transient_disturbance_shows_no_rates(self):
        """Short disturbance in empty room must not pass confirmation."""
        with tempfile.TemporaryDirectory() as tmp:
            t, z = _make_synthetic_slow_time(duration_s=60.0, br_bpm=None, hr_bpm=None,
                                             transient_disturbance=True, seed=7)
            p = Path(tmp) / "empty_disturbed.npz"
            np.savez(p, Z=z[:, None], T=t, profiles=np.array(["ideal"]))
            hist, _ = _run_controller_fast(["--replay", str(p), "--headless"])
            for s in hist:
                self.assertNotEqual(s.status, "ok")
                self.assertIsNone(s.br_bpm)
                self.assertIsNone(s.hr_bpm)

    def test_profile_x_rejected(self):
        """A100x / B100x contain added noise and must be rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rec.npz"
            np.savez(p, Z=np.ones((10, 2), complex), T=np.arange(10) / 20.0,
                     profiles=np.array(["ideal", "A100x"]))
            with self.assertRaises(ValueError):
                load_recording(p, profile="A100x")

    def test_hardware_ism_band_guard(self):
        """Hardware mode refuses carriers outside 5725-5875 MHz."""
        args = rp.parse_args(["--fc", "1e9"])
        ctrl = lv.LiveController(args)
        with self.assertRaises(SystemExit):
            ctrl.start()

    def test_web_ui_server_and_api(self):
        """Web server serves dark HTML dashboard and working JSON/POST endpoints."""
        with tempfile.TemporaryDirectory() as tmp:
            t, z = _make_synthetic_slow_time(duration_s=35.0, br_bpm=15.0, hr_bpm=72.0)
            rec = Path(tmp) / "demo.npz"
            np.savez(rec, Z=z[:, None], T=t, profiles=np.array(["ideal"]))

            args = rp.parse_args(["--replay", str(rec), "--speed", "0", "--port", "0", "--no-browser"])
            ctrl = lv.LiveController(args)
            shutdown = threading.Event()
            ctrl.start()
            ctrl._acq_thread.join(timeout=10.0)
            ctrl._proc_thread.join(timeout=5.0)

            handler_cls = rp.make_handler(ctrl, shutdown)
            srv, port = rp._bind_server("127.0.0.1", 0, handler_cls)
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("RadarPulse", html)
                self.assertIn("wfCanvas", html)
                self.assertIn("iqCanvas", html)
                self.assertNotIn("(mm)", html)

                state = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
                self.assertIsNotNone(state["vitals"])
                self.assertEqual(state["vitals"]["status"], "ok")
                self.assertLess(abs(state["vitals"]["br_bpm"] - 15.0), 1.0)
                self.assertGreater(len(state["waterfall"]), 10)
                self.assertGreater(len(state["vitals"]["iq_i"]), 10)
                self.assertIn("session", state)

                csv_text = urllib.request.urlopen(f"{base}/api/export.csv").read().decode("utf-8")
                self.assertTrue(csv_text.startswith("time_s,status,activity,presence_pct,br_bpm"))
                self.assertIn("br_est_bpm", state["vitals"])
                self.assertIn("hr_est_bpm", state["vitals"])
                self.assertIn("presence_pct", state["vitals"])
                self.assertIn("assessment", state["vitals"])

                req = urllib.request.Request(f"{base}/api/pause", data=b"", method="POST")
                res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertTrue(res["paused"])

                req2 = urllib.request.Request(f"{base}/api/reset", data=b"", method="POST")
                res2 = json.loads(urllib.request.urlopen(req2).read().decode("utf-8"))
                self.assertTrue(res2["ok"])
            finally:
                shutdown.set()
                srv.shutdown()
                srv.server_close()
                ctrl.stop()

    def test_breath_hold_detection_and_clean_hr(self):
        """Breath-hold scenario triggers breath_hold alert and reads clean HR."""
        hist, _ = _run_controller_fast([
            "--sim", "--sim-scenario", "breath_hold", "--headless", "--duration", "50"
        ])
        holds = [s for s in hist if s.status == "breath_hold"]
        self.assertGreaterEqual(len(holds), 3)
        self.assertTrue(any(s.hr_bpm is not None and abs(s.hr_bpm - 72.0) < 1.5 for s in holds))

    def test_benchmark_ab_sim_shows_coherent_gain(self):
        """8-chirp coherent averaging beats 1-chirp by >6 dB in simulation."""
        res = bm.run_ab_chirp_test(hardware=False, duration_s=18.0)
        self.assertGreater(res["snr_gain_db"], 6.0)
        self.assertLess(res["eight_chirp_mrad"], res["one_chirp_mrad"] * 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
