#!/usr/bin/env python3
"""RadarPulse — Real-time 5.8 GHz FMCW radar breathing & heart-rate monitor.

Launches a modern dark Web UI (zero extra dependencies; opens in your browser)
backed by Pluto+ SDR hardware, software simulation (--sim), or saved recordings
(--replay).

Examples:
    python radar_pulse.py                         # Live 5.8 GHz Pluto+ hardware
    python radar_pulse.py --sim                   # Software simulation (no radio)
    python radar_pulse.py --replay sens5.npz      # Replay saved recording
    python radar_pulse.py --pace 15               # Live hardware with 15 /min beeps
    python radar_pulse.py --sim --headless        # Terminal-only mode

Student experiment — not a medical device.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser

import live_vitals as lv

WEB_DIR = Path(__file__).resolve().parent / "web"


def _serialize_state(ctrl: lv.LiveController, include_waterfall: bool = False, last_seq: int = -1) -> dict:
    st = ctrl.get_state()
    snap = st["snapshot"]
    payload = dict(
        mode=ctrl.mode_label,
        is_hardware=ctrl.is_hardware,
        is_sim=bool(ctrl.args.sim),
        is_replay=bool(ctrl.args.replay),
        window_max_s=ctrl.cfg_live.window_s,
        moving_threshold_mrad=ctrl.cfg_live.moving_mrad,
        elapsed_s=round(st["elapsed_s"], 2),
        cap_rate_hz=round(st["cap_rate_hz"], 1),
        rx_info=st["rx_info"],
        paused=st["paused"],
        done=st["done"],
        recording=st["recording"],
        saved_path=str(st["saved_path"]) if st["saved_path"] else None,
        error=st["error"],
        seq=st["update_seq"],
        avg_chirps=st["avg_chirps"],
        session=dict(
            state_secs={k: round(v, 1) for k, v in st["state_secs"].items()},
            apnea_count=st["apnea_count"],
            motion_count=st["motion_count"],
            br_trend=st["br_trend"],
            events=st["events"][-15:],
        ),
    )

    if snap is not None:
        t_arr = snap.trace_t
        y_arr = snap.trace_y
        step = max(1, len(t_arr) // 300)
        payload["vitals"] = dict(
            status=snap.status,
            status_detail=snap.status_detail,
            activity=snap.activity,
            br_bpm=round(snap.br_bpm, 1) if snap.br_bpm is not None else None,
            hr_bpm=round(snap.hr_bpm, 1) if snap.hr_bpm is not None else None,
            br_est_bpm=round(snap.br_est_bpm, 1) if snap.br_est_bpm is not None else None,
            hr_est_bpm=round(snap.hr_est_bpm, 1) if snap.hr_est_bpm is not None else None,
            br_conf=int(snap.br_conf),
            hr_conf=int(snap.hr_conf),
            hr_harmonic_note=snap.hr_harmonic_note,
            last_clean_br_bpm=round(snap.last_clean_br_bpm, 1) if snap.last_clean_br_bpm is not None else None,
            presence_pct=int(snap.presence_pct),
            br_depth_rel=round(snap.br_depth_rel, 2),
            br_depth_label=snap.br_depth_label,
            br_regularity_pct=int(snap.br_regularity_pct),
            doppler_rate_mrads=round(snap.doppler_rate_mrads, 1),
            assessment=snap.assessment,
            br_raw_bpm=round(snap.br_raw_bpm, 1) if snap.br_raw_bpm is not None else None,
            hr_raw_bpm=round(snap.hr_raw_bpm, 1) if snap.hr_raw_bpm is not None else None,
            br_snr_db=round(snap.br_snr_db, 1) if snap.br_snr_db is not None else None,
            hr_snr_db=round(snap.hr_snr_db, 1) if snap.hr_snr_db is not None else None,
            phase_mrad=round(snap.phase_mrad, 2) if snap.phase_mrad is not None else None,
            apnea_duration_s=round(snap.apnea_duration_s, 1),
            window_filled_s=round(snap.window_filled_s, 1),
            timestamp_s=round(snap.timestamp_s, 2),
            trace_t=[round(float(v), 2) for v in t_arr[::step]],
            trace_y=[round(float(v), 2) for v in y_arr[::step]],
            iq_i=[round(float(v), 2) for v in snap.iq_i],
            iq_q=[round(float(v), 2) for v in snap.iq_q],
        )
    else:
        payload["vitals"] = None

    if include_waterfall:
        payload["spec_freqs"] = [round(float(v), 3) for v in ctrl.engine._spec_grid]
        payload["waterfall"] = ctrl.get_waterfall()
    elif snap is not None and st["update_seq"] != last_seq:
        wf = ctrl.get_waterfall()
        if wf:
            payload["waterfall_col"] = wf[-1]

    return payload


def make_handler(ctrl: lv.LiveController, shutdown_event: threading.Event):
    index_html = (WEB_DIR / "index.html").read_bytes()

    class RadarHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            # Keep terminal output clean
            return

        def _send_json(self, data: dict, status: int = 200) -> None:
            body = json.dumps(data, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(index_html)
                return

            if self.path == "/api/state":
                self._send_json(_serialize_state(ctrl, include_waterfall=True))
                return

            if self.path == "/api/export.csv":
                rows = ["time_s,status,activity,presence_pct,br_bpm,br_est_bpm,br_conf,hr_bpm,hr_est_bpm,hr_conf,br_depth,br_regularity_pct,doppler_mrads,br_snr_db,hr_snr_db,motion_mrad,apnea_s"]
                for s in ctrl.get_history():
                    rows.append(
                        f"{s.timestamp_s:.2f},{s.status},{s.activity},{s.presence_pct},"
                        f"{'' if s.br_bpm is None else f'{s.br_bpm:.2f}'},"
                        f"{'' if s.br_est_bpm is None else f'{s.br_est_bpm:.2f}'},{s.br_conf},"
                        f"{'' if s.hr_bpm is None else f'{s.hr_bpm:.2f}'},"
                        f"{'' if s.hr_est_bpm is None else f'{s.hr_est_bpm:.2f}'},{s.hr_conf},"
                        f"{s.br_depth_label},{s.br_regularity_pct},{s.doppler_rate_mrads:.1f},"
                        f"{'' if s.br_snr_db is None else f'{s.br_snr_db:.2f}'},"
                        f"{'' if s.hr_snr_db is None else f'{s.hr_snr_db:.2f}'},"
                        f"{'' if s.phase_mrad is None else f'{s.phase_mrad:.3f}'},"
                        f"{s.apnea_duration_s:.1f}"
                    )
                body = ("\n".join(rows) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="radarpulse_session.csv"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                try:
                    init_data = _serialize_state(ctrl, include_waterfall=True)
                    last_seq = init_data["seq"]
                    self.wfile.write(
                        f"event: init\ndata: {json.dumps(init_data, separators=(',', ':'))}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

                    while not shutdown_event.is_set():
                        frame = _serialize_state(ctrl, include_waterfall=False, last_seq=last_seq)
                        last_seq = frame["seq"]
                        msg = f"event: frame\ndata: {json.dumps(frame, separators=(',', ':'))}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                        time.sleep(0.1)  # 10 Hz live UI stream
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
                return

            self.send_error(404, "Not Found")

        def do_POST(self):
            # Drain any request body cleanly
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                self.rfile.read(length)

            if self.path == "/api/pause":
                paused = ctrl.toggle_pause()
                self._send_json(dict(paused=paused))
                return
            if self.path == "/api/reset":
                ctrl.request_reset()
                self._send_json(dict(ok=True))
                return
            if self.path == "/api/record":
                res = ctrl.toggle_recording()
                self._send_json(res)
                return
            self.send_error(404, "Not Found")

    return RadarHTTPHandler


def _bind_server(host: str, port: int, handler_cls) -> tuple[ThreadingHTTPServer, int]:
    """Bind to requested port, or fall back to an ephemeral free port if busy."""
    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    try:
        srv = ReusableHTTPServer((host, port), handler_cls)
        return srv, srv.server_address[1]
    except OSError:
        srv = ReusableHTTPServer((host, 0), handler_cls)
        return srv, srv.server_address[1]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="RadarPulse: Real-time 5.8 GHz FMCW breathing & heart-rate radar monitor."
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
                    help="Playback speed multiplier for --replay / --sim (default: 1.0 UI, 0 headless)")
    ap.add_argument("--headless", action="store_true", help="Print updates to terminal without Web UI")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="Stop after N seconds (0 = continuous; default 60 in --headless --sim)")
    ap.add_argument("--window", type=float, default=30.0, help="Max sliding window [s] (default: 30)")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for --sim")

    # Web UI options
    ap.add_argument("--host", default="127.0.0.1", help="Web UI bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Web UI port (default: 8080)")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")

    # Hardware / radio parameters (defaults = verified 5.8 GHz setup)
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
    ap.add_argument("--pace", type=float, default=0.0, help="Optional pacing beeps [breaths/min]")
    ap.add_argument("--save", type=str, default=None, help="Auto-save sensing_raw.npz to this folder")

    args = ap.parse_args(argv)
    if args.headless and args.sim and args.duration <= 0:
        args.duration = 60.0
    if args.speed is None:
        args.speed = 0.0 if (args.headless and (args.replay or args.sim)) else 1.0
    return args


def run_web(ctrl: lv.LiveController, host: str = "127.0.0.1", port: int = 8080,
            open_browser: bool = True) -> int:
    shutdown_event = threading.Event()
    ctrl.start()
    handler_cls = make_handler(ctrl, shutdown_event)
    server, actual_port = _bind_server(host, port, handler_cls)
    url = f"http://{host}:{actual_port}"
    print(f"RadarPulse dashboard running at {url}  (Press Ctrl+C to stop)", flush=True)

    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
    srv_thread.start()

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        while srv_thread.is_alive():
            st = ctrl.get_state()
            if st["error"]:
                print(f"\nERROR: {st['error']}", file=sys.stderr, flush=True)
                # Keep server alive briefly so browser receives the error banner
                time.sleep(0.5)
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nStopping RadarPulse...", flush=True)
    finally:
        shutdown_event.set()
        server.shutdown()
        server.server_close()
        ctrl.stop()

    return 1 if ctrl.get_state()["error"] else 0


def main(argv=None) -> int:
    args = parse_args(argv)
    ctrl = lv.LiveController(args)
    if args.headless:
        return lv.run_headless(ctrl)
    return run_web(ctrl, host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
