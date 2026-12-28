#!/usr/bin/env python3
"""Sensing test: monostatic FMCW vital signs with each LO profile.

Hardware (Pluto+ in 2R2T mode):
  TX1 -> antenna, RX1 <- antenna (two 5.8 GHz antennas side by side, ~10 cm
  apart, both pointing at the chest of a seated person at ~1 m);
  TX2 -> SMA cable + 30 dB attenuation -> RX2 (reference loop).
All profiles run interleaved in the same Tx buffer, so they observe the same
breathing and heartbeat.  A profile with suffix 'x' uses an Rx reference with
an independent noise realisation (no shared LO): the control case that shows
the range-correlation effect.

    python run_sensing.py --sim
    python run_sensing.py --sim --no-ref     # shows why the RX2 reference is needed
    python run_sensing.py --uri ip:192.168.2.1 --duration 60 --br-ref 15 --hr-ref 68
"""
import argparse
import json
import threading
import time
from pathlib import Path
import numpy as np

import lo_models as lo
import fmcw_vitals as fv
from radio import PlutoRadio, SimRadio

ap = argparse.ArgumentParser()
ap.add_argument("--uri", default="ip:192.168.2.1")
ap.add_argument("--sim", action="store_true")
ap.add_argument("--fc", type=float, default=5.8e9)
ap.add_argument("--fs", type=float, default=30.72e6)
ap.add_argument("--bw", type=float, default=20e6)
ap.add_argument("--tx-gain", type=float, default=-10)
ap.add_argument("--rx-gain", type=float, default=40)
ap.add_argument("--tx-gain2", type=float, default=-15, help="TX2, reference loop")
ap.add_argument("--rx-gain2", type=float, default=40, help="RX2, reference loop")
ap.add_argument("--duration", type=float, default=60.0, help="seconds")
ap.add_argument("--delay", type=float, default=0, help="seconds to sit down and settle before recording")
ap.add_argument("--pace", type=float, default=0,
                help="breaths/min played as beeps (high = in, low = out); becomes the BR reference")
ap.add_argument("--rate", type=float, default=20.0, help="captures per second (target)")
ap.add_argument("--profiles", nargs="+", default=["ideal", "A100", "B100", "A100x", "B100x"])
ap.add_argument("--no-ref", action="store_true", help="single channel, no RX2 cable reference")
ap.add_argument("--br-ref", type=float, default=None, help="reference breaths/min")
ap.add_argument("--hr-ref", type=float, default=None, help="reference beats/min (oximeter)")
ap.add_argument("--out", default="results")
a = ap.parse_args()
if a.pace:
    a.br_ref = a.pace


def beeper(stop, half):
    """High beep = breathe in, low beep = breathe out, every `half` seconds,
    on an absolute time grid (the errors do not add up)."""
    try:
        from winsound import Beep
    except ImportError:                              # not Windows: terminal bell
        def Beep(f, ms):
            print("\a", end="", flush=True)
    t0, i = time.monotonic(), 0
    while not stop.wait(max(0.0, t0 + i * half - time.monotonic())):
        Beep(880 if i % 2 == 0 else 440, 150)
        i += 1
Path(a.out).mkdir(parents=True, exist_ok=True)

cfg = fv.FmcwCfg(fs=a.fs, bw=a.bw, fc=a.fc)
G = len(a.profiles)
cfg.k_chirps = 8 * G
n_buf = cfg.k_chirps * cfg.n_period
rng = np.random.default_rng(7)

base = [p.rstrip("x") for p in a.profiles]
phis_tx = [lo.synth_phase(b, n_buf, cfg.fs, rng) for b in base]
tx, group = fv.build_tx(cfg, phis_tx)
# Control case ('x'): Tx and Rx LO independent.  The known noise of the cyclic Tx
# buffer cancels as with a shared LO; two fresh realisations psi1 - psi2 (one
# per LO) are added in the reference.  A pool of references is used because the
# buffer holds only 8 chirps per profile: one fixed reference would repeat the
# same 8 noise values every 8 captures (tones at 2.5, 5, 7.5 Hz, not noise).
N_POOL = 32 if any(p.endswith("x") for p in a.profiles) else 1


def fresh_ref(p, b, phi):
    if not p.endswith("x"):
        return None
    return phi + lo.synth_phase(b, n_buf, cfg.fs, rng) - lo.synth_phase(b, n_buf, cfg.fs, rng)


refs_pool = [fv.make_refs(tx, phis_tx, [fresh_ref(p, b, f) for p, b, f in
                                        zip(a.profiles, base, phis_tx)], group, cfg)
             for _ in range(N_POOL)]
n_rx = n_buf + 2 * cfg.n_period          # one extra chirp period: no wrap-around

if a.sim:
    lam = fv.C0 / a.fc
    truth = dict(R0=1.0, fb=0.27, Ab=4e-3, fh=1.17, Ah=0.25e-3)

    def chest(t):
        return (truth["R0"] + truth["Ab"] * np.sin(2 * np.pi * truth["fb"] * t)
                + truth["Ah"] * np.sin(2 * np.pi * truth["fh"] * t))

    def paths(t):
        d0 = 40.37                                   # Tx->Rx pipeline + leakage [samples]
        R = chest(t)
        ant = [(d0, 1.0),                                              # leakage
               (d0 + 2 * R / fv.C0 * a.fs, 10 ** (-25 / 20) * np.exp(-4j * np.pi * R / lam)),
               (d0 + 7.0 / fv.C0 * a.fs, 10 ** (-28 / 20) * np.exp(1j * 1.3))]  # wall 3.5 m
        loop = [(d0 + 0.05, 0.5 * np.exp(0.4j))]      # TX2 -> cable -> RX2
        return ant if a.no_ref else [ant, loop]
    radio = SimRadio(a.fs, n_rx, paths, snr_db=35, fc=a.fc, frame_dt=1 / a.rate)
    a.br_ref, a.hr_ref = 60 * truth["fb"], 60 * truth["fh"]
else:
    radio = PlutoRadio(a.uri, a.fc, a.fs, 0.8 * a.fs, n_rx, a.tx_gain, a.rx_gain,
                       channels=1 if a.no_ref else 2, tx_gain2=a.tx_gain2, rx_gain2=a.rx_gain2)

print(f"FMCW: {cfg.bw/1e6:.0f} MHz / {cfg.t_chirp*1e6:.0f} us chirps at {a.fc/1e9:.2f} GHz, "
      f"{cfg.k_chirps} chirps per buffer, {G} interleaved profiles")
radio.start_tx(tx)
x0 = np.atleast_2d(radio.capture())
for i, c in enumerate(x0):
    lev = 10 * np.log10(np.mean(np.abs(c) ** 2) + 1e-20)
    print(f"  RX{i+1} ({'antenna' if i == 0 else 'reference loop'}): {lev:6.1f} dBFS, peak {np.max(np.abs(c)):.3f}")
    if not a.sim and (lev < -45 or np.max(np.abs(c)) > 0.95):
        radio.stop()
        raise SystemExit(f"STOP: RX{i+1} level is too {'low' if lev < -45 else 'high'}. Check the "
                         "connections and gains. Nothing was saved.")
pace_stop = threading.Event()
if a.pace and not a.sim:
    print(f"Breathe with the beeps: high = in, low = out ({a.pace:g} breaths/min)", flush=True)
    threading.Thread(target=beeper, args=(pace_stop, 30.0 / a.pace), daemon=True).start()
if a.delay and not a.sim:
    print(f"Recording starts in {a.delay:.0f} s: sit back, stay still, breathe normally", flush=True)
    time.sleep(a.delay)
    radio._flush()
    print("RECORDING ...", flush=True)
Z, T, D = [], [], []
n_cap = int(a.duration * a.rate)
t_next = radio.now()
for i in range(n_cap):
    if not a.sim:                                    # pace the captures
        while radio.now() < t_next:
            pass
        t_next += 1 / a.rate
    t = radio.now()
    z, d = fv.dechirp_capture(radio.capture(), tx, refs_pool[(i // 8) % N_POOL], group, cfg, which=i)
    Z.append(z)
    T.append(t)
    D.append(d)
pace_stop.set()
radio.stop()
Z, T = np.array(Z), np.array(T) - T[0]
np.savez(Path(a.out) / ("sensing_raw_sim.npz" if a.sim else "sensing_raw.npz"),
         Z=Z, T=T, profiles=np.array(a.profiles))
print(f"{n_cap} captures in {T[-1]:.1f} s (mean rate {n_cap/T[-1]:.1f} Hz), "
      f"leakage delay {np.mean(D) % 1:.3f} + int samples, std {np.std(np.mod(D,1)):.4f}")

ideal = None
res = {}
for g, p in enumerate(a.profiles):
    v = fv.vitals(Z[:, g], T, a.fc)
    if p == "ideal":
        ideal = v["d"]
    res[p] = dict(br=v["br"], hr=v["hr"], noise_um=v["noise_um"],
                  phase_mrad=v["phase_mrad"], captures_removed=v["n_bad"])
    if ideal is not None and p != "ideal":
        res[p]["corr_ideal"] = float(np.corrcoef(ideal, v["d"])[0, 1])
    np.savez(Path(a.out) / f"sensing_{p}.npz", t=v["t"], d=v["d"], fax=v["fax"], spec=v["spec_h"])
print(f"\n{'profile':7s} {'BR/min':>7s} {'HR/min':>7s} {'disp. noise 3-8 Hz':>19s} {'LO phase 3-8 Hz':>16s} {'removed':>8s}"
      + (f"   (ref BR {a.br_ref or float('nan'):.1f}, HR {a.hr_ref or float('nan'):.1f})"
         if a.br_ref or a.hr_ref else ""))
for p, r in res.items():
    print(f"{p:7s} {r['br']:7.2f} {r['hr']:7.2f} {r['noise_um']:16.2f} um {r['phase_mrad']:11.2f} mrad {r['captures_removed']:8d}")
json.dump(dict(sim=a.sim, fc=a.fc, bw=a.bw, br_ref=a.br_ref, hr_ref=a.hr_ref, results=res),
          open(Path(a.out) / ("sensing_sim.json" if a.sim else "sensing.json"), "w"), indent=1)
