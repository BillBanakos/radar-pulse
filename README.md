# RadarPulse

Real-time **5.8 GHz coherent FMCW radar** for contactless breathing, breath-pause (apnea) detection, micro-Doppler activity monitoring, and experimental heart-rate sensing on an **ADALM-Pluto / Pluto+ SDR**.

> **Disclaimer:** This is a university student RF sensing experiment, **not a medical device**. Heart-rate estimates are experimental and displayed only when a strong, steady spectral peak is present.

## What Makes RadarPulse Different

Most DIY Pluto SDR radar projects fail at vital signs because the AD9361's TX and RX synthesizers run independently and their phase jitter drowns out millimetre-scale chest motion. **RadarPulse** solves this end-to-end on a standard Pluto+ in 2R2T mode:

1. **Hardware reference-loop phase cancellation** (`TX2 → 30 dB attenuator → RX2`) removes common TX/RX LO phase jitter on every chirp.
2. **Coherent 8-chirp averaging** cancels RX2 phase per chirp and averages all 8 chirps per capture (~9 dB lower noise floor vs single-chirp processing).
3. **Zero-dependency dark RF dashboard** (`radar_pulse.py`) — pure Python stdlib HTTP + 10 Hz SSE + HiDPI HTML5 Canvas:
   - **Live Chest-Motion Trace** (band-passed phase of $z / \bar{z}$, relative units)
   - **IQ Phase-Arc Scope** (fading phosphor radar scope of the complex chest echo arc)
   - **Real-Time Frequency Waterfall (Spectrogram)** (0.05–2.50 Hz with tracked breathing ridge)
   - **Breath-Pause (Apnea) Watch** (detects ~8 s+ breath pauses with optional audio chime & clean breath-hold cardiac check)
   - **Session Timeline, BR Trend & Event Log** + one-click **Record (`.npz`)** and **Export CSV**
4. **Natural breathing & fast recovery** — tracks non-steady breathing on an adaptive 12–30 s clean window, flags `MOVING` in < 0.5 s (still / fidgeting / large movement), and re-locks ~12–15 s after standing up or shifting posture.
5. **Reproducible benchmarking** (`benchmark.py`) — simultaneous 1-chirp vs 8-chirp A/B noise-floor testing on identical captures, replay tables, publication plots, and synchronized oximeter CSV validation.

## Quick Start (no radio required)

```bash
pip install -r requirements.txt
```

Launch the dark web dashboard in software simulation mode:

```bash
# Steady breathing (16.2 /min) & heart rate (70.2 bpm)
python radar_pulse.py --sim

# Watch live breath-pause (apnea) detection + clean breath-hold HR check
python radar_pulse.py --sim --sim-scenario breath_hold

# Empty room / moving scenarios
python radar_pulse.py --sim --sim-scenario empty
python radar_pulse.py --sim --sim-scenario moving
```

Replay any saved `.npz` recording:

```bash
python radar_pulse.py --replay results/my_run/sensing_raw.npz --speed 5
```

Run the 1-chirp vs 8-chirp coherent averaging benchmark (simulation):

```bash
python benchmark.py --ab-sim
```

## Hardware Setup (Pluto+ SDR, 5.8 GHz ISM band)

| Port | Connection |
|---|---|
| `TX1` | Coax cable → Antenna 1 (5.8 GHz) |
| `RX1` | Coax cable → Antenna 2 (5.8 GHz), upright, side-by-side ~15 cm apart at chest height |
| `TX2` | **30 dB attenuator** → reference SMA cable |
| `RX2` | Same reference SMA cable (cancels TX/RX LO phase jitter) |

> **RF & Hardware Safety:**
> - **Never connect `TX2` to `RX2` without the 30 dB attenuator.**
> - Hardware transmission is strictly restricted to the **5725–5875 MHz** ISM band (`radar_pulse.py` and `benchmark.py` refuse carriers outside this range).
> - Keep RX1 peak below ~0.70 full-scale (`--rx-gain 40` default) to avoid receiver compression.

### Running live on hardware

1. Check loopback and port isolation:
   ```bash
   python check_radio.py --fc 5.8e9
   ```
   Expect `whole buffer sent: match 100 %` and TX1→RX1 / TX2→RX2 around +60 to +65 dB.

2. Launch the live dashboard:
   ```bash
   python radar_pulse.py
   ```
   Useful flags:
   - `--pace 15` — audio pacing beeps (high = inhale, low = exhale)
   - `--save results/run1` — auto-save `sensing_raw.npz` on exit
   - `--single-chirp` — disable 8-chirp averaging for A/B comparison
   - `--rx-gain 40` — adjust RX1 gain so peak stays around 0.35–0.60

3. Measure the real 1-chirp vs 8-chirp SNR improvement on your Pluto+:
   ```bash
   python benchmark.py --ab-hw --duration 20
   ```

4. Validate heart rate against a logged pulse oximeter / chest strap CSV (`time_s,hr_bpm`):
   ```bash
   python benchmark.py results/run1/sensing_raw.npz --br-ref 15 --hr-csv oximeter.csv --plot results/report.png
   ```

## Honest Physics & Limitations

- **Active large body motion:** At 5.8 GHz ($\lambda = 51.7$ mm), breathing displaces the chest ~2–5 mm while walking or standing up moves the body 50–500 mm, and a 20 MHz sweep has 7.5 m range resolution (no spatial range gating). RadarPulse flags `MOVING` immediately rather than showing fabricated numbers, then re-locks cleanly once you settle (sitting or standing still).
- **Heart rate:** Heartbeat displacement (~0.2 mm) is subtle compared to breathing harmonics and clutter. RadarPulse displays `--` unless the 0.8–2.5 Hz peak exceeds 12 dB above the band median and remains steady; use `benchmark.py --hr-csv` with a continuously logged oximeter/chest strap to validate hardware HR performance.

## Project Structure

```text
radar_pulse.py      # Main entry point (dark Web UI + 10 Hz SSE server + CSV export)
vitals_engine.py    # Coherent 8-chirp dechirp, fast motion, adaptive BR, apnea watch, IQ arc, waterfall
benchmark.py        # Reproducible A/B chirp benchmark, oximeter validator & report plotter
fmcw_vitals.py      # FMCW chirp waveform, alignment, CFO removal, baseline vitals
radio.py            # PlutoRadio (pyadi-iio) and SimRadio software model
lo_models.py        # Synthesizer phase-noise model for SimRadio
check_radio.py      # Hardware loopback and RF port diagnostic
live_vitals.py      # Threaded acquisition/replay controller & headless/Matplotlib runner
run_sensing.py      # Baseline fixed-duration recorder
web/index.html      # Self-contained dark RF dashboard (Canvas + SSE, zero external CDN)
test_live_vitals.py # Automated unit & integration test suite
```

## Running Tests

```bash
python -m unittest -v test_live_vitals.py
```
