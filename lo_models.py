"""LO-impairment models for the SDR test.

The phase noise of each loop-filter path is taken from the TI PLLatinum Sim
exports (../pllatinum/data, VCO frequency 10.25 GHz) and moved to the
20.5 GHz output (+6.02 dB, ideal doubler).  A time series with that spectrum
is synthesised and applied digitally to the Pluto baseband, so the radio,
channel and receiver are real while the LO impairment is the one of the
designed synthesizer.

Profiles: ideal | A0 A100 | B0 B100 | C0 C100
          (path, Sigma-Delta randomization 0 % / 100 %; C = single 323 kHz filter)
"""
from pathlib import Path
import numpy as np

try:
    _here = Path(__file__).resolve().parent
    # standalone folder: ./pllatinum_data ; thesis repo: ../pllatinum/data
    DATA = next((d for d in (_here / "pllatinum_data", _here.parent / "pllatinum" / "data")
                 if d.is_dir()), _here / "pllatinum_data")
except NameError:              # embedded in a GNU Radio flowgraph: tables in _PSD
    DATA = None
_PSD = {}                      # optional embedded tables {profile: (f, L_vco)}
_trapz = getattr(np, "trapezoid", None) or np.trapz     # numpy 1.x and 2.x
MULT = 2.0                     # VCO -> RF output (LMX2820 doubler)

FILES = {
    "A0": "A1M_r0_pn_total", "A100": "A1M_r100_pn_total",
    "B0": "B_r0_pn_total", "B100": "B_r100_pn_total",
    "C0": "C_r0_pn_total", "C100": "C_r100_pn_total",
}
LABEL = {
    "ideal": "Ideal LO (no injection)",
    "A0": "Path A, 916 kHz, 0 % rand.", "A100": "Path A, 916 kHz, 100 % rand.",
    "B0": "Path B, 151 kHz, 0 % rand.", "B100": "Path B, 151 kHz, 100 % rand.",
    "C0": "Single C, 323 kHz, 0 % rand.", "C100": "Single C, 323 kHz, 100 % rand.",
}


def load_psd(profile):
    """Offset [Hz] and L(f) [dBc/Hz] at the 20.5 GHz output."""
    if profile in _PSD:
        f, L = (np.asarray(v, float) for v in _PSD[profile])
    else:
        rows = [l.strip().replace(",", ".").split("\t")
                for l in open(DATA / f"{FILES[profile]}.txt") if l.strip()]
        f, L = np.array(rows, float).T
    return f, L + 20 * np.log10(MULT)


def sigma_phi_deg(profile, f_lo=1e3, f_hi=100e6):
    """RMS phase error of the PSD over [f_lo, f_hi] (two-sided integral)."""
    if profile == "ideal":
        return 0.0
    f, L = load_psd(profile)
    fi = np.logspace(np.log10(f_lo), np.log10(f_hi), 20000)
    Li = np.interp(np.log10(fi), np.log10(f), L)
    return np.degrees(np.sqrt(2 * _trapz(10 ** (Li / 10), fi)))


def synth_from_psd(f, L, n, fs, rng):
    """Phase realisation with an arbitrary one-sided L(f) [dBc/Hz] (see synth_phase)."""
    fk = np.abs(np.fft.fftfreq(n, 1 / fs))
    Lk = np.interp(np.log10(np.clip(fk, f[0], f[-1])), np.log10(f), L)
    S = 10 ** (Lk / 10)
    S[0] = 0.0
    W = np.fft.fft(rng.standard_normal(n))
    return np.real(np.fft.ifft(W * np.sqrt(S * fs)))


def synth_phase(profile, n, fs, rng):
    """Phase-noise realisation phi[n] [rad] with the PSD of `profile`.

    White Gaussian noise is shaped in the frequency domain by sqrt(S(f) fs),
    where S(f) = L(|f|) is the two-sided phase PSD, so that
    var(phi) = sum S(f_k) df = 2 * integral L(f) df  (the usual definition).
    Offsets below the first exported point use its value; DC is removed.
    """
    if profile == "ideal":
        return np.zeros(n)
    f, L = load_psd(profile)
    return synth_from_psd(f, L, n, fs, rng)


if __name__ == "__main__":      # self-check: synthesised vs integrated sigma
    fs, n = 30.72e6, 2 ** 20
    rng = np.random.default_rng(1)
    print(f"{'profile':8s} {'PSD 1k-15.36M':>14s} {'synth':>8s} {'PSD 1k-100M':>12s}  [deg @ 20.5 GHz]")
    for p in FILES:
        s_th = sigma_phi_deg(p, 1e3, fs / 2)
        s_sy = np.mean([np.degrees(np.std(synth_phase(p, n, fs, rng))) for _ in range(4)])
        print(f"{p:8s} {s_th:14.3f} {s_sy:8.3f} {sigma_phi_deg(p):12.3f}")
