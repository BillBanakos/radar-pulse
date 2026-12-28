"""Monostatic FMCW vital-sign sensing with an emulated synthesizer LO.

The Tx buffer holds K chirps.  They are split into G groups, one per LO
profile, so that every profile observes the SAME breathing and heartbeat at
the same time (interleaved).  Each group carries its own continuous
phase-noise realisation phi_g(t).

Monostatic dechirp: the receiver multiplies the capture by the conjugate of the
transmitted (impaired) chirp, delayed to the Tx->Rx leakage path.  An echo with
extra delay tau then carries phi_g(t - tau) - phi_g(t): the range-correlation
effect of a shared LO, as in Eq. (sim_dechirp) of Chapter 7.  A 'decorrelated'
group instead uses an independent realisation in the reference, i.e. an Rx LO
that does not share the Tx noise (control case).

Processing per profile (Chapter 7): static clutter removal by Kasa circle fit,
displacement d = lambda/(4 pi) unwrap(angle), breathing 0.1-0.6 Hz,
heartbeat 0.8-2.5 Hz after a high-pass FIR.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import firwin, filtfilt, medfilt

C0 = 299792458.0


@dataclass
class FmcwCfg:
    fs: float = 30.72e6
    bw: float = 20e6           # chirp sweep, -bw/2 .. +bw/2 around the LO
    t_chirp: float = 20e-6     # chirp duration (as in Chapter 7)
    t_gap: float = 20e-6       # silence after each chirp
    t_skip: float = 0.5e-6     # discarded start of each chirp (as in Ch. 7)
    k_chirps: int = 64         # chirps in the cyclic Tx buffer
    fc: float = 5.8e9          # RF carrier

    @property
    def n_chirp(self):
        return int(round(self.t_chirp * self.fs))

    @property
    def n_period(self):
        # round up to a multiple of 64 so len(tx) is FFT-friendly (avoids prime 1229 -> ~6x faster)
        n = int(round((self.t_chirp + self.t_gap) * self.fs))
        return ((n + 63) // 64) * 64


def build_tx(cfg: FmcwCfg, phis):
    """phis: list of G phase realisations (each of buffer length)."""
    G = len(phis)
    assert cfg.k_chirps % G == 0
    n = cfg.k_chirps * cfg.n_period
    t = np.arange(cfg.n_chirp) / cfg.fs
    S = cfg.bw / cfg.t_chirp
    chirp = np.exp(1j * 2 * np.pi * (-cfg.bw / 2 * t + 0.5 * S * t ** 2))
    tx = np.zeros(n, complex)
    group = np.empty(cfg.k_chirps, int)
    # known pseudo-random phase per chirp: makes the cyclic buffer non-periodic
    # so that the timing correlation has a unique peak (removed by the reference)
    code = np.exp(2j * np.pi * np.random.default_rng(12345).random(cfg.k_chirps))
    for k in range(cfg.k_chirps):
        g = k % G
        group[k] = g
        a = k * cfg.n_period
        tx[a:a + cfg.n_chirp] = code[k] * chirp * np.exp(1j * phis[g][a:a + cfg.n_chirp])
    return tx, group


def frac_delay_cyclic(x, d):
    """Cyclic fractional delay of x by d samples (FFT phase ramp)."""
    f = np.fft.fftfreq(len(x))
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * d))


_TXF = {}


def align(rx, tx, hint=None, win=32):
    """Cyclic delay (samples, fractional) of the strongest path relative to the
    Tx buffer.  With `hint`, the peak is searched only within +-win samples."""
    L = len(tx)
    seg = rx[:L]
    key = (id(tx), L)
    if key not in _TXF:                       # Tx spectrum computed once per buffer
        _TXF.clear()
        _TXF[key] = np.conj(np.fft.fft(tx))
    c = np.abs(np.fft.ifft(np.fft.fft(seg) * _TXF[key])) ** 2
    if hint is None:
        k = int(np.argmax(c))
    else:
        cand = (int(round(hint)) + np.arange(-win, win + 1)) % L
        k = int(cand[np.argmax(c[cand])])
    ym, y0, yp = c[(k - 1) % L], c[k], c[(k + 1) % L]
    frac = 0.5 * (ym - yp) / (ym - 2 * y0 + yp)
    return (k + frac) % L


def make_refs(tx, phis_tx, phis_ref, group, cfg):
    """Undelayed reference buffers, one per group.
    phis_ref[g] is None: shared LO (reference = transmitted chirp).
    phis_ref[g] given  : decorrelated Rx LO (Tx noise replaced by phis_ref[g])."""
    refs = []
    for g in range(len(phis_tx)):
        r = tx.copy()
        if phis_ref[g] is not None:
            for k in np.flatnonzero(group == g):
                sl = slice(k * cfg.n_period, k * cfg.n_period + cfg.n_chirp)
                r[sl] = r[sl] * np.exp(1j * (phis_ref[g][sl] - phis_tx[g][sl]))
        refs.append(r)
    return refs


def _chirp_ref(r, k, d, cfg):
    """Chirp k of buffer r delayed by the fractional part of d.  Only its own
    period is transformed (the silent gap absorbs the cyclic edge), which is
    ~40x faster than delaying the whole buffer.  Index n of the result is
    aligned with capture sample floor(k*n_period + d) + n."""
    seg = r[k * cfg.n_period:(k + 1) * cfg.n_period]
    return frac_delay_cyclic(seg, d - np.floor(d))


def _zero_range(rx, tx, refs, group, cfg, which, hint=None):
    """rx must hold at least len(tx) + one chirp period of contiguous samples,
    so that no chirp wraps around the end of the capture."""
    L = len(tx)
    assert len(rx) >= L + cfg.n_period, "capture too short"
    d = align(rx[:L], tx, hint)
    i0 = int(round(cfg.t_skip * cfg.fs))
    n = np.arange(i0 + 1, cfg.n_chirp - 1)
    z = np.empty(len(refs), complex)
    for g, r in enumerate(refs):
        ks = np.flatnonzero(group == g)
        k = ks[which % len(ks)]
        a = int(np.floor(k * cfg.n_period + d)) % L   # chirp start inside the capture
        z[g] = np.mean(rx[a + n] * np.conj(_chirp_ref(r, k, d, cfg)[n]))
    return z, d


def remove_cfo(rx, tx, cfg: FmcwCfg):
    """Residual Tx/Rx LO frequency offset of the radio, from the phase slope of
    the zero-range sample of all chirps in the capture (last channel: the
    reference loop when present, otherwise the antenna channel)."""
    L = len(tx)
    ch = rx[-1]
    d = align(ch[:L], tx)
    i0 = int(round(cfg.t_skip * cfg.fs))
    n = np.arange(i0 + 1, cfg.n_chirp - 1)
    a = (np.floor(np.arange(cfg.k_chirps) * cfg.n_period + d).astype(int)) % L
    # integer alignment is enough here: a constant sub-sample offset only adds
    # a constant phase, which does not change the slope
    zk = np.array([np.mean(ch[s + n] * np.conj(tx[k * cfg.n_period + n]))
                   for k, s in enumerate(a)])
    o = np.argsort(a)
    ph = np.unwrap(np.angle(zk[o]))
    cfo = np.polyfit(a[o] / cfg.fs, ph, 1)[0] / (2 * np.pi)
    return rx * np.exp(-2j * np.pi * cfo * np.arange(rx.shape[1]) / cfg.fs)


def dechirp_capture(rx, tx, refs, group, cfg: FmcwCfg, which):
    """One slow-time sample per group from one capture.

    rx: (n,) antenna channel only, or (2, n) = [antenna RX1, cable-loop RX2].
    The capture is aligned on the strongest path (fractional delay d); each
    group reference is delayed by d and multiplied (conjugated) with the
    capture over one chirp.  The mean of the beat signal over the chirp is the
    zero-range sample: with a 20 MHz sweep the range resolution is 7.5 m, so the
    person, the leakage and nearby clutter share it; the static part is removed
    later by the circle fit.  `which` selects a different chirp of each group
    in every capture, so successive slow-time samples see independent noise.

    With the RX2 cable loop, its phase (computed with the shared-LO reference)
    is removed from RX1 in every chirp.  This cancels the common phase jitter of
    the Pluto's own, separate Tx and Rx synthesizers, which otherwise rotates
    the strong leakage vector by more than the chest arc.  The injected
    decorrelated noise of 'x' groups is applied to RX1 only, so it remains.
    """
    rx = np.atleast_2d(rx)
    rx = remove_cfo(rx, tx, cfg)
    z, d = _zero_range(rx[0], tx, refs, group, cfg, which)
    if rx.shape[0] > 1:
        zr, _ = _zero_range(rx[1], tx, [tx] * len(refs), group, cfg, which, hint=d)
        z = z * np.conj(zr) / (np.abs(zr) + 1e-30)
    return z, d


# --------------------------------------------------------------- vitals ----
def kasa_center(z):
    x, y = z.real, z.imag
    A = np.c_[x, y, np.ones_like(x)]
    c = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)[0]
    return (c[0] + 1j * c[1]) / 2


def peak_freq(x, fs, lo, hi, nfft=2 ** 15):
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft((x - x.mean()) * w, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = np.flatnonzero((f >= lo) & (f <= hi))
    i = m[np.argmax(X[m])]
    if 0 < i < len(X) - 1:
        a, b, c = np.log(X[i - 1:i + 2] + 1e-30)
        i = i + 0.5 * (a - c) / (a - 2 * b + c)
    return i * fs / nfft, f, X


def despike(z, k=7, n=6.0, floor=0.01):
    """Hampel filter: samples further than n robust sigmas from the running
    median, and by more than `floor` of the static signal (so that chest motion
    is never removed), are captures hit by an interference burst: interpolated."""
    e = np.abs(z - (medfilt(z.real, k) + 1j * medfilt(z.imag, k)))
    bad = e > max(n * 1.4826 * np.median(e), floor * np.abs(np.mean(z)))
    i = np.arange(len(z))
    out = z.copy()
    out[bad] = (np.interp(i[bad], i[~bad], z.real[~bad])
                + 1j * np.interp(i[bad], i[~bad], z.imag[~bad]))
    return out, int(bad.sum())


def breathing_rate(z, fs, lo=0.1, hi=0.6, nfft=2 ** 15):
    """Breathing rate [Hz] from the complex slow-time signal itself: peak of the
    summed I and Q spectra after removing a cubic trend (posture drift).  It needs
    neither the circle fit nor phase unwrapping, which fail when the person shifts."""
    n = np.linspace(-1, 1, len(z))
    P = 0
    for x in (z.real, z.imag):
        x = x - np.polyval(np.polyfit(n, x, 3), n)
        P = P + np.abs(np.fft.rfft(x * np.hanning(len(x)), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    k = np.flatnonzero((f >= lo) & (f <= hi))
    return f[k[np.argmax(P[k])]]


def vitals(z, t, fc, fs_slow=20.0):
    """z: slow-time complex samples, t: capture times [s]."""
    z, n_bad = despike(z)
    tu = np.arange(t[0], t[-1], 1 / fs_slow)
    zu = np.interp(tu, t, z.real) + 1j * np.interp(tu, t, z.imag)
    zc = kasa_center(zu)
    lam = C0 / fc
    d = lam / (4 * np.pi) * np.unwrap(np.angle(zu - zc))
    d = d - d.mean()
    br = breathing_rate(zu, fs_slow)
    br_disp, _, _ = peak_freq(d, fs_slow, 0.1, 0.6)          # from the displacement
    h = firwin(101, 0.8, fs=fs_slow, pass_zero=False)
    dh = filtfilt(h, 1, d)
    hr, fax, spec = peak_freq(dh, fs_slow, 0.8, 2.5)
    # displacement noise: RMS in 3-8 Hz, where the chest has no energy
    hn = firwin(101, [3.0, 8.0], fs=fs_slow, pass_zero=False)
    noise = np.std(filtfilt(hn, 1, d))
    # rms phase of the received signal in 3-8 Hz: LO phase noise that is left after
    # dechirping (does not depend on the circle fit)
    phn = np.std(filtfilt(hn, 1, np.angle(zu / zu.mean())))
    return dict(br_disp=60 * br_disp, phase_mrad=phn * 1e3, n_bad=n_bad, t=tu, d=d, br=60 * br, hr=60 * hr, noise_um=noise * 1e6,
                fax=fax, spec_h=spec, radius=np.abs(zu - zc).mean(), center=zc)
