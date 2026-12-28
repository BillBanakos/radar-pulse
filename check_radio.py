#!/usr/bin/env python3
"""Find out which Pluto+ ports are connected, and whether Tx and Rx work.

    python check_radio.py                 # 1 GHz, cable + 30 dB attenuator
    python check_radio.py --fc 5.85e9     # antennas (needs AD9361 mode)

1. Digital loopback inside the chip: tests PC <-> Pluto <-> Tx/Rx buffers, no RF.
2. A tone is sent from TX1, then TX2, and looked for on RX1 and RX2.
The Tx attenuation is kept at >= 10 dB, so the level is safe for the receiver.
"""
import argparse
import numpy as np
from radio import PlutoRadio

ap = argparse.ArgumentParser()
ap.add_argument("--uri", default="ip:192.168.2.1")
ap.add_argument("--fc", type=float, default=1e9)
ap.add_argument("--rx-gain", type=float, default=40)
a = ap.parse_args()

FS, N = 30.72e6, 2 ** 14
K = 512                                   # tone bin: 0.96 MHz, whole number of periods
tone = np.exp(2j * np.pi * K * np.arange(N) / N)


def level(x):
    """Tone power [dBFS] in one channel (Hann window, +-3 bins)."""
    X = np.abs(np.fft.fft(x[:N] * np.hanning(N))) / (N / 2) / 2 ** 11
    return 10 * np.log10(np.sum(X[K - 3:K + 4] ** 2) + 1e-20)


def read(r):
    r._flush()
    x = np.atleast_2d(np.asarray(r.s.rx(), complex))
    return [level(c) for c in x], [float(np.max(np.abs(c)) / 2 ** 11) for c in x]


nch = 2
try:
    r = PlutoRadio(a.uri, a.fc, FS, 20e6, N, -10, a.rx_gain, channels=2,
                   tx_gain2=-10, rx_gain2=a.rx_gain)
    r.s.rx()                                                 # fails here if RX2 is missing
except Exception as e:                                       # 1R1T mode
    if "No device found" in str(e):
        raise SystemExit("The Pluto+ does not answer. Unplug its USB cable, wait 10 s, plug it in\n"
                         "again, wait 40 s, then check:  ping 192.168.2.1")
    print(f"2-channel mode not available ({type(e).__name__}: {e})")
    print("-> the Pluto+ is in 1T1R mode; testing TX1 and RX1 only\n")
    nch = 1
    r = PlutoRadio(a.uri, a.fc, FS, 20e6, N, -10, a.rx_gain, channels=1)
print(f"carrier read back: {r.s.rx_lo/1e9:.4f} GHz (asked {a.fc/1e9:.4f}), channels: {nch}")

print("\n1) digital loopback (no cable needed)")
ok_dig = ok_buf = None
try:
    r.s.loopback = 1
    r.start_tx(tone)
    lv, _ = read(r)
    ok_dig = bool(lv[0] > -20)
    print(f"   tone {lv[0]:6.1f} dBFS  ->  {'OK' if ok_dig else 'FAILED'}")
    # non-periodic signal: is the WHOLE buffer sent, not only its first part?
    g = np.random.default_rng(1)
    pn = np.exp(1j * np.pi / 2 * g.integers(4, size=N))
    r.start_tx(pn)
    x = np.atleast_2d(np.asarray(r.s.rx(), complex))[0][:N]
    c = np.max(np.abs(np.fft.ifft(np.fft.fft(x) * np.conj(np.fft.fft(pn))))) / (
        np.linalg.norm(x) * np.linalg.norm(pn) + 1e-12)
    ok_buf = bool(c > 0.9)
    print(f"   whole buffer sent: match {100*c:3.0f} %  ->  {'OK' if ok_buf else 'FAILED'}")
except Exception as e:
    print(f"   could not run: {type(e).__name__}: {e}")
finally:
    try:
        r.s.loopback = 0
    except Exception:
        pass

print("\n2) RF: tone level above 'Tx off' [dB]")
r.tx_off()
off, pk = read(r)
print("   Tx off: " + ", ".join(f"RX{i+1} {v:.1f} dBFS (peak {p:.3f})" for i, (v, p) in enumerate(zip(off, pk))))
found = []
for t in range(nch):
    r.tx_gains = [-10 if i == t else -89 for i in range(nch)]
    r.start_tx(tone)
    lv, pk = read(r)
    print(f"   TX{t+1} on: " + ", ".join(f"RX{i+1} {v-o:+6.1f} dB (peak {p:.3f})"
                                       for i, (v, o, p) in enumerate(zip(lv, off, pk))))
    found += [(v - o, t + 1, i + 1) for i, (v, o) in enumerate(zip(lv, off))]
r.stop()

d, t, x = max(found)
print("\nRESULT:")
if ok_dig is False and d < 20:
    print("  The transmitter gets no data from the PC: software/driver problem, not the cable.")
elif ok_buf is False:
    print("  Only a part of the signal is transmitted: software/driver problem, not the cable.")
elif d < 20:
    print("  No port pair is connected: check the cable, the attenuator and the ports.")
elif (t, x) == (1, 1):
    print(f"  TX1 -> RX1 connected, tone {d:.0f} dB above 'off'. Setup OK.")
else:
    print(f"  The cable is on TX{t} -> RX{x}. Move it to TX1 -> RX1.")
