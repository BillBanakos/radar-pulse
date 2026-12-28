"""Radio back-ends: ADALM-Pluto / Pluto+ (pyadi-iio) and a software model.

Both expose the same interface:
    r.start_tx(x)      load x as a cyclic Tx buffer (complex, any scale)
    r.capture()        one Rx buffer (complex, normalised)
    r.tx_off()         stop transmitting, keep receiving (noise/interference check)
    r.now()            time stamp [s]
    r.stop()
"""
import sys
import time
import numpy as np


def _import_adi():
    """import adi, working around a pylibiio 1.0 bug on Windows: it calls
    CDLL(find_library("c")), but find_library("c") is None there.  The C runtime
    of Windows (ucrtbase) is returned instead; nothing changes on Linux/macOS."""
    if sys.platform == "win32":
        import ctypes.util as cu
        orig = cu.find_library
        cu.find_library = lambda n: orig(n) or ("ucrtbase" if n == "c" else None)
        try:
            import adi
        finally:
            cu.find_library = orig
    else:
        import adi
    return adi


class PlutoRadio:
    """ADALM-Pluto / Pluto+ through pyadi-iio (pip install pyadi-iio).

    channels=2 (Pluto+ in 2R2T mode) sends the same buffer on TX1 and TX2 and
    returns an array (2, n): RX1 = antenna channel, RX2 = TX2->RX2 cable loop.
    """

    def __init__(self, uri, fc, fs, rf_bw, n_rx, tx_gain=-20, rx_gain=30,
                 channels=1, tx_gain2=-30, rx_gain2=10):
        adi = _import_adi()                          # imported only for hardware runs
        self.ch = channels
        s = adi.ad9361(uri) if channels == 2 else adi.Pluto(uri)
        if channels == 2:
            s.rx_enabled_channels = [0, 1]
            s.tx_enabled_channels = [0, 1]
        s.sample_rate = int(fs)
        s.rx_rf_bandwidth = int(rf_bw)
        s.tx_rf_bandwidth = int(rf_bw)
        s.rx_lo = int(fc)
        s.tx_lo = int(fc)
        s.gain_control_mode_chan0 = "manual"
        s.rx_hardwaregain_chan0 = int(rx_gain)      # dB, 0..73
        s.tx_hardwaregain_chan0 = int(tx_gain)      # dB, -89.75..0
        if channels == 2:
            s.gain_control_mode_chan1 = "manual"
            s.rx_hardwaregain_chan1 = int(rx_gain2)
            s.tx_hardwaregain_chan1 = int(tx_gain2)
        s.rx_buffer_size = int(n_rx)
        s.tx_cyclic_buffer = True
        self.s = s
        self.tx_gains = [int(tx_gain), int(tx_gain2)][:channels]
        self._fix_block_size()

    def _set_tx_gain(self, gains):
        for i, g in enumerate(gains):
            setattr(self.s, f"tx_hardwaregain_chan{i}", g)

    def _fix_block_size(self):
        """pyadi-iio 0.0.21 with libiio 1.x creates the cyclic Tx block with the
        number of SAMPLES where libiio expects BYTES, so only the first 1/4
        (1 channel) or 1/8 (2 channels) of the buffer is transmitted.  Create it
        with the right size (I + Q, int16 each, per enabled channel)."""
        s = self.s
        if not hasattr(s, "_tx_buf_stream"):              # libiio 0.x: not affected
            return
        orig = s._tx_init_channels

        def init():
            n = s._tx_buffer_size
            need = 4 * self.ch * n
            s._tx_buffer_size = need
            try:
                orig()
            finally:
                s._tx_buffer_size = n
            if len(s._tx_block) != need:                  # library fixed meanwhile
                block_type = type(s._tx_block)
                s._tx_block = None
                s._tx_block = block_type(s._tx_buf_stream, need)
        s._tx_init_channels = init

        # Second unit error: Block.write() copies len(data) BYTES, but pyadi-iio
        # passes an int16 array, whose len() is the number of values, so only
        # half of the block is filled.  Pass raw bytes instead.
        push = s._tx_buffer_push
        s._tx_buffer_push = lambda data: push(bytearray(np.asarray(data).tobytes()))

    N_FLUSH = 6          # > 4 kernel buffers that may still hold old samples

    def _tx_destroy(self):
        """Release the cyclic Tx buffer.  With libiio 1.x, pyadi-iio 0.0.21 drops
        only its buffer handle and keeps the open stream and block, so the old
        signal stays on air and the device stays busy; release those as well."""
        s = self.s
        st = getattr(s, "_tx_buf_stream", None)
        if st is not None:
            st.started = False
            s._tx_block = None
            s._tx_buf_stream = None
            del st
        s.tx_destroy_buffer()

    def _flush(self):
        for _ in range(self.N_FLUSH):
            self.s.rx()

    def start_tx(self, x):
        self._tx_destroy()
        self._set_tx_gain(self.tx_gains)
        x = np.asarray(x, complex)
        x = x / np.max(np.abs(x)) * 0.5 * 2 ** 14    # half of DAC full scale
        self.s.tx([x, x] if self.ch == 2 else x)
        time.sleep(0.2)
        self._flush()

    def capture(self):
        x = np.asarray(self.s.rx(), complex) / 2 ** 11      # full scale = 1
        pk = np.max(np.abs(x))
        if pk > 0.8:
            print(f"  WARNING: Rx peak {pk:.2f} of full scale - lower rx/tx gain")
        elif pk < 0.02:
            print(f"  WARNING: Rx peak {pk:.3f} of full scale - raise rx gain")
        return x

    def now(self):
        return time.monotonic()

    def tx_off(self):
        """Mute the transmitter, keep receiving (noise + interference check).
        Destroying the buffer alone is not enough: before the first tx() the
        AD9361 test tones (DDS) may still be on, so the Tx attenuator is set to
        its maximum as well.  start_tx() restores the gain."""
        self._tx_destroy()
        self._set_tx_gain([-89] * self.ch)
        time.sleep(0.2)
        self._flush()

    def stop(self):
        self._tx_destroy()
        self._set_tx_gain([-89] * self.ch)
        if hasattr(self.s, "_rx_stream"):                 # free before the context (libiio 1.x)
            self.s._rx_stream = None
            self.s._rxbuf = None


class SimRadio:
    """Software model used to validate the processing without hardware.

    paths(t) -> list of (delay_samples, complex_gain): channel at time t,
                or a list of such lists (one per Rx channel; all channels share
                the Pluto Tx and Rx synthesizers, as on the AD9361).
    The Pluto's own Tx and Rx synthesizers are modelled as independent phase
    noise with an ASSUMED spectrum (`own_pn`); on hardware the real values
    appear in the 'ideal' (no injection) baseline.
    """

    def __init__(self, fs, n_rx, paths, snr_db=40.0, own_pn=True,
                 cfo_hz=150.0, frame_dt=0.05, seed=0, fc=5.8e9, interf=None):
        self.fs, self.n, self.paths = fs, int(n_rx), paths
        self.interf = interf          # None or (probability per capture, power rel. signal dB)
        self.off = False
        self.snr = snr_db
        self.own_pn = own_pn
        self.cfo = cfo_hz
        self.dt = frame_dt
        self.t = 0.0
        self.rng = np.random.default_rng(seed)
        f = np.logspace(2, 8, 61)
        L = (-92 + 20 * np.log10(fc / 5.8e9)                 # ASSUMED Pluto LO,
             - 30 * np.log10(np.maximum(f / 200e3, 1)))        # scaled with carrier
        self.pn = (f, np.maximum(L, -150))

    def tx_off(self):
        self.off = True
        if not hasattr(self, "x"):                 # noise level is set relative to a unit signal
            self.start_tx(np.ones(1024, complex))
            self.off = True

    def start_tx(self, x):
        self.off = False
        self.x = np.asarray(x, complex) / np.sqrt(np.mean(np.abs(x) ** 2))
        self.X = np.fft.fft(self.x)
        self.fk = np.fft.fftfreq(len(self.x))

    def _own_phase(self, n):
        from lo_models import synth_from_psd
        if not self.own_pn:
            return np.zeros(n)
        return synth_from_psd(*self.pn, n, self.fs, self.rng)

    def capture(self):
        L, n = len(self.x), self.n
        start = self.rng.integers(L)
        reps = int(np.ceil((start + n) / L)) + 1
        tx_t = np.exp(1j * self._own_phase(L))            # Pluto Tx LO (one period)
        xt = np.fft.fft(self.x * tx_t)
        k = np.arange(n)
        rx_lo = np.exp(1j * (2 * np.pi * self.cfo * k / self.fs + self._own_phase(n)))
        chans = self.paths(self.t)
        multi = isinstance(chans[0], list)
        out = []
        for paths in (chans if multi else [chans]):
            y = np.zeros(L, complex)
            for d, g in paths:
                y += g * np.fft.ifft(xt * np.exp(-2j * np.pi * self.fk * d))
            y = np.tile(y, reps)[start:start + n] * rx_lo
            p = np.mean(np.abs(y) ** 2) * 10 ** (-self.snr / 10)
            if self.off:
                y = np.zeros(n, complex)
            y = y + np.sqrt(p / 2) * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
            if self.interf and self.rng.random() < self.interf[0]:   # Wi-Fi-like burst
                m = int(0.2 * n); i0 = self.rng.integers(n - m)
                pi = p * 10 ** (self.snr / 10) * 10 ** (self.interf[1] / 10)
                y[i0:i0 + m] += np.sqrt(pi / 2) * (self.rng.standard_normal(m) + 1j * self.rng.standard_normal(m))
            out.append(y)
        self.t += self.dt
        return np.array(out) if multi else out[0]

    def now(self):
        return self.t

    def stop(self):
        pass
