"""
AICA DSP playback program for PAC streams: design, float reference and assembler.

One program serves every stream playing at once. Voices send to shared buses, all at
IMXL 13 (half level: the 20-bit MIXS sums wrap, so this is the headroom):
    MIXS0  M     every stream's mid voice
    MIXS1  S     every stream's side voice
    MIXS2  HL    high voices at 32 kHz, left slot (TL = pan gain, pan_l / 2)
    MIXS3  HR    the same voices' right slot (pan_r / 2)
    MIXS4  HL16  high voices at 16 kHz, left slot
    MIXS5  HR16  right slot
A slot's volume stage (VOFF 0) scales by tl_gain(TL) (127/128 at TL 0) and keeps whole
samples.
Per channel c (L: +S, R: -S):
    low  = M + c S                       (L/R of the low band)
    high = H + LP16(H16)                 (LP16 removes 16 kHz voices' images)
    out  = TILT( LPx(low) + HPx(high) )
LPx/HPx is a power-complementary elliptic crossover made of two allpass chains A1, A2:
LPx = (A1 + A2)/2, HPx = (A1 - A2)/2, so per channel only two allpass chains run:
    out = A1(u)/2 + A2(v)/2,  u = low + high,  v = low - high.
LP16 is an allpass-sum low-pass of the same kind. TILT is a first-order shelf, +6 dB
above ~2 kHz (TILT_DB in the codec).

DSP arithmetic (caique NOTES "DSP"): ACC = floor(X * Y / 4096) + B, Y a 13-bit
coefficient in [-1, 1). Sections run at half scale (all coefficients / 2, store with
SHIFT 1 = x2), so allpass coefficients up to +-2 fit; numerator and denominator share
the quantised coefficients, so every section stays exactly allpass. Internal signals
are 1/4 of the output scale; EFREG holds out/2 (-6 dB, headroom for the tilt boost).
"""
import numpy as np
from scipy import signal

FS = 44100
COEF_ONE = 4096          # Y = 4096 * c, c in [-1, 1)

# crossover: stopbands of the high-pass and low-pass halves (bilinear-symmetric)
XOVER_N, XOVER_RS, XOVER_STOP = 9, 60.0, (2700.0, 4350.0)
# 16 kHz high voices: images of content <= ~7.6 kHz start at ~8.4 kHz
HI16_N, HI16_RS, HI16_STOP = 9, 60.0, 8400.0

# bus numbers
B_M, B_S, B_HL, B_HR, B_HL16, B_HR16 = 0, 1, 2, 3, 4, 5
EF_L, EF_R = 0, 1
IMXL = 13                # every send at half level

# voice rates on the AICA: OCT / FNS for 44.1 kHz output (FNS: 10-bit mantissa)
def pitch(rate):
    r = rate / FS
    oct_ = int(np.floor(np.log2(r)))
    fns = int(round((r / 2.0 ** oct_ - 1.0) * 1024))
    if fns == 1024:
        oct_, fns = oct_ + 1, 0
    return oct_, fns, FS * 2.0 ** oct_ * (1 + fns / 1024)   # the rate actually played


def tl_gain(tl):
    """Slot volume law (caique att_apply): attenuation a = 4 TL (0.09375 dB units)."""
    a = min(4 * int(tl), 0x3FF)
    return (127 - (a & 63)) / 2.0 ** (7 + (a >> 6))


_TL_GAINS = np.array([tl_gain(t) for t in range(256)])


def pan_tl(q):
    """TL for a pan byte q (left gain q/255, right 1 - q/255): (TL left, TL right)."""
    q = np.asarray(q, float)
    out = []
    for g in (q / 255.0, 1.0 - q / 255.0):
        d = np.abs(20 * np.log10(np.maximum(g[..., None], 1e-6) / _TL_GAINS[None, :]))
        out.append(np.argmin(d, axis=-1).astype(np.uint8))
    return out


def _warp(f):
    return np.tan(np.pi * f / FS)


def _power_complementary_ellip(N, rs, f_stop):
    """Odd-order elliptic low-pass whose stopband starts at f_stop, with the passband
    ripple that makes it power complementary. Returns poles."""
    rp = -10 * np.log10(1 - 10 ** (-rs / 10))
    lo, hi = 100.0, f_stop
    for _ in range(80):
        fp = (lo + hi) / 2
        z, p, k = signal.ellip(N, rp, rs, fp, fs=FS, output="zpk")
        h = signal.freqz_zpk(z, p, k, worN=[f_stop], fs=FS)[1][0]
        if abs(h) > 10 ** (-rs / 20) * 1.0001:
            hi = fp
        else:
            lo = fp
    return signal.ellip(N, rp, rs, lo, fs=FS, output="zpk")[1], lo


def _split_allpass(poles):
    """Alternate the poles (by angle) between two allpass chains."""
    real = sorted([x.real for x in poles if abs(x.imag) < 1e-9])
    cplx = sorted([x for x in poles if x.imag > 1e-9], key=np.angle)
    seq = [("1", r) for r in real] + [("2", c) for c in cplx]
    chains = [[], []]
    for i, (kind, p) in enumerate(seq):
        if kind == "1":
            chains[i % 2].append(("1", -p))
        else:
            chains[i % 2].append(("2", -2 * p.real, abs(p) ** 2))
    return chains


def _q(c):
    """Half-scale 13-bit quantisation: c / 2 is stored, c in [-2, 2)."""
    y = int(np.round(c / 2 * COEF_ONE))
    y = max(-COEF_ONE, min(COEF_ONE - 1, y))
    return 2.0 * y / COEF_ONE


def _quantise(chains):
    out = []
    for ch in chains:
        out.append([(s[0],) + tuple(_q(v) for v in s[1:]) for s in ch])
    return out


def _allpass_resp(chain, z1):
    h = np.ones_like(z1)
    for s in chain:
        if s[0] == "1":
            a = s[1]
            h = h * (a + z1) / (1 + a * z1)
        else:
            a1, a2 = s[1], s[2]
            h = h * (a2 + a1 * z1 + z1 ** 2) / (1 + a1 * z1 + a2 * z1 ** 2)
    return h


def _allpass_filt(chain, x):
    for s in chain:
        if s[0] == "1":
            x = signal.lfilter([s[1], 1.0], [1.0, s[1]], x)
        else:
            x = signal.lfilter([s[2], s[1], 1.0], [1.0, s[1], s[2]], x)
    return x


class AllpassPair:
    """(A1 +- A2)/2 from a power-complementary odd elliptic design."""

    def __init__(self, N, rs, f_stop):
        poles, self.f_pass = _power_complementary_ellip(N, rs, f_stop)
        self.chains = _quantise(_split_allpass(poles))
        # orient so that (A1 + A2)/2 is the low-pass
        z1 = np.exp(-2j * np.pi * np.array([10.0]) / FS)
        if abs(self._sum(z1, +1)[0]) < 0.5:
            self.chains = self.chains[::-1]

    def _sum(self, z1, sign):
        return (_allpass_resp(self.chains[0], z1) + sign * _allpass_resp(self.chains[1], z1)) / 2

    def lp(self, f):
        return self._sum(np.exp(-2j * np.pi * np.asarray(f, float) / FS), +1)

    def hp(self, f):
        return self._sum(np.exp(-2j * np.pi * np.asarray(f, float) / FS), -1)

    def filt(self, u, v=None):
        """A1(u)/2 + A2(v)/2; v = u gives the low-pass, v = -u the high-pass."""
        v = u if v is None else v
        return (_allpass_filt(self.chains[0], u) + _allpass_filt(self.chains[1], v)) / 2


class Tilt:
    """First-order shelf, unity at DC, -db dB at high frequencies (db < 0 boosts)."""

    def __init__(self, db, corner_hz):
        g = 10.0 ** (-db / 20.0)
        wc = 2 * np.pi * corner_hz
        b, a = signal.bilinear([g, wc], [1.0, wc], fs=FS)
        b, a = b / a[0], a / a[0]
        # half scale on the DSP: b0/2, b1/2, -a1/2
        self.b = np.array([_q(b[0]), _q(b[1])])
        self.a = np.array([1.0, _q(a[1])])

    def resp(self, f):
        z1 = np.exp(-2j * np.pi * np.asarray(f, float) / FS)
        return (self.b[0] + self.b[1] * z1) / (1 + self.a[1] * z1)

    def filt(self, x):
        return signal.lfilter(self.b, self.a, x)


class PlaybackDSP:
    """The playback program's filters (quantised) and their float reference."""

    def __init__(self, tilt_db, tilt_corner_hz):
        self.xover = AllpassPair(XOVER_N, XOVER_RS, XOVER_STOP[1])
        self.hi16 = AllpassPair(HI16_N, HI16_RS, HI16_STOP)
        self.tilt = Tilt(tilt_db, tilt_corner_hz)

    def resp_low(self, f):
        return self.xover.lp(f) * self.tilt.resp(f)

    def resp_high(self, f, hb_fs):
        h = self.xover.hp(f) * self.tilt.resp(f)
        return h * self.hi16.lp(f) if hb_fs == 16000 else h

    def render(self, low_l, low_r, high_l, high_r, hb_fs):
        """Float reference of the program for one stream (inputs at 44.1 kHz, after
        the voices' interpolation and volume; high_* = high x pan_l, pan_r).
        Returns the output (EFREG holds half of it)."""
        out = []
        for lo, hi in ((low_l, high_l), (low_r, high_r)):
            if hb_fs == 16000:
                hi = self.hi16.filt(hi)
            out.append(self.tilt.filt(self.xover.filt(lo + hi, lo - hi)))
        return out

    def program(self):
        """128-step MPRO (list of field dicts), 128 COEF values (13-bit ints), steps used."""
        return _Asm(self).build()

    def mpro_words(self):
        """(MPRO as 128 x 4 uint16, COEF as 128 int16, steps used)."""
        steps, coefs, n = self.program()
        w = np.zeros((128, 4), np.uint16)
        for i, st in enumerate(steps):
            w[i] = _encode(st)
        return w, np.array(coefs, np.int16), n


class PlaybackDSPFull:
    """No band split (comparison baseline): full-band mid and side voices at one rate.
    out = TILT(LP16?(M + c S)); LP16 removes the images of 16 kHz voices."""

    def __init__(self, tilt_db, tilt_corner_hz, voice_fs):
        self.voice_fs = voice_fs
        self.hi16 = AllpassPair(HI16_N, HI16_RS, HI16_STOP) if voice_fs == 16000 else None
        self.tilt = Tilt(tilt_db, tilt_corner_hz)

    def resp_low(self, f):
        h = self.tilt.resp(f)
        return h * self.hi16.lp(f) if self.hi16 else h

    def resp_high(self, f, hb_fs):
        return self.resp_low(f)

    def render(self, low_l, low_r, high_l, high_r, hb_fs):
        out = []
        for lo in (low_l, low_r):
            if self.hi16:
                lo = self.hi16.filt(lo)
            out.append(self.tilt.filt(lo))
        return out

    def program(self):
        A = _Asm(self)
        T = lambda v: ("T", v)
        I = lambda bus: ("I", 0x20 + bus)
        for c, sgn, ef in (("L", 0.5, EF_L), ("R", -0.5, EF_R)):
            terms = [(I(B_M), 0.5), (I(B_S), sgn)]          # (mid + c side) / 4 = out / 4
            if self.hi16:
                w = A.var()
                A.chain(terms, T(w))
                y1 = A.allpass(self.hi16.chains[0], w)
                y2 = A.allpass(self.hi16.chains[1], w)
                terms = [(T(y1), 0.5), (T(y2), 0.5)]
            x = A.var(2)
            A.chain(terms, T(x), 1)                         # out / 2
            y = A.var(2)
            t = self.tilt
            A.chain([(T(x + 1), t.b[1] / 2), (T(x), t.b[0] / 2), (T(y + 1), -t.a[1] / 2)],
                    [T(y), ("E", ef)], 1)
        return A.finish()

    def mpro_words(self):
        return PlaybackDSP.mpro_words(self)


def _encode(i):
    """dsp_asm.h dsp_encode."""
    w0 = ((i["TRA"] & 0x7F) << 9) | ((i["TWT"] & 1) << 8) | ((i["TWA"] & 0x7F) << 1)
    w1 = (((i["XSEL"] & 1) << 15) | ((i["YSEL"] & 3) << 13) | ((i["IRA"] & 0x3F) << 7) | ((i["IWT"] & 1) << 6)
          | ((i["IWA"] & 0x1F) << 1))
    w2 = (((i["TABLE"] & 1) << 15) | ((i["MWT"] & 1) << 14) | ((i["MRD"] & 1) << 13) | ((i["EWT"] & 1) << 12)
          | ((i["EWA"] & 0xF) << 8) | ((i["ADRL"] & 1) << 7) | ((i["FRCL"] & 1) << 6) | ((i["SHIFT"] & 3) << 4)
          | ((i["YRL"] & 1) << 3) | ((i["NEGB"] & 1) << 2) | ((i["ZERO"] & 1) << 1) | (i["BSEL"] & 1))
    w3 = ((i["NOFL"] & 1) << 15) | ((i["MASA"] & 0x3F) << 9) | ((i["ADREB"] & 1) << 8) | ((i["NXADR"] & 1) << 7)
    return [w0, w1, w2, w3]



class _Asm:
    """
    Chains of multiply-accumulate terms. A chain's result is stored by the first step
    of the next chain (TWT/EWT use the previous step's ACC through SHIFT), so a chain
    may read a value stored by the chain before it from its second term on.
    TEMP variable v at base b: TRA b + k reads v delayed by k samples (MDEC_CT counts
    down), TWA b writes v now.
    """

    def __init__(self, dsp):
        self.dsp = dsp
        self.steps, self.coefs = [], []
        self.next_temp = 0
        self.pending = None          # (kind, addr, shift) store for the next step

    def var(self, depth=3):
        b = self.next_temp
        self.next_temp += depth
        if self.next_temp > 128:
            raise RuntimeError("TEMP exhausted")
        return b

    def coef(self, c):
        y = int(np.round(c * COEF_ONE))
        if not -COEF_ONE <= y < COEF_ONE:
            raise ValueError(f"coefficient {c} out of range")
        return y

    def step(self, x, c, b="acc"):
        """x: ('T', addr) or ('I', ira); b: 'acc', 'zero', 'temp' (TEMP[TRA] of x) or
        ('T', addr) with x an input (TEMP[addr] added at exactly 1)."""
        st = dict(TRA=0, TWT=0, TWA=0, XSEL=0, YSEL=1, IRA=0, IWT=0, IWA=0, TABLE=0, MWT=0, MRD=0,
                  EWT=0, EWA=0, ADRL=0, FRCL=0, SHIFT=0, YRL=0, NEGB=0, ZERO=0, BSEL=0,
                  NOFL=0, MASA=0, ADREB=0, NXADR=0)
        if x[0] == "T":
            st["TRA"] = x[1] & 0x7F
        else:
            st["XSEL"], st["IRA"] = 1, x[1]
        if b == "acc":
            st["BSEL"] = 1
        elif b == "zero":
            st["ZERO"] = 1
        elif isinstance(b, tuple):
            assert x[0] == "I"
            st["TRA"] = b[1] & 0x7F
        if self.pending:
            stores, shift = self.pending
            reads_temp = x[0] == "T" or b == "temp" or isinstance(b, tuple)
            for kind, addr in stores:
                if kind == "T" and reads_temp and (st["TRA"] - addr) % 128 == 0:
                    raise RuntimeError(f"step {len(self.steps)} reads TEMP {addr} while storing it")
            st["SHIFT"] = shift
            for kind, addr in stores:
                if kind == "T":
                    st["TWT"], st["TWA"] = 1, addr & 0x7F
                else:
                    st["EWT"], st["EWA"] = 1, addr
            self.pending = None
        self.steps.append(st)
        self.coefs.append(self.coef(c))

    def chain(self, terms, store, shift=0):
        """terms: [(x, c)], the first from zero, or (x, c, b) with b as in step().
        store: (kind, addr) or a list of them (a TEMP and an EFREG write share a step).
        Never read a TEMP variable before this sample's store of it: the ring has
        moved on, so the slot holds another variable's old value."""
        for i, t in enumerate(terms):
            b = t[2] if len(t) > 2 else ("zero" if i == 0 else "acc")
            self.step(t[0], t[1], b)
        self.pending = ([store] if isinstance(store[0], str) else list(store), shift)

    def section(self, s, x, y):
        """Allpass section from variable x to variable y, at half scale."""
        if s[0] == "1":
            a = s[1] / 2
            self.chain([(("T", x + 1), 0.5), (("T", x), a), (("T", y + 1), -a)], ("T", y), 1)
        else:
            a1, a2 = s[1] / 2, s[2] / 2
            self.chain([(("T", x + 2), 0.5), (("T", x), a2), (("T", x + 1), a1),
                        (("T", y + 1), -a1), (("T", y + 2), -a2)], ("T", y), 1)

    def allpass(self, chain, x):
        for s in chain:
            y = self.var()
            self.section(s, x, y)
            x = y
        return x

    def build(self):
        d = self.dsp
        T = lambda v: ("T", v)
        I = lambda bus: ("I", 0x20 + bus)
        w, h16, hi = {}, {}, {}
        # low band at 1/4 scale: M and S buses carry half level
        w["L"], w["R"] = self.var(1), self.var(1)
        self.chain([(I(B_M), 0.5), (I(B_S), 0.5)], T(w["L"]))
        self.chain([(I(B_M), 0.5), (I(B_S), -0.5)], T(w["R"]))
        # 16 kHz high voices: the bus (pan gain / 2 = high x pan / 4) stored negated
        # (coefficient -1 is exact), so LP16(h) = -(yB1 + yB2) / 2
        for c, bus in (("L", B_HL16), ("R", B_HR16)):
            h16[c] = self.var()
            self.chain([(I(bus), -1.0)], T(h16[c]))
        lp16 = {}
        for c in "LR":
            lp16[c] = (self.allpass(d.hi16.chains[0], h16[c]), self.allpass(d.hi16.chains[1], h16[c]))
        # u = low + high, v = low - high, high = H + LP16(H16); low (w) added through B at 1
        uv = {}
        one = (COEF_ONE - 1) / COEF_ONE
        for c, bus in (("L", B_HL), ("R", B_HR)):
            b1, b2 = lp16[c]
            u, v = self.var(), self.var()
            self.chain([(I(bus), one, T(w[c])), (T(b1), -0.5), (T(b2), -0.5)], T(u))
            self.chain([(I(bus), -1.0, T(w[c])), (T(b1), 0.5), (T(b2), 0.5)], T(v))
            uv[c] = (u, v)
        # crossover, then out/2 = (yA1 + yA2)/2 * 2 / 2, stored x2 -> out/2 at TEMP
        outv = {}
        for c in "LR":
            u, v = uv[c]
            y1 = self.allpass(d.xover.chains[0], u)
            y2 = self.allpass(d.xover.chains[1], v)
            outv[c] = self.var(2)
            self.chain([(T(y1), 0.5), (T(y2), 0.5)], T(outv[c]), 1)   # (y1 + y2) = out/2 (inputs at 1/4)
        # tilt (half scale coefficients): EFREG = tilt(out/2) / 2 * 2
        for c, ef in (("L", EF_L), ("R", EF_R)):
            x = outv[c]
            y = self.var(2)
            t = d.tilt
            # y = tilt(out/2): kept for the recursion and written to EFREG in one step
            self.chain([(T(x + 1), t.b[1] / 2), (T(x), t.b[0] / 2), (T(y + 1), -t.a[1] / 2)],
                       [T(y), ("E", ef)], 1)
        return self.finish()

    def finish(self):
        # flush the last store
        self.step(("T", 0), 0.0, "zero")
        n = len(self.steps)
        if n > 128:
            raise RuntimeError(f"program needs {n} steps > 128")
        while len(self.steps) < 128:
            self.step(("T", 0), 0.0, "zero")
        return self.steps, self.coefs, n
