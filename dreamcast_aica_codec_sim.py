#!/bin/env python3
"""
Dreamcast AICA joint-stereo + perceptual ADPCM codec simulator.

Three AICA voices per stereo stream:
  mid  : 0-3.65 kHz, 16 kHz ADPCM       side : 0-3.65 kHz, 8 kHz ADPCM (dropped when weak)
  high : 3.4 kHz - source bandwidth, mono ADPCM at 16 or 32 kHz, intensity-panned
The ARM7 only unpacks per-block codebook codes into AICA nibbles (table lookups);
everything else is the encoder (free) or the AICA DSP (free for the ARM).
"""
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
from scipy import signal
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aica_dsp  # noqa: E402

# ==============================================================================
# 1. AICA ADPCM CORE (C, bit-exact to fpgadc/caique-rtl sample model)
# ==============================================================================
def _load_core():
    srcs = [os.path.join(HERE, f) for f in ("aica_enc.c", "pac_bitstream.c")]
    so = os.path.join(HERE, "_aica_enc.so")
    if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(f) for f in srcs):
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=HERE)
        os.close(fd)
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", tmp, *srcs], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    vp, i64, ci = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.encode_stream.restype = i64
    lib.encode_stream.argtypes = [vp, i64, ci, vp, ci, ci, vp, vp, ci, vp, vp]
    lib.decode_stream.restype = None
    lib.decode_stream.argtypes = [vp, i64, vp]
    lib.huff_build_lut.restype = None
    lib.huff_build_lut.argtypes = [vp, ci, vp]
    lib.huff_pack_stream.restype = i64
    lib.huff_pack_stream.argtypes = [vp, vp, vp] + [vp] * 7 + [i64, i64, ci, vp, i64, vp, vp, vp, i64]
    lib.huff_unpack_stream.restype = i64
    lib.huff_unpack_stream.argtypes = [vp, vp, vp, vp, i64, i64, i64, i64, ci] + [vp] * 7
    lib.rc_pack_stream.restype = i64
    lib.rc_pack_stream.argtypes = [vp] + [vp] * 7 + [i64, i64, vp]
    lib.rc_unpack_stream.restype = i64
    lib.rc_unpack_stream.argtypes = [vp, vp, i64, i64, i64] + [vp] * 7
    return lib


_core = _load_core()

# ==============================================================================
# 2. CODEBOOK BLOCK MODES
# ==============================================================================
# 3-bit block header picks one of 8 modes. The ARM7 unpacks a k-bit code through
# the mode's LUT into a real AICA nibble, so the AICA's ADPCM decoder is unchanged.
# Reduced modes are *subsets* of the 8 magnitudes, never caps: mags 0..3 only
# shrink the step, so every codebook keeps a step-growing magnitude (>= 4).
# Silence: ARM emits 0x0,0x8,0x0,... (alternating sign, so the predictor does not
# ramp: nibble 0x0 alone adds +step/8).
HEADER_BITS = 3
MODES = (                       # (bits per sample, magnitudes)
    (0, ()),                    # silence
    (2, (0, 4)),
    (2, (1, 5)),
    (2, (2, 6)),
    (3, (0, 2, 4, 6)),
    (3, (1, 3, 5, 7)),
    (3, (0, 1, 3, 5)),
    (4, (0, 1, 2, 3, 4, 5, 6, 7)),
)
MODE_BITS = np.array([b for b, _ in MODES], dtype=np.int32)
MODE_MASK = np.array([sum(1 << m for m in mags) for _, mags in MODES], dtype=np.uint32)
TRELLIS_K = 8                   # paths kept by the encoder's M-algorithm search


def encode_and_pack_stream(pcm_16: np.ndarray, block_size: int,
                           noise_budget: np.ndarray | None = None, K: int = TRELLIS_K):
    """
    Trellis-search AICA ADPCM encode + block bit-pack (C core).
    noise_budget[b]: allowed squared-error sum (pcm16 units) for block b. Each block
    takes the cheapest bit width where some mode fits; else the lowest-error mode.
    No budget: every block is raw 4-bit.
    Returns (nibbles as the AICA sees them, packed bits, mode index per block).
    """
    x = np.ascontiguousarray(pcm_16, dtype=np.int16)
    n = len(x)
    nb = (n + block_size - 1) // block_size
    nib = np.zeros(n, dtype=np.uint8)
    modes = np.zeros(nb, dtype=np.uint8)
    bud = None if noise_budget is None else np.ascontiguousarray(noise_budget, dtype=np.float64)
    bits = _core.encode_stream(
        x.ctypes.data, n, block_size, None if bud is None else bud.ctypes.data, K,
        len(MODES), MODE_BITS.ctypes.data, MODE_MASK.ctypes.data, HEADER_BITS,
        nib.ctypes.data, modes.ctypes.data)
    return nib, int(bits), modes


def aica_adpcm_decode(nibbles: np.ndarray) -> np.ndarray:
    """Bit-exact AICA ADPCM decode of one channel (nibbles in play order)."""
    nib = np.ascontiguousarray(nibbles, dtype=np.uint8)
    out = np.empty(len(nib), dtype=np.int16)
    _core.decode_stream(nib.ctypes.data, len(nib), out.ctypes.data)
    return out


# ==============================================================================
# 3. PSYCHOACOUSTIC NOISE BUDGETS
# ==============================================================================
def _block_power(x: np.ndarray, block: int) -> np.ndarray:
    """Mean-square power per block, x in pcm16 units."""
    nb = (len(x) + block - 1) // block
    pad = np.zeros(nb * block)
    pad[:len(x)] = x
    return np.mean(pad.reshape(nb, block) ** 2, axis=1)


def _forward_mask(p: np.ndarray, decay: float) -> np.ndarray:
    """Short forward (post-) masking: masker decays geometrically per block."""
    out = np.empty_like(p)
    prev = 0.0
    for i, v in enumerate(p.tolist()):
        prev = v if v > prev * decay else prev * decay
        out[i] = prev
    return out


def _db(x: float) -> float:
    return 10.0 ** (x / 10.0)


# Quality profiles (dB). SMR = how far below the masker the coding noise must sit.
#   low_smr  : total low-band noise vs. low-band (L/R) power
#   high_smr : high-band noise vs. its masker (noise-like content)
#   spread   : upward spread of the <4 kHz masker into the high band
# "max" disables masking: every block is raw 4-bit ADPCM.
PROFILES = {
    "small":  dict(low_smr=17.0, high_smr=6.0,  spread=-20.0),
    "medium": dict(low_smr=17.0, high_smr=13.0, spread=-20.0),
    "high":   dict(low_smr=20.0, high_smr=13.0, spread=-30.0),
    "max":    None,
}
DEFAULT_PROFILE = "small"
FLOOR_DBFS = -72.0         # noise power always allowed (absolute threshold)


BMLD_DB = 12.0       # anti-phase (side) noise around in-phase (centred) content is
                     # ~10-15 dB easier to hear (binaural masking level difference)
SIDE_DROP_DB = -18.0 # side this far below mid (over ~32 ms): send nothing rather than
                     # noise; the image narrows slightly instead


TONAL_EXTRA_DB = 10.0  # extra SMR for tonal blocks (harmonics mask noise far less than noise does)
SPEECH_TONALITY = (0.25, 0.35)  # 1 s mean low-band tonality: music below, speech above
SPEECH_HIGH_EXTRA_DB = 7.0      # extra high-band SMR during speech ("medium"'s high band)


def tonality(x: np.ndarray, rate: int, block: int, f_lo: float, f_hi: float, nfft: int) -> np.ndarray:
    """
    Per-block tonality 0..1 from the spectral flatness (32 ms window centred on the
    block) over f_lo..f_hi: flatness -5 dB (noise-like) -> 0, -30 dB (harmonic) -> 1.
    """
    nb = (len(x) + block - 1) // block
    f, _, z = signal.stft(x, rate, nperseg=nfft, noverlap=nfft - block, padded=True)
    b = (f >= f_lo) & (f <= f_hi)
    p = np.abs(z[b]) ** 2 + 1e-12
    sfm = 10 * np.log10(np.exp(np.mean(np.log(p), axis=0)) / np.mean(p, axis=0))
    t = np.clip((sfm + 5.0) / -25.0, 0.0, 1.0)
    return np.pad(t, (0, max(0, nb - len(t))), mode="edge")[:nb]


def compute_noise_budgets(mid, side, high, profile, hb_block, hb_fs,
                          g_mid=1.0, g_side=1.0, g_high=1.0, high_bw=None):
    """
    Per-block allowed squared-error sums for each encoded stream (pcm16 units).

    mid (MID_FS), side (SIDE_FS), high (hb_fs) are the signals as they will be heard
    (before the encoder pre-EQ), so maskers are measured in the output domain.
    g_mid/g_side/g_high convert a stream's
    (white) coding noise to its power at the output through the playback path
    (interpolation, DSP filters, tilt); budgets are divided by them.

    Mid and side noise both land in L and R (L = M + S, R = M - S), so they share
    one budget derived from the low-band power, split equally; side noise is
    anti-phase and gets up to BMLD_DB less, scaled by how centred (mono) the masker is.
    Tonal blocks need up to TONAL_EXTRA_DB more SMR.
    """
    floor = (32768.0 * 10.0 ** (FLOOR_DBFS / 20.0)) ** 2

    p_mid = _block_power(mid, MID_BLOCK)       # both 4 ms blocks
    p_side = _block_power(side, SIDE_BLOCK)
    nb = min(len(p_mid), len(p_side))
    p_mid = np.pad(p_mid, (0, len(p_side) - nb)) if len(p_mid) < len(p_side) else p_mid
    p_side = np.pad(p_side, (0, len(p_mid) - len(p_side))) if len(p_side) < len(p_mid) else p_side
    p_low_mask = _forward_mask(p_mid + p_side, 0.6)
    t_low = tonality(mid, MID_FS, MID_BLOCK, 100.0, 3600.0, MID_FS * 32 // 1000)
    t_low = np.pad(t_low, (0, max(0, len(p_mid) - len(t_low))), mode="edge")[:len(p_mid)]
    low_allowed = np.maximum(floor, p_low_mask * _db(-profile["low_smr"] - TONAL_EXTRA_DB * t_low)) * 0.5
    mid_budget = low_allowed * MID_BLOCK / g_mid
    # BMLD shrinks fast as the masker decorrelates (wide stereo): with M, S uncorrelated
    # the L/R correlation is rho = (Pm - Ps) / (Pm + Ps).
    k = np.ones(8) / 8  # ~32 ms
    pm_s, ps_s = np.convolve(p_mid, k, "same"), np.convolve(p_side, k, "same")
    rho = (pm_s - ps_s) / (pm_s + ps_s + 1e-9)
    bmld = np.clip(10 * np.log10(1.0 / np.maximum(1.0 - rho, 1e-6)) - 3.0, 0.0, BMLD_DB)
    side_budget = low_allowed * _db(-bmld) * SIDE_BLOCK / g_side
    # Weak side: allow silence (dropping it) instead of coding it with audible noise
    side_budget = np.where(ps_s / (pm_s + 1e-9) < _db(SIDE_DROP_DB), np.inf, side_budget)

    # High band blocks span hb_block * 8000 / hb_fs samples of the 8 kHz low band
    p_high = _block_power(high, hb_block)
    pm_hb = _block_power(mid, hb_block * MID_FS // hb_fs)
    ps_hb = _block_power(side, hb_block * SIDE_FS // hb_fs)
    n_hb = min(len(pm_hb), len(ps_hb))
    p_low_hb = pm_hb[:n_hb] + ps_hb[:n_hb]
    p_low_hb = np.pad(p_low_hb, (0, max(0, len(p_high) - len(p_low_hb))))[:len(p_high)]
    masker = p_high + p_low_hb * _db(profile["spread"])
    masker = _forward_mask(masker, 0.75)
    t_high = tonality(high, hb_fs, hb_block, HB_HP_PASS_HZ,
                      high_bw if high_bw else hb_fs * 0.47, hb_fs * 32 // 1000)
    # Speech passages: their HF (fricatives, breath) reads as noise-like, yet noise
    # there is heard against the voiced harmonics below. Detect speech from the low
    # band's tonality averaged over ~1 s and add SPEECH_HIGH_EXTRA_DB of margin.
    w = np.convolve(t_low, np.ones(250) / 250, "same")  # 250 x 4 ms
    speech = np.clip((w - SPEECH_TONALITY[0]) / (SPEECH_TONALITY[1] - SPEECH_TONALITY[0]), 0.0, 1.0)
    speech_hb = np.repeat(speech, 2)  # 4 ms low blocks -> 2 ms high blocks
    speech_hb = np.pad(speech_hb, (0, max(0, len(t_high) - len(speech_hb))), mode="edge")[:len(t_high)]
    high_smr = profile["high_smr"] + TONAL_EXTRA_DB * t_high + SPEECH_HIGH_EXTRA_DB * speech_hb
    high_budget = np.maximum(floor, masker * _db(-high_smr)) * hb_block / g_high

    return mid_budget, side_budget, high_budget


# ==============================================================================
# 4. BAND SPLIT, AICA PLAYBACK CHAIN AND ENCODER PRE-EQ
# ==============================================================================
FS_AICA = 44100
FS_SPLIT = 32000
MID_FS = 16000              # mid voice: 16 kHz gives the encoder headroom up to ~28 dB on speech
SIDE_FS = 8000              # side voice: mostly dropped or coarse, 8 kHz is enough
MID_BLOCK = 64              # 4 ms
SIDE_BLOCK = 32             # 4 ms
SPLIT_PASS_HZ = 3400.0      # complementary linear-phase split: low <= 3.65 kHz,
SPLIT_STOP_HZ = 3650.0      # high = input - low
HB_HP_PASS_HZ = 3400.0      # high band starts here (tonality analysis); the DSP crossover is aica_dsp.py
TILT_CORNER_HZ = 2000.0   # DSP high shelf above this; the encoder pre-EQ applies the inverse,
TILT_DB = -6.0            # so the ADPCM sees less HF (-6: DSP boosts HF 6 dB; ~8% fewer bits, same band SNR)
PRE_EQ_MAX_DB = 12.0
PRE_EQ_TAPS = 1023


def split_filter() -> np.ndarray:
    n, beta = signal.kaiserord(70.0, (SPLIT_STOP_HZ - SPLIT_PASS_HZ) / (FS_SPLIT / 2))
    n |= 1
    return signal.firwin(n, (SPLIT_PASS_HZ + SPLIT_STOP_HZ) / 2, window=("kaiser", beta), fs=FS_SPLIT)


def playback_dsp(tilt_db: float) -> "aica_dsp.PlaybackDSP":
    """The AICA DSP playback program (aica_dsp.py) the encoder plans for."""
    return aica_dsp.PlaybackDSP(tilt_db, TILT_CORNER_HZ)


def pre_eq_filter(rate: int, resp) -> np.ndarray:
    """
    Encoder-side FIR (at the stream rate) inverting the stream's playback path:
    AICA linear interpolation (sinc^2) and the DSP response resp(f), gain and phase,
    capped at PRE_EQ_MAX_DB. Non-causal is fine: it runs offline in the encoder.
    """
    nfft = 16384
    f = np.fft.rfftfreq(nfft, 1.0 / rate)
    h = np.sinc(f / rate) ** 2 * resp(f)
    t = 1.0 / np.where(np.abs(h) < 1e-9, 1e-9, h)
    cap = 10.0 ** (PRE_EQ_MAX_DB / 20.0)
    t = t / np.maximum(1.0, np.abs(t) / cap)
    fir = np.roll(np.fft.irfft(t, nfft), PRE_EQ_TAPS // 2)[:PRE_EQ_TAPS]
    return fir * np.kaiser(PRE_EQ_TAPS, 8.0)


def noise_gain(rate: int, resp) -> float:
    """
    Output power of unit-power white coding noise in a voice at `rate`, after AICA
    linear interpolation (sinc^4 power weighting, images included) and the DSP resp(f).
    """
    f = np.linspace(0.0, FS_AICA / 2, 8192)
    h2 = np.sinc(f / rate) ** 4 * np.abs(resp(f)) ** 2
    return float(np.trapz(h2, f) / (rate / 2))


def _filt_same(x: np.ndarray, fir: np.ndarray) -> np.ndarray:
    """Zero-delay FIR (centre tap = time 0) along axis 0."""
    k = fir if x.ndim == 1 else fir[:, None]
    return signal.oaconvolve(x, k, mode="same", axes=0)


POST_MODES = ("clean", "radio")
RADIO_LP_HZ = 7000.0       # broadcast-style top end
RADIO_HP_HZ = 90.0         # broadcast-style low cut
RADIO_HISS_DBFS = -62.0    # steady hiss level (masks noise that gates on/off)
RADIO_SAT = 0.15           # soft saturation, y = x - k*x^3


def render_aica(mid, side, high, hb_fs, n_out, pan_q, pkt_sec, dspm, high_bw, post, rates=None):
    """
    Float model of AICA playback: voices (linear interpolation to 44.1 kHz, slot volume
    law; the high voice played by a left and a right slot whose TL is the pan, stepped
    every 16 ms) into the DSP program (dspm). Streams are float, +-1. rates: the voice
    rates (default nominal; pass aica_dsp.pitch()'s to match the hardware exactly).
    """
    rates = rates or (MID_FS, SIDE_FS, hb_fs)
    t_out = np.arange(n_out) / FS_AICA

    def up(x, rate):
        return np.interp(t_out, np.arange(len(x)) / rate, x, right=0.0)

    vol = aica_dsp.tl_gain(0)
    m, s = vol * up(mid, rates[0]), vol * up(side, rates[1])
    hb = up(high, rates[2])
    tl_l, tl_r = aica_dsp.pan_tl(pan_q)
    idx = np.minimum((t_out / pkt_sec).astype(np.int64), len(pan_q) - 1)
    g_l = np.array([aica_dsp.tl_gain(t) for t in range(256)])[tl_l][idx]
    g_r = np.array([aica_dsp.tl_gain(t) for t in range(256)])[tl_r][idx]
    out_l, out_r = dspm.render(m + s, m - s, 2.0 * g_l * hb, 2.0 * g_r * hb, hb_fs)

    if post == "radio":
        sos_radio = np.vstack([
            signal.butter(2, RADIO_HP_HZ, btype="highpass", fs=FS_AICA, output="sos"),
            signal.butter(4, min(RADIO_LP_HZ, high_bw), btype="lowpass", fs=FS_AICA, output="sos"),
        ])
        sos_hiss = signal.butter(1, 5000.0, btype="lowpass", fs=FS_AICA, output="sos")
        rng = np.random.default_rng(1234)  # fixed: identical in the reference render
        amp = 10.0 ** (RADIO_HISS_DBFS / 20.0)
        chans = []
        for x in (out_l, out_r):
            x = signal.sosfilt(sos_radio, x)
            h = signal.sosfilt(sos_hiss, rng.standard_normal(len(x)))
            x = np.clip(x + h * (amp / (np.std(h) + 1e-12)), -1.49, 1.49)
            chans.append(x - RADIO_SAT * x ** 3)
        out_l, out_r = chans

    return np.stack([np.clip(out_l, -1, 1), np.clip(out_r, -1, 1)], axis=-1)


# ==============================================================================
# 5. METRICS
# ==============================================================================
def _snr_db(ref, test):
    ref = np.asarray(ref, dtype=np.float64)
    e = np.asarray(test, dtype=np.float64) - ref
    return 10.0 * np.log10(np.sum(ref ** 2) / max(np.sum(e ** 2), 1e-12))


def seg_band_snr(ref, test, fs, f_hi):
    """
    Mean per-frame, per-third-octave SNR (dB, each clamped to -10..40), over bands
    with signal within 60 dB of the loudest band-frame. Closer to audibility than
    plain SNR: quiet bands and quiet moments count as much as loud ones.
    """
    vals = []
    for ch in range(ref.shape[1]):
        f, _, R = signal.stft(ref[:, ch], fs, nperseg=1024)
        _, _, E = signal.stft(test[:, ch] - ref[:, ch], fs, nperseg=1024)
        edges = 100.0 * 2.0 ** (np.arange(0, 40) / 3.0)
        edges = edges[edges <= f_hi]
        ps, pn = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (f >= lo) & (f < hi)
            if b.any():
                ps.append(np.sum(np.abs(R[b]) ** 2, axis=0))
                pn.append(np.sum(np.abs(E[b]) ** 2, axis=0))
        ps, pn = np.array(ps), np.array(pn)
        valid = ps > ps.max() * 1e-6
        snr = np.clip(10 * np.log10(np.maximum(ps, 1e-30) / np.maximum(pn, 1e-20)), -10, 40)
        vals.append(snr[valid].mean())
    return float(np.mean(vals))


# ==============================================================================
# 6. INPUT: APM (dca3-game streamed audio) reader
# ==============================================================================
# RIFF/WAVE header with format tag 0x20 (Yamaha ADPCM), 4 bits/sample, data at
# offset 2048. Each channel is one continuous AICA ADPCM stream, low nibble first.
# Stereo is split in 16 KiB blocks: 8 KiB of left nibbles, then 8 KiB of right
# (see dca3-game src/tools/aud2adpcm.c and src/miami/audio/sampman_dc.cpp).
APM_DATA_OFFSET = 2048
APM_CHANNEL_CHUNK = 8192


def is_apm(path: str) -> bool:
    with open(path, "rb") as f:
        h = f.read(44)
    return (len(h) >= 44 and h[0:4] == b"RIFF" and h[8:12] == b"WAVE"
            and int.from_bytes(h[20:22], "little") == 0x20)


def read_apm(path: str) -> tuple[int, np.ndarray]:
    """Decode an APM file. Returns (sample rate, int16 array [samples, channels])."""
    with open(path, "rb") as f:
        h = f.read(44)
        f.seek(APM_DATA_OFFSET)
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if h[0:4] != b"RIFF" or h[8:12] != b"WAVE" or h[36:40] != b"data":
        raise ValueError(f"{path}: not a RIFF/WAVE APM file")
    fmt = int.from_bytes(h[20:22], "little")
    channels = int.from_bytes(h[22:24], "little")
    rate = int.from_bytes(h[24:28], "little")
    bits = int.from_bytes(h[34:36], "little")
    data_size = int.from_bytes(h[40:44], "little")
    if fmt != 0x20 or bits != 4 or channels not in (1, 2):
        raise ValueError(f"{path}: unsupported APM (format 0x{fmt:x}, {bits} bits, {channels} ch)")

    data_size = min(data_size, len(data))
    samples = data_size * 2 // channels  # per channel
    if channels == 1:
        streams = [data[:data_size]]
    else:
        blk = 2 * APM_CHANNEL_CHUNK
        nblk = (len(data) + blk - 1) // blk
        padded = np.zeros(nblk * blk, dtype=np.uint8)
        padded[:len(data)] = data
        padded = padded.reshape(nblk, 2, APM_CHANNEL_CHUNK)
        streams = [padded[:, 0, :].reshape(-1), padded[:, 1, :].reshape(-1)]

    def nibbles(b):
        nib = np.empty(len(b) * 2, dtype=np.uint8)
        nib[0::2] = b & 0x0F
        nib[1::2] = b >> 4
        return nib[:samples]

    pcm = [aica_adpcm_decode(nibbles(s)) for s in streams]
    return rate, np.stack(pcm, axis=-1)


def read_ffmpeg(path: str) -> tuple[int, np.ndarray]:
    """Decode any ffmpeg-readable file (mp3, ogg, flac, ...) at its native rate."""
    import json
    import subprocess
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate", "-of", "json", path],
        check=True, capture_output=True).stdout)
    rate = int(probe["streams"][0]["sample_rate"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "2", "-f", "s16le", "-"],
        check=True, capture_output=True).stdout
    return rate, np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)


def load_audio(path: str) -> tuple[int, np.ndarray]:
    """Load a WAV, APM, or (via ffmpeg) any other audio file as (rate, float32 [samples, 2])."""
    with open(path, "rb") as f:
        h = f.read(12)
    if is_apm(path):
        fs, audio = read_apm(path)
    elif h[0:4] == b"RIFF" and h[8:12] == b"WAVE":
        fs, audio = wavfile.read(path)
    else:
        fs, audio = read_ffmpeg(path)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=-1)
    if audio.dtype == np.int16:
        audio_f = audio.astype(np.float32) / 32768.0
    elif audio.dtype == np.int32:
        audio_f = audio.astype(np.float32) / 2147483648.0
    elif audio.dtype == np.uint8:
        audio_f = (audio.astype(np.float32) - 128.0) / 128.0
    else:
        audio_f = audio.astype(np.float32)
    return fs, audio_f[:, :2]


# ==============================================================================
# 7. PAC FILE FORMAT (2 KiB CD-sector packets; see pac_bitstream.c)
# ==============================================================================
# Sector 0: file header. Then packets of PKT bytes, numbered from 0, each with a
# 16-byte header: u8 type (1 TABLE, 2 DATA), u8 flags (bit0: a sync point starts in
# this packet), u16 payload bytes, u32 sync frame, u16 sync offset, u16 n (TABLE:
# frames it covers; DATA, coder 0: header context at the sync point, the previous
# mode of each voice in 3 bits), u32 aux (DATA, coder 0: its TABLE packet).
# Coded data flows continuously across DATA packets (no padding per packet).
# Coder 0 (huffman): TABLE packets every TABLE_INTERVAL_S carry the code lengths
#   trained on the following interval. The first frame starting in each packet is a
#   sync point (bit offset in the header): every packet is a seek point.
# Coder 1 (range): one self-contained range-coded stream per KEY_INTERVAL_S; a sync
#   point (byte offset) marks where each starts. Seeks start at a sync point.
PKT = 2048
PKT_HDR = 16
PKT_CAP = PKT - PKT_HDR
FRAME_S = 0.016
TABLE_INTERVAL_S = 60.0
KEY_INTERVAL_S = 5.0
HUFF_MAXLEN = 10      # longest payload code = ARM lookup-table index bits (4 KiB table)
HDR_MAXLEN = 6        # longest block-header code
CODERS = ("huffman", "range")
_HDR_FMT = "<4sHBBI3I3I3II3IfffII"
_PKT_FMT = "<BBHIHHI"
NO_SYNC = 0xFFFFFFFF


class _Layout(ctypes.Structure):
    _fields_ = [("spf", ctypes.c_int32 * 3), ("block", ctypes.c_int32 * 3),
                ("mode_bits", ctypes.c_int32 * 8), ("mode_nm", ctypes.c_int32 * 8),
                ("mode_mags", (ctypes.c_int32 * 8) * 8)]


def _layout(spf, blocks):
    L = _Layout()
    for i in range(3):
        L.spf[i], L.block[i] = spf[i], blocks[i]
    for m, (b, mags) in enumerate(MODES):
        L.mode_bits[m], L.mode_nm[m] = b, len(mags)
        for j, g in enumerate(mags):
            L.mode_mags[m][j] = g
    return L


def _tuple(bits):
    return 4 if bits == 2 else 2


def _nsym(m):
    b, mags = MODES[m]
    return (2 * len(mags)) ** _tuple(b) if b else 0


def nib_of_code(m, code):
    """AICA nibble of code index `code` in mode m (sign * nm + magnitude index)."""
    mags = MODES[m][1]
    return (8 if code >= len(mags) else 0) | mags[code % len(mags)]


def limited_huffman_lengths(counts, maxlen=12):
    """Package-merge: optimal prefix code lengths <= maxlen for every symbol."""
    n = len(counts)
    items = sorted((float(c), (i,)) for i, c in enumerate(counts))
    cur = items
    for _ in range(maxlen - 1):
        pk = [(cur[j][0] + cur[j + 1][0], cur[j][1] + cur[j + 1][1]) for j in range(0, len(cur) - 1, 2)]
        cur = sorted(items + pk, key=lambda t: t[0])
    L = np.zeros(n, np.uint8)
    for _, members in cur[:2 * n - 2]:
        for i in members:
            L[i] += 1
    return L


def _code_lut():
    """lut[m][nibble] -> code index in mode m (sign * nm + magnitude index)."""
    lut = np.zeros((len(MODES), 16), np.int64)
    for m, (b, mags) in enumerate(MODES):
        for nib in range(16):
            if (nib & 7) in mags:
                lut[m, nib] = len(mags) * (nib >> 3) + mags.index(nib & 7)
    return lut


def _huff_tables(nibs, modes, blocks, bpf, f0, f1):
    """Code lengths for frames [f0, f1): hlen[s][prev][8], plen[s][m][256]."""
    lut = _code_lut()
    hlen = np.zeros((3, 8, 8), np.uint8)
    plen = np.zeros((3, 8, 256), np.uint8)
    for s in range(3):
        md = modes[s][f0 * bpf[s]:f1 * bpf[s]].astype(np.int64)
        prev = np.concatenate([[0], md[:-1]])
        hc = np.zeros((8, 8))
        np.add.at(hc, (prev, md), 1)
        for p in range(8):
            hlen[s, p] = limited_huffman_lengths(hc[p] + 0.01, HDR_MAXLEN)
        x = nibs[s][f0 * bpf[s] * blocks[s]:f1 * bpf[s] * blocks[s]].reshape(-1, blocks[s])
        for m, (b, mags) in enumerate(MODES):
            if not b:
                continue
            T, k = _tuple(b), 2 * len(mags)
            codes = lut[m][x[md == m]].reshape(-1, T)
            sym = (codes * (k ** np.arange(T - 1, -1, -1))).sum(axis=1)
            cnt = np.bincount(sym, minlength=_nsym(m)).astype(float)
            plen[s, m, :_nsym(m)] = limited_huffman_lengths(cnt + 0.01, HUFF_MAXLEN)
    return hlen, plen


def _table_blob(hlen, plen):
    vals = list(hlen.reshape(-1))
    for s in range(3):
        for m in range(8):
            vals += list(plen[s, m, :_nsym(m)])
    vals += [0] * (len(vals) & 1)
    v = np.array(vals, np.uint8)
    return bytes((v[0::2] << 4) | v[1::2])


def _parse_table_blob(blob):
    b = np.frombuffer(blob, np.uint8)
    v = np.empty(len(b) * 2, np.uint8)
    v[0::2], v[1::2] = b >> 4, b & 15
    hlen = v[:192].reshape(3, 8, 8).copy()
    plen = np.zeros((3, 8, 256), np.uint8)
    i = 192
    for s in range(3):
        for m in range(8):
            n = _nsym(m)
            plen[s, m, :n] = v[i:i + n]
            i += n
    return hlen, plen


def _pkt(ptype, payload, sync_frame=NO_SYNC, sync_off=0, nfr=0, aux=0):
    flags = 0 if sync_frame == NO_SYNC else 1
    return struct.pack(_PKT_FMT, ptype, flags, len(payload), sync_frame, sync_off, nfr, aux) + payload


def _chop(payload, sync):
    """Cut a continuous payload into DATA packet payloads; sync[k] = (frame, offset) or None."""
    n = max(1, (len(payload) + PKT_CAP - 1) // PKT_CAP)
    return [(payload[k * PKT_CAP:(k + 1) * PKT_CAP], sync[k] if k < len(sync) else None) for k in range(n)]


def write_pac(path, coder, nibs, modes, pan, rates, spf, blocks, nframes, nsamples,
              source_fs, gain, high_bw, tilt_db):
    """Write a PAC file. nibs/modes padded to whole frames. Returns file bytes."""
    bpf = [spf[i] // blocks[i] for i in range(3)]
    L = _layout(spf, blocks)
    arrs = [np.ascontiguousarray(a, np.uint8) for a in (*nibs, *modes, pan)]
    ptrs = [a.ctypes.data for a in arrs]
    max_frame_bytes = 16 + sum(spf) * 3 // 4  # 12-bit codes per 2 nibbles, + headers
    packets = []
    if coder == "huffman":
        per = max(1, int(round(TABLE_INTERVAL_S / FRAME_S)))
        for f0 in range(0, nframes, per):
            f1 = min(nframes, f0 + per)
            hlen, plen = _huff_tables(nibs, modes, blocks, bpf, f0, f1)
            blob = _table_blob(hlen, plen)
            assert len(blob) <= PKT_CAP
            tpk = len(packets)
            packets.append(_pkt(1, blob, f0, 0, f1 - f0))
            hl, pl = np.ascontiguousarray(hlen), np.ascontiguousarray(plen)
            out = np.zeros((f1 - f0) * max_frame_bytes + PKT, np.uint8)
            maxp = len(out) // PKT_CAP + 2
            sf, sb, sp = np.zeros(maxp, np.int64), np.zeros(maxp, np.int32), np.zeros(maxp, np.int32)
            bits = _core.huff_pack_stream(ctypes.byref(L), hl.ctypes.data, pl.ctypes.data, *ptrs,
                                          f0, f1, PKT_CAP, out.ctypes.data, len(out),
                                          sf.ctypes.data, sb.ctypes.data, sp.ctypes.data, maxp)
            if bits < 0:
                raise RuntimeError("huffman stream overflow")
            payload = out[:(bits + 31) // 32 * 4].tobytes()  # whole 32-bit words
            sync = [(int(sf[k]), int(sb[k]), int(sp[k])) if sf[k] >= 0 else None for k in range(maxp)]
            for chunk, sy in _chop(payload, sync):
                packets.append(_pkt(2, chunk, *(sy if sy else (NO_SYNC, 0, 0)), aux=tpk))
    else:
        key = max(1, int(round(KEY_INTERVAL_S / FRAME_S)))
        payload, keys = bytearray(), []
        out = np.zeros(key * max_frame_bytes + 64, np.uint8)
        for f0 in range(0, nframes, key):
            f1 = min(nframes, f0 + key)
            nb = _core.rc_pack_stream(ctypes.byref(L), *ptrs, f0, f1, out.ctypes.data)
            keys.append((f0, len(payload)))
            payload += out[:nb].tobytes()
        sync = [None] * ((len(payload) + PKT_CAP - 1) // PKT_CAP + 1)
        for f0, off in keys:
            k = off // PKT_CAP
            if sync[k] is not None:
                raise RuntimeError("two key points in one packet; raise KEY_INTERVAL_S")
            sync[k] = (f0, off - k * PKT_CAP)
        for chunk, sy in _chop(bytes(payload), sync):
            packets.append(_pkt(2, chunk, *(sy if sy else (NO_SYNC, 0))))
    hdr = struct.pack(_HDR_FMT, b"PAC1", 2, CODERS.index(coder), 3, source_fs,
                      *rates, *spf, *blocks, nframes, *nsamples, gain, high_bw, tilt_db,
                      len(packets), 0)
    hdr += bytes(b for bits, mags in MODES for b in [bits, len(mags)] + list(mags) + [0] * (8 - len(mags)))
    with open(path, "wb") as f:
        f.write(hdr.ljust(PKT, b"\0"))
        for p in packets:
            f.write(p.ljust(PKT, b"\0"))
    return PKT * (1 + len(packets))


def _huff_luts(blob):
    hlen, plen = _parse_table_blob(blob)
    hl = np.zeros((3, 8, 4096), np.uint16)
    pl = np.zeros((3, 8, 4096), np.uint16)
    for s in range(3):
        for i in range(8):
            hv = np.ascontiguousarray(hlen[s, i])
            _core.huff_build_lut(hv.ctypes.data, 8, hl[s, i].ctypes.data)
            if MODES[i][0]:
                pv = np.ascontiguousarray(plen[s, i])
                _core.huff_build_lut(pv.ctypes.data, _nsym(i), pl[s, i].ctypes.data)
    return hl, pl


def read_pac(path, start_packet=0):
    """
    Decode a PAC file from the first sync point at or after start_packet (a seek).
    Returns header fields and nibbles/modes/pan for all frames (frames before the
    seek point are left zero) plus the frame decoding started at.
    """
    raw = open(path, "rb").read()
    h = struct.unpack_from(_HDR_FMT, raw, 0)
    magic, ver, coder, ns, source_fs = h[:5]
    rates, spf, blocks = h[5:8], h[8:11], h[11:14]
    nframes, nsamples = h[14], h[15:18]
    gain, high_bw, tilt_db, npk = h[18], h[19], h[20], h[21]
    assert magic == b"PAC1" and ver == 2 and ns == 3
    bpf = [spf[i] // blocks[i] for i in range(3)]
    L = _layout(spf, blocks)
    nibs = [np.zeros(nframes * spf[i], np.uint8) for i in range(3)]
    modes = [np.zeros(nframes * bpf[i], np.uint8) for i in range(3)]
    pan = np.zeros(nframes, np.uint8)
    outp = [a.ctypes.data for a in (*nibs, *modes, pan)]
    pk = []
    for p in range(npk):
        off = PKT * (1 + p)
        t, fl, nb, sf, so, nfr, aux = struct.unpack_from(_PKT_FMT, raw, off)
        pk.append(dict(type=t, sync=fl & 1, sf=sf, so=so, nfr=nfr, aux=aux,
                       data=raw[off + PKT_HDR:off + PKT_HDR + nb]))
    start_frame = None
    if CODERS[coder] == "huffman":
        tables = [i for i, q in enumerate(pk) if q["type"] == 1]
        for ti, t in enumerate(tables):
            end = tables[ti + 1] if ti + 1 < len(tables) else npk
            f_end = pk[t]["sf"] + pk[t]["nfr"]
            if end <= start_packet:
                continue
            first = max(t + 1, start_packet)
            q0 = next((q for q in range(first, end) if pk[q]["sync"]), None)
            if q0 is None:
                continue
            hl, pl = _huff_luts(pk[t]["data"])
            buf = np.frombuffer(b"".join(pk[q]["data"] for q in range(q0, end)) + b"\0" * 4, np.uint8).copy()
            f0 = pk[q0]["sf"]
            start_frame = f0 if start_frame is None else start_frame
            r = _core.huff_unpack_stream(ctypes.byref(L), hl.ctypes.data, pl.ctypes.data,
                                         buf.ctypes.data, len(buf), pk[q0]["so"], f0, f_end,
                                         pk[q0]["nfr"], *outp)
            if r < 0:
                raise RuntimeError(f"corrupt huffman data after packet {q0}")
    else:
        payload = np.frombuffer(b"".join(q["data"] for q in pk) + b"\0" * 8, np.uint8).copy()
        keys = [(q["sf"], i * PKT_CAP + q["so"], i) for i, q in enumerate(pk) if q["sync"]]
        for j, (f0, off, i) in enumerate(keys):
            if i < start_packet:
                continue
            f1, end = (keys[j + 1][0], keys[j + 1][1]) if j + 1 < len(keys) else (nframes, len(payload))
            start_frame = f0 if start_frame is None else start_frame
            seg = np.ascontiguousarray(payload[off:end + 8])
            _core.rc_unpack_stream(ctypes.byref(L), seg.ctypes.data, len(seg), f0, f1, *outp)
    return dict(coder=CODERS[coder], source_fs=source_fs, rates=rates, spf=spf, blocks=blocks,
                nframes=nframes, nsamples=nsamples, gain=gain, high_bw=high_bw, tilt_db=tilt_db,
                packets=npk, nibs=nibs, modes=modes, pan=pan, start_frame=start_frame)


# ==============================================================================
# 8. FULL PIPELINE
def compute_noise_budgets_full(mid, side, rate, block, profile, g_mid, g_side, bw):
    """No band split (baseline): mid and side are full-band voices at `rate`; the low
    band's rules (shared L/R masker, tonality, side BMLD and drop) on the whole band."""
    floor = (32768.0 * 10.0 ** (FLOOR_DBFS / 20.0)) ** 2
    p_mid, p_side = _block_power(mid, block), _block_power(side, block)
    n = min(len(p_mid), len(p_side))
    p_mid, p_side = p_mid[:n], p_side[:n]
    t = tonality(mid, rate, block, 100.0, bw, rate * 32 // 1000)
    t = np.pad(t, (0, max(0, n - len(t))), mode="edge")[:n]
    allowed = np.maximum(floor, _forward_mask(p_mid + p_side, 0.6)
                         * _db(-profile["low_smr"] - TONAL_EXTRA_DB * t)) * 0.5
    k = np.ones(max(1, rate * 32 // 1000 // block))
    k /= k.sum()
    pm_s, ps_s = np.convolve(p_mid, k, "same"), np.convolve(p_side, k, "same")
    rho = (pm_s - ps_s) / (pm_s + ps_s + 1e-9)
    bmld = np.clip(10 * np.log10(1.0 / np.maximum(1.0 - rho, 1e-6)) - 3.0, 0.0, BMLD_DB)
    side_budget = allowed * _db(-bmld) * block / g_side
    side_budget = np.where(ps_s / (pm_s + 1e-9) < _db(SIDE_DROP_DB), np.inf, side_budget)
    return allowed * block / g_mid, side_budget


# ==============================================================================
def simulate_dreamcast_aica_pipeline(
    input_wav: str,
    output_wav: str,
    profile: str = DEFAULT_PROFILE,
    start_sec: float = 0.0,
    duration: float | None = None,
    post: str = "clean",
    tilt_db: float | None = None,
    K: int = TRELLIS_K,
    bypass: tuple = (),
    coder: str = "huffman",
    split: bool = True,
):
    """bypass: stream names ("mid", "side", "high") to play unquantized (diagnostics).
    split=False: comparison baseline without the band split -- full-band mid and side
    voices at the source's rate (16 or 32 kHz), no high voice (left silent in the
    stream), DSP = M/S matrix + tilt (+ image low-pass for 16 kHz voices)."""
    prof = PROFILES[profile]
    tilt_db = TILT_DB if tilt_db is None else tilt_db
    fs, audio_f = load_audio(input_wav)
    s0 = int(round(start_sec * fs))
    s1 = len(audio_f) if duration is None else min(len(audio_f), s0 + int(round(duration * fs)))
    audio_f = audio_f[s0:s1].astype(np.float64)
    if len(audio_f) == 0:
        raise ValueError("selected range is empty")

    # 1. Resample to 32 kHz (polyphase). The source's real bandwidth picks the
    #    high-band voice rate: nothing above 8 kHz -> 16 kHz voice, else 32 kHz.
    r = Fraction(FS_SPLIT, fs).limit_denominator(1000)
    x32 = signal.resample_poly(audio_f, r.numerator, r.denominator, axis=0)
    duration_sec = len(x32) / FS_SPLIT
    high_bw = min(fs / 2.0, FS_SPLIT / 2.0) * 0.94
    hb_fs = 16000 if fs / 2.0 <= 8000 else 32000
    hb_block = hb_fs // 500  # 2 ms blocks

    # 2. Complementary linear-phase split: low <= 3.65 kHz, high = input - low
    low32 = _filt_same(x32, split_filter())
    high32 = x32 - low32

    # 3. Low band -> 8 kHz mid/side (already band-limited, so plain decimation)
    low8 = low32[::4]
    mid16 = 0.5 * (low32[::2, 0] + low32[::2, 1])
    side8 = 0.5 * (low8[:, 0] - low8[:, 1])

    # 4. High band: mono + 16 ms intensity pan envelopes, at the voice rate
    pkt = 512  # samples @ 32 kHz = 16 ms
    npk = (len(high32) + pkt - 1) // pkt
    pad = np.zeros((npk * pkt, 2))
    pad[:len(high32)] = high32
    rms = np.sqrt(np.mean(pad.reshape(npk, pkt, 2) ** 2, axis=1)) + 1e-9
    # 1 byte per 16 ms packet: q/255 of the way to full left (l + r = 2)
    pan_q = np.clip(np.round(rms[:, 0] / rms.sum(axis=1) * 255.0), 0, 255).astype(np.uint8)
    high_mono = 0.5 * (high32[:, 0] + high32[:, 1])
    if hb_fs != FS_SPLIT:
        high_mono = signal.resample_poly(high_mono, hb_fs, FS_SPLIT)

    rates, blocks = (MID_FS, SIDE_FS, hb_fs), (MID_BLOCK, SIDE_BLOCK, hb_block)
    if not split:
        # baseline: full band at the voice rate, no high voice (silent 8 kHz stub)
        vr = hb_fs
        rr = Fraction(vr, fs).limit_denominator(1000)
        xv = signal.resample_poly(audio_f, rr.numerator, rr.denominator, axis=0)
        mid16, side8 = 0.5 * (xv[:, 0] + xv[:, 1]), 0.5 * (xv[:, 0] - xv[:, 1])
        high_mono = np.zeros(npk * 128)
        pan_q = np.full(npk, 128, np.uint8)
        rates, blocks = (vr, vr, 8000), (64, 64, 128)
        hb_fs = 8000

    # 5. Encoder pre-EQ: invert each voice's playback path (interpolation + DSP)
    dspm = playback_dsp(tilt_db) if split else aica_dsp.PlaybackDSPFull(tilt_db, TILT_CORNER_HZ, rates[0])
    resp_low, resp_high = dspm.resp_low, (lambda f: dspm.resp_high(f, hb_fs))
    eq_mid = pre_eq_filter(rates[0], resp_low)
    eq_side = pre_eq_filter(rates[1], resp_low)
    eq_high = pre_eq_filter(hb_fs, resp_high)
    streams = [_filt_same(mid16, eq_mid), _filt_same(side8, eq_side), _filt_same(high_mono, eq_high)]
    # Per-track headroom so the pre-EQ boost never clips; the DSP output gain undoes it
    peak = max(float(np.max(np.abs(st))) for st in streams)
    gain = min(1.0, 0.98 / peak)
    pcm = [np.clip(np.round(st * gain * 32767.0), -32768, 32767).astype(np.int16) for st in streams]
    # Pad every voice to whole 16 ms frames (npk frames)
    spf = tuple(x * 16 // 1000 for x in rates)
    nsamples = tuple(len(p) for p in pcm)
    pcm = [np.pad(p, (0, npk * n - len(p))) for p, n in zip(pcm, spf)]

    # 6. Perceptual noise budgets, then trellis encode (3 voices in parallel)
    if prof is not None:
        heard = [np.pad(st * gain * 32767.0, (0, npk * n - len(st))) for st, n in zip((mid16, side8, high_mono), spf)]
    if prof is not None and not split:
        bm, bs = compute_noise_budgets_full(heard[0], heard[1], rates[0], blocks[0], prof,
                                            noise_gain(rates[0], resp_low), noise_gain(rates[1], resp_low),
                                            high_bw)
        budgets = (bm, bs, np.full(len(heard[2]) // blocks[2], np.inf))
    elif prof is not None:
        budgets = compute_noise_budgets(*heard, prof, hb_block, hb_fs,
                                        noise_gain(MID_FS, resp_low), noise_gain(SIDE_FS, resp_low),
                                        noise_gain(hb_fs, resp_high),
                                        high_bw)
    else:
        budgets = (None, None, None)
    with ThreadPoolExecutor(3) as ex:
        enc = list(ex.map(lambda i: encode_and_pack_stream(pcm[i], blocks[i], budgets[i], K), range(3)))

    # 7. Write the PAC file, read it back, check it decodes bit-identically, and
    #    play back what was decoded from the file.
    pac_path = os.path.splitext(output_wav)[0] + ".pac"
    pac_args = (pan_q, rates, spf, blocks, npk, nsamples, fs, gain, high_bw, tilt_db)
    file_bytes = {}
    for cd in CODERS:
        path = pac_path if cd == coder else pac_path + ".tmp"
        file_bytes[cd] = write_pac(path, cd, [e[0] for e in enc], [e[2] for e in enc], *pac_args)
        if path != pac_path:
            os.remove(path)
    rd = read_pac(pac_path)
    ok = (all(np.array_equal(a, e[0]) for a, e in zip(rd["nibs"], enc))
          and all(np.array_equal(a, e[2]) for a, e in zip(rd["modes"], enc))
          and np.array_equal(rd["pan"], pan_q))
    if not ok:
        raise RuntimeError(f"{pac_path} does not decode to the encoded streams")
    dec = [aica_adpcm_decode(n)[:ns] for n, ns in zip(rd["nibs"], nsamples)]
    pcm = [p[:ns] for p, ns in zip(pcm, nsamples)]

    bits_pan = npk * 8  # 1 byte DIPAN per 16 ms packet
    total_bits = sum(e[1] for e in enc) + bits_pan

    def kbs(bits):
        return bits / 8 / 1024 / duration_sec

    def mode_mix(m):
        h = np.bincount(m, minlength=len(MODES)) / max(len(m), 1) * 100.0
        by_bits = {}
        for i, (b, _) in enumerate(MODES):
            by_bits[b] = by_bits.get(b, 0.0) + h[i]
        return " ".join(f"{b}b:{v:4.1f}%" for b, v in sorted(by_bits.items()))

    names = (f"Low-Mid  ({rates[0] // 1000} kHz)", f"Low-Side ({rates[1] // 1000:2d} kHz)",
             f"High-Int ({hb_fs // 1000} kHz)") if split else (
             f"Mid full ({rates[0] // 1000} kHz)", f"Side full({rates[1] // 1000} kHz)", "(no high voice)  ")
    print("=== Dreamcast AICA Joint-Stereo + Perceptual Codec Report ===")
    print(f"Profile         : {profile}, trellis K={K}, DSP tilt {-tilt_db:+g} dB HF, "
          f"DSP program {dspm.mpro_words()[2]}/128 steps")
    print(f"Track Duration  : {duration_sec:.2f} s, source {fs} Hz, high band "
          f"{SPLIT_PASS_HZ/1000:.1f}-{high_bw/1000:.1f} kHz")
    for nm, e, p, d in zip(names, enc, pcm, dec):
        print(f"{nm}: {kbs(e[1]):5.2f} KB/s  SNR {_snr_db(p, d):5.1f} dB  [{mode_mix(e[2])}]")
    print(f"Pan envelopes   : {kbs(bits_pan):5.2f} KB/s")
    print(f"Fixed packing   : {kbs(total_bits):.2f} KB/s ({total_bits / 1000 / duration_sec:.1f} kbps)")
    for cd in CODERS:
        b = file_bytes[cd] * 8
        print(f"PAC file {cd:7s}: {kbs(b):.2f} KB/s ({b / 1000 / duration_sec:.1f} kbps), "
              f"{100 * (1 - b / total_bits):4.1f}% below fixed packing, incl. headers/tables/padding"
              + ("  <- written, decodes bit-identically" if cd == coder else ""))
    if gain < 1.0:
        print(f"Headroom        : {20 * np.log10(gain):.1f} dB (restored by DSP output gain)")

    # 7. Playback through the DSP program's model. Metrics use the clean voicing; the
    #    written file uses the requested one.
    n_out = int(round(duration_sec * FS_AICA))
    rargs = (hb_fs, n_out, pan_q, pkt / FS_SPLIT, dspm, high_bw)
    rkw = dict(rates=rates)
    dec = [p if nm in bypass else d for nm, p, d in zip(("mid", "side", "high"), pcm, dec)]
    dec_f = [d / (32768.0 * gain) for d in dec]
    unq_f = [p / (32768.0 * gain) for p in pcm]
    out_m = render_aica(*dec_f, *rargs, "clean", **rkw)
    chain_m = render_aica(*unq_f, *rargs, "clean", **rkw)
    r = Fraction(FS_AICA, fs).limit_denominator(1000)
    src = signal.resample_poly(audio_f, r.numerator, r.denominator, axis=0)[:n_out]
    k = min(len(src), n_out)
    src, out_m, chain_m = src[:k], out_m[:k], chain_m[:k]
    top = high_bw if fs / 2 > 8000 else fs / 2 * 0.94
    print(f"Coding noise    : SNR {_snr_db(chain_m, out_m):5.1f} dB, "
          f"band SNR {seg_band_snr(chain_m, out_m, FS_AICA, top):5.1f} dB  (output vs unquantized chain)")
    print(f"Chain vs source : SNR {_snr_db(src, chain_m):5.1f} dB, "
          f"band SNR {seg_band_snr(src, chain_m, FS_AICA, top):5.1f} dB  (split/playback design loss)")
    print(f"Output vs source: SNR {_snr_db(src, out_m):5.1f} dB, "
          f"band SNR {seg_band_snr(src, out_m, FS_AICA, top):5.1f} dB")

    out = out_m if post == "clean" else render_aica(*dec_f, *rargs, post, **rkw)
    wavfile.write(output_wav, FS_AICA, (out * 32767.0).astype(np.int16))
    print(f"Saved simulated AICA output ({post}) to: {output_wav}")
    return dict(kbs=kbs(file_bytes[coder] * 8), pac=pac_path, src=src, out=out_m, chain=chain_m, enc=enc,
                rates=rates, blocks=blocks, duration=duration_sec, pan_bytes=npk,
                pan_q=pan_q, gain=gain, dspm=dspm, dec=dec, nsamples=nsamples, hb_fs=hb_fs, high_bw=high_bw)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Dreamcast AICA joint-stereo + perceptual ADPCM codec simulator")
    ap.add_argument("input", help="input: WAV, dca3-game APM (detected from its header), or anything ffmpeg reads")
    ap.add_argument("output", help="simulated AICA output WAV (44.1 kHz)")
    ap.add_argument("-p", "--profile", choices=list(PROFILES), default=DEFAULT_PROFILE,
                    help="quality profile: small, medium, high, max (default: %(default)s)")
    ap.add_argument("--post", choices=POST_MODES, default="clean",
                    help="playback DSP voicing: clean or radio "
                         "(broadcast EQ, steady hiss, soft saturation) (default: %(default)s)")
    ap.add_argument("--no-split", action="store_true",
                    help="comparison baseline: no band split (full-band mid/side voices at the "
                         "source rate, no high voice)")
    ap.add_argument("--coder", choices=CODERS, default="huffman",
                    help="PAC entropy coder: huffman (ARM7-decodable) or range "
                         "(adaptive, SH4) (default: %(default)s)")
    ap.add_argument("--start", type=float, default=0.0, metavar="SEC",
                    help="start offset into the input, seconds")
    ap.add_argument("--duration", type=float, default=None, metavar="SEC",
                    help="length to process, seconds (default: to the end)")
    ap.add_argument("--decode-apm", action="store_true",
                    help="only decode the APM input to a 16-bit WAV and exit")
    a = ap.parse_args()
    if a.decode_apm:
        rate, pcm = read_apm(a.input)
        wavfile.write(a.output, rate, pcm)
        print(f"Decoded {a.input}: {pcm.shape[1]} ch, {rate} Hz, "
              f"{len(pcm) / rate:.2f} s -> {a.output}")
    else:
        simulate_dreamcast_aica_pipeline(a.input, a.output,
                                         profile=a.profile,
                                         start_sec=a.start, duration=a.duration,
                                         post=a.post, coder=a.coder, split=not a.no_split)
