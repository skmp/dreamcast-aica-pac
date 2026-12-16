#!/usr/bin/env python3
"""
Encode a clip, play the PAC voices through the caique AICA model (ADPCM slots + the
PAC DSP program, dsp/play_caique), and compare with the float playback model run at the
same (AICA) voice rates. Writes the caique output as a WAV.

    caique_check.py INPUT OUT.wav [--seconds S] [--start S] [-p PROFILE]
"""
import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import aica_dsp  # noqa: E402
import dreamcast_aica_codec_sim as c  # noqa: E402

PLAYER = os.path.join(HERE, "play_caique")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("-p", "--profile", default=c.DEFAULT_PROFILE)
    ap.add_argument("--no-split", action="store_true", help="the no-band-split baseline")
    ap.add_argument("--only", choices=("mid", "side", "high"), help="silence the other voices (debug)")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            r = c.simulate_dreamcast_aica_pipeline(a.input, os.path.join(tmp, "sim.wav"), profile=a.profile,
                                                   start_sec=a.start, duration=a.seconds,
                                                   split=not a.no_split)
        hb_fs, dspm = r["hb_fs"], r["dspm"]
        if a.only:
            keep = ("mid", "side", "high").index(a.only)
            for i in range(3):
                if i != keep:
                    n = len(r["enc"][i][0])
                    r["enc"][i] = (np.tile(np.array([0, 8], np.uint8), n // 2 + 1)[:n],) + tuple(r["enc"][i][1:])
                    r["dec"][i] = np.zeros_like(r["dec"][i])
        words, coefs, nsteps = dspm.mpro_words()
        prog = os.path.join(tmp, "prog.bin")
        with open(prog, "wb") as f:
            f.write(words.astype("<u2").tobytes())
            f.write(coefs.astype("<i2").tobytes())
        rates = r["rates"]
        tl_l, tl_r = aica_dsp.pan_tl(r["pan_q"])
        hb, hr = (aica_dsp.B_HL16, aica_dsp.B_HR16) if hb_fs == 16000 else (aica_dsp.B_HL, aica_dsp.B_HR)
        n_out = int(round(r["duration"] * aica_dsp.FS))
        lines = [f"prog {prog}", f"samples {n_out}", f"out {os.path.join(tmp, 'out.raw')}"]
        for i, (nib, bus, tl) in enumerate(((r["enc"][0][0], aica_dsp.B_M, "0"),
                                            (r["enc"][1][0], aica_dsp.B_S, "0"),
                                            (r["enc"][2][0], hb, tl_l), (r["enc"][2][0], hr, tl_r))):
            nf = os.path.join(tmp, f"v{i}.nib")
            nib = np.asarray(nib, np.uint8)
            nib = np.concatenate([nib, np.zeros(len(nib) & 1, np.uint8)])
            (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8).tofile(nf)
            rate = rates[min(i, 2)]
            oct_, fns, _ = aica_dsp.pitch(rate)
            if not isinstance(tl, str):
                tf = os.path.join(tmp, f"v{i}.tl")
                np.asarray(tl, np.uint8).tofile(tf)
                tl = tf
            lines.append(f"voice {nf} {oct_ & 15} {fns} {bus} {aica_dsp.IMXL} {tl}")
        cfg = os.path.join(tmp, "cfg.txt")
        open(cfg, "w").write("\n".join(lines) + "\n")
        subprocess.run([PLAYER, cfg], check=True)
        hw = np.fromfile(os.path.join(tmp, "out.raw"), "<i2").reshape(-1, 2).astype(float) * 2 / 32768.0

    # float model at the hardware's voice rates, same scale (no headroom restore)
    arates = tuple(aica_dsp.pitch(x)[2] for x in rates)
    dec = [d / 32768.0 for d in r["dec"]]
    ref = c.render_aica(*dec, hb_fs, n_out, r["pan_q"], 0.016, dspm, r["high_bw"], "clean", rates=arates)
    if os.environ.get("DUMP"):
        np.save(os.environ["DUMP"] + "_hw.npy", hw); np.save(os.environ["DUMP"] + "_ref.npy", ref)
    # alignment: the caique path has a few samples of pipeline delay
    best = None
    for lag in range(0, 16):
        e = hw[lag:lag + n_out - 64] - ref[:n_out - 64]
        p = np.mean(e ** 2)
        if best is None or p < best[1]:
            best = (lag, p)
    lag = best[0]
    k = n_out - 64
    hwa, refa = hw[lag:lag + k], ref[:k]
    snr = c._snr_db(refa, hwa)
    print(f"caique: {nsteps}/128 DSP steps, {r['duration']:.1f} s, pipeline delay {lag} samples")
    print(f"caique vs float model: SNR {snr:.1f} dB, band SNR "
          f"{c.seg_band_snr(refa, hwa, aica_dsp.FS, 15000.0):.1f} dB  (DSP fixed point + slot rounding)")
    print(f"peak {np.max(np.abs(hwa)):.3f} (caique), {np.max(np.abs(refa)):.3f} (model)")
    out = hwa / r["gain"]
    wavfile.write(a.output, aica_dsp.FS, (np.clip(out, -1, 1) * 32767).astype(np.int16))
    print(f"wrote {a.output} (headroom restored)")


if __name__ == "__main__":
    main()
