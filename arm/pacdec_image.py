#!/usr/bin/env python3
"""
Build a wave-RAM image that runs arm/pacdec.s on a PAC file (Huffman coder), run it on
the wren7 ARM7DI model with the measured console timing, and check the nibbles it
writes against the reference decoder (read_pac).

    pacdec_image.py FILE.pac [--seconds S] [--start-packet P]

Decodes from the first sync point at or after packet P (default: the first DATA
packet) to the end of that table's interval, or S seconds, whichever is first.
Reports MCLK per second of audio and the share of the ARM (22.5792 MHz MCLK).
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import dreamcast_aica_codec_sim as c  # noqa: E402

DC_ARM_BIN = os.environ.get("DC_ARM_BIN", "/opt/toolchains/dc-dca3/arm-eabi/bin")
WREN7RUN = os.environ.get("WREN7RUN", "/home/skmp/projects/fpgadc/wren7-rtl/build/model/wren7run")
MCLK = 22579200
LB, HB = 10, 6

# wave RAM layout
PARAMS = 0x10000
HLUT = 0x11000          # 3 voices x 8 previous modes x 2^HB words
REGION = 0x13000        # per (voice, mode): 4 KiB payload table + descriptor at +4096
REGION_STRIDE = 4096 + 256
SRC = 0x40000          # up to 768 KiB of bitstream
OUT = (0x100000, 0x140000, 0x160000)   # mid 256 KiB, side 128 KiB, high 512 KiB (30 s)
PAN = 0x1E0000
RAM = 0x200000


def build_code(tmp):
    t = os.path.join(DC_ARM_BIN, "arm-eabi-")
    o, elf, bin_ = (os.path.join(tmp, "pacdec" + e) for e in (".o", ".elf", ".bin"))
    subprocess.run([t + "as", "-mcpu=arm7", os.path.join(HERE, "pacdec.s"), "-o", o], check=True)
    subprocess.run([t + "ld", "-Ttext=0", "-N", "-e", "0", "--no-warn-rwx-segments", "-o", elf, o], check=True)
    subprocess.run([t + "objcopy", "-O", "binary", elf, bin_], check=True)
    syms = {}
    for line in subprocess.run([t + "nm", elf], capture_output=True, text=True, check=True).stdout.split("\n"):
        p = line.split()
        if len(p) == 3:
            syms[p[2]] = int(p[0], 16)
    return open(bin_, "rb").read(), syms


def canon(lens):
    """Canonical codes, same order as pac_bitstream.c canon()."""
    lens = list(lens)
    maxl = max(lens) if lens else 0
    bl = [0] * (maxl + 2)
    for l in lens:
        bl[l] += 1
    bl[0] = 0
    code, nxt = 0, [0] * (maxl + 2)
    for b in range(1, maxl + 1):
        code = (code + bl[b - 1]) << 1
        nxt[b] = code
    out = [0] * len(lens)
    for i, l in enumerate(lens):
        if l:
            out[i] = nxt[l]
            nxt[l] += 1
    return out


def fill_lut(lens, bits, value_of):
    lut = np.zeros(1 << bits, np.uint32)
    for sym, (l, cd) in enumerate(zip(lens, canon(lens))):
        if l:
            if l > bits:
                raise ValueError(f"code length {l} > table bits {bits}")
            sh = bits - l
            lut[cd << sh:(cd + 1) << sh] = value_of(sym) | l
    return lut


def build_image(pac, code, syms, start_packet, max_frames):
    raw = open(pac, "rb").read()
    h = struct.unpack_from(c._HDR_FMT, raw, 0)
    coder, spf, blocks, nframes, npk = h[2], h[8:11], h[11:14], h[14], h[21]
    if c.CODERS[coder] != "huffman":
        raise SystemExit("pacdec runs the huffman coder only")
    bpf = [spf[i] // blocks[i] for i in range(3)]
    pk = []
    for p in range(npk):
        off = c.PKT * (1 + p)
        t, fl, nb, sf, so, n, aux = struct.unpack_from(c._PKT_FMT, raw, off)
        pk.append(dict(type=t, sync=fl & 1, sf=sf, so=so, n=n, aux=aux,
                       data=raw[off + c.PKT_HDR:off + c.PKT_HDR + nb]))
    q0 = next(q for q in range(start_packet, npk) if pk[q]["type"] == 2 and pk[q]["sync"])
    t = pk[q0]["aux"]
    end = next((q for q in range(t + 1, npk) if pk[q]["type"] == 1), npk)
    f0 = pk[q0]["sf"]
    f1 = min(pk[t]["sf"] + pk[t]["n"], f0 + max_frames)
    hlen, plen = c._parse_table_blob(pk[t]["data"])

    img = np.zeros(RAM, np.uint8)
    img[:len(code)] = np.frombuffer(code, np.uint8)
    w32 = img.view(np.uint32)

    def region(s, m):
        return REGION + (s * 8 + m) * REGION_STRIDE

    def hlut(s, prev):
        return HLUT + (s * 8 + prev) * (4 << HB)

    for s in range(3):
        for m, (bits, mags) in enumerate(c.MODES):
            r = region(s, m)
            if bits:
                T, k = c._tuple(bits), 2 * len(mags)

                def val(sym, m=m, T=T, k=k, sh=24 if T == 2 else 16):
                    v = 0
                    for i in range(T - 1, -1, -1):          # first code = most significant digit
                        v |= int(c.nib_of_code(m, sym % k)) << (4 * i)
                        sym //= k
                    return v << sh
                lut = fill_lut(plen[s, m, :c._nsym(m)], LB, val)
                w32[r // 4:r // 4 + len(lut)] = lut
            kind = "sil" if not bits else ("quad" if bits == 2 else "pair")
            w32[(r + 4096) // 4] = hlut(s, m)
            w32[(r + 4100) // 4] = syms[f"h_{kind}{blocks[s]}"]
        for p in range(8):
            lut = fill_lut(hlen[s, p], HB, lambda m, s=s: region(s, m))
            a = hlut(s, p)
            w32[a // 4:a // 4 + len(lut)] = lut

    stream = b"".join(pk[q]["data"] for q in range(q0, end))[:OUT[0] - SRC - 16] + b"\0" * 16
    img[SRC:SRC + len(stream)] = np.frombuffer(stream, np.uint8)
    so = pk[q0]["so"]
    prev = pk[q0]["n"]
    params = [f1 - f0, SRC + (so // 16) * 2, so % 16, PAN]
    for s in range(3):
        params += [OUT[s], hlut(s, (prev >> (3 * s)) & 7), bpf[s]]
    w32[PARAMS // 4:PARAMS // 4 + len(params)] = params
    return img, f0, f1, spf, bpf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pac")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--start-packet", type=int, default=0)
    a = ap.parse_args()
    max_frames = int(round(min(a.seconds, 30.0) / c.FRAME_S))
    with tempfile.TemporaryDirectory() as tmp:
        code, syms = build_code(tmp)
        img, f0, f1, spf, bpf = build_image(a.pac, code, syms, a.start_packet, max_frames)
        nfr = f1 - f0
        imgf = os.path.join(tmp, "image.bin")
        img.tofile(imgf)
        dumps = [(OUT[s], nfr * spf[s] // 2) for s in range(3)] + [(PAN, nfr)]
        cmd = [WREN7RUN, "--max-cycles", str(MCLK * 60)]
        for d, n in dumps:
            cmd += ["--dump", f"{d},{(n + 3) // 4 * 4}"]
        res = subprocess.run(cmd + [imgf], capture_output=True, text=True)
    out = res.stdout
    stop = [l for l in out.split("\n") if l.startswith("stop:") or l.startswith("cycles=")]
    if not stop or "deadbeef" not in stop[0].lower():
        print(out[:3000], res.stderr[:2000])
        raise SystemExit("ARM program did not reach its end")
    cycles = int(stop[1].split()[0].split("=")[1])
    # parse the hex dumps (after the register lines), in order
    words = []
    for l in out.split("\n"):
        p = l.split()
        if p and all(len(x) == 8 and all(ch in "0123456789abcdef" for ch in x) for x in p) and not l.startswith("r"):
            words += [int(x, 16) for x in p]
    words = np.array(words, np.uint32)
    ref = c.read_pac(a.pac, start_packet=a.start_packet)
    i, ok = 0, True
    for s in range(3):
        nb = nfr * spf[s] // 2
        nw = (nb + 3) // 4
        got = words[i:i + nw].view(np.uint8)[:nb]
        i += nw
        n = ref["nibs"][s][f0 * spf[s]:f1 * spf[s]]
        want = (n[0::2] | (n[1::2] << 4)).astype(np.uint8)
        if not np.array_equal(got, want):
            bad = int(np.argmax(got != want))
            print(f"voice {s}: MISMATCH at byte {bad} (frame {f0 + bad * 2 // spf[s]}): "
                  f"got {got[bad]:02x} want {want[bad]:02x}")
            ok = False
    nw = (nfr + 3) // 4
    if not np.array_equal(words[i:i + nw].view(np.uint8)[:nfr], ref["pan"][f0:f1]):
        print("pan: MISMATCH")
        ok = False
    sec = nfr * c.FRAME_S
    rate = cycles / sec
    print(stop[1])
    print(f"{os.path.basename(a.pac)}: frames {f0}-{f1} ({sec:.2f} s), output "
          f"{'bit-identical to read_pac' if ok else 'WRONG'}")
    print(f"ARM7DI: {cycles} MCLK = {rate / 1e6:.3f} M MCLK per second of audio = "
          f"{100 * rate / MCLK:.1f}% of the ARM per stream (x3 streams: {300 * rate / MCLK:.1f}%)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
