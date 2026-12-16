/* play_caique -- play PAC voices through the caique AICA sample model: ADPCM long-stream slots
 * (ring buffers kept topped up, as the ARM driver would), sends into MIXS buses, the PAC DSP
 * program, EFREG 0/1 captured every sample.
 *
 *   play_caique CONFIG
 * CONFIG lines:
 *   prog FILE                 128 x 4 MPRO words then 128 COEF (13-bit) values, int16 LE
 *   samples N                 44.1 kHz samples to run
 *   voice NIB OCT FNS BUS IMXL TL|TLFILE
 *                             NIB: packed nibbles (low first); TLFILE: one TL byte per 16 ms frame
 *   out FILE                  int16 LE stereo (EFREG 0, EFREG 1)
 */
#include "aica_model.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using caique::AicaModel;

static const uint32_t RING = 32768;      /* nibbles per voice ring */
static const uint32_t RING_BASE = 0x10000;

struct Voice {
    std::vector<uint8_t> nib;            /* one nibble per entry */
    int oct, fns, bus, imxl, tl;
    std::vector<uint8_t> tls;            /* per 16 ms frame, or empty */
    uint32_t sa;
    uint64_t written = 0;
    double step;
};

static std::vector<uint8_t> load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    std::vector<uint8_t> v;
    uint8_t b[65536];
    size_t n;
    while ((n = fread(b, 1, sizeof b, f)) > 0) v.insert(v.end(), b, b + n);
    fclose(f);
    return v;
}

static void top_up(AicaModel &m, Voice &v, uint64_t pos) {
    uint64_t want = pos + RING / 2;
    while (v.written < want) {
        uint64_t n = v.written;
        uint8_t x = n < v.nib.size() ? v.nib[n] : (n & 1 ? 8 : 0);  /* silence pattern after the end */
        uint32_t r = (uint32_t)(n % RING), a = v.sa + r / 2;
        if (r & 1) m.ram[a] = (uint8_t)((m.ram[a] & 0x0F) | (x << 4));
        else m.ram[a] = (uint8_t)((m.ram[a] & 0xF0) | x);
        v.written++;
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: play_caique CONFIG\n"); return 2; }
    FILE *cf = fopen(argv[1], "r");
    if (!cf) { perror(argv[1]); return 1; }
    std::vector<uint16_t> prog;
    uint64_t samples = 0;
    std::vector<Voice> voices;
    std::string out;
    char line[1024];
    while (fgets(line, sizeof line, cf)) {
        char a[512], b[512];
        int oct, fns, bus, imxl;
        if (sscanf(line, "prog %511s", a) == 1) {
            auto d = load(a);
            prog.resize(d.size() / 2);
            memcpy(prog.data(), d.data(), prog.size() * 2);
        } else if (sscanf(line, "samples %llu", (unsigned long long *)&samples) == 1) {
        } else if (sscanf(line, "voice %511s %d %d %d %d %511s", a, &oct, &fns, &bus, &imxl, b) == 6) {
            Voice v;
            auto packed = load(a);
            v.nib.resize(packed.size() * 2);
            for (size_t i = 0; i < packed.size(); i++) { v.nib[2 * i] = packed[i] & 15; v.nib[2 * i + 1] = packed[i] >> 4; }
            v.oct = oct; v.fns = fns; v.bus = bus; v.imxl = imxl;
            char *e;
            long tl = strtol(b, &e, 0);
            if (*e == 0) v.tl = (int)tl;
            else { v.tls = load(b); v.tl = v.tls.empty() ? 0 : v.tls[0]; }
            int so = oct >= 8 ? oct - 16 : oct;
            v.step = (so >= 0 ? (double)(1 << so) : 1.0 / (1 << -so)) * (1.0 + fns / 1024.0);
            voices.push_back(v);
        } else if (sscanf(line, "out %511s", a) == 1) out = a;
    }
    fclose(cf);
    if (prog.size() != 128 * 4 + 128 || !samples || voices.empty() || out.empty() || voices.size() > 16) {
        fprintf(stderr, "bad config\n");
        return 2;
    }

    AicaModel m;
    m.reset();
    m.write(0x2800, 0x000F);                          /* MVOL 15 */
    m.write(0x2804, (3u << 13) | (0x1E0000 >> 11));   /* DSP ring (unused) */
    for (int s = 0; s < 128; s++)
        for (int k = 0; k < 4; k++) m.write(0x3400 + 16 * s + 4 * k, prog[4 * s + k]);
    for (int s = 0; s < 128; s++) m.write(0x3000 + 4 * s, (uint16_t)((prog[512 + s] & 0x1FFF) << 3));

    for (size_t i = 0; i < voices.size(); i++) {
        Voice &v = voices[i];
        v.sa = RING_BASE + (uint32_t)i * (RING / 2);
        top_up(m, v, 0);
        int c = (int)i;
        auto W = [&](uint32_t o, uint32_t val) { m.write(0x80 * c + o, val); };
        W(0x04, v.sa & 0xFFFF);
        W(0x08, 0);                                    /* LSA */
        W(0x0C, RING);                                 /* LEA (exclusive) */
        W(0x10, 31);                                   /* AR 31, D1R 0, D2R 0 */
        W(0x14, (15 << 10) | 31);                      /* KRS 15, DL 0, RR 31 */
        W(0x18, ((v.oct & 15) << 11) | (v.fns & 0x3FF));
        W(0x1C, 0);
        W(0x20, (v.imxl << 4) | v.bus);
        W(0x24, 0);                                    /* no direct send */
        W(0x28, (v.tl << 8) | (1 << 5));               /* TL, VOFF 0, LPOFF 1 */
        for (int k = 0; k < 5; k++) W(0x2C + 4 * k, 0x1FF8);
        W(0x40, 0x1F1F); W(0x44, 0x1F1F);
        W(0x00, (1 << 14) | (1 << 9) | (3 << 7) | ((v.sa >> 16) & 0x7F));  /* KYONB, LPCTL, PCMS 3 */
    }
    m.write(0x0000, m.r(0x0000) | 0x8000);             /* KYONEX */

    FILE *of = fopen(out.c_str(), "wb");
    if (!of) { perror(out.c_str()); return 1; }
    std::vector<int16_t> buf;
    buf.reserve(2 * 4096);
    for (uint64_t n = 0; n < samples; n++) {
        if ((n & 255) == 0)
            for (auto &v : voices) top_up(m, v, (uint64_t)(n * v.step) + 64);
        uint64_t fr = (uint64_t)(n / (44100 * 0.016));
        for (size_t i = 0; i < voices.size(); i++) {
            Voice &v = voices[i];
            if (!v.tls.empty()) {
                int tl = v.tls[fr < v.tls.size() ? fr : v.tls.size() - 1];
                if (tl != v.tl) { v.tl = tl; m.write(0x80 * (int)i + 0x28, (tl << 8) | (1 << 5)); }
            }
        }
        m.step();
        buf.push_back((int16_t)m.EFREG[0]);
        buf.push_back((int16_t)m.EFREG[1]);
        if (buf.size() >= 2 * 4096) { fwrite(buf.data(), 2, buf.size(), of); buf.clear(); }
    }
    fwrite(buf.data(), 2, buf.size(), of);
    fclose(of);
    return 0;
}
