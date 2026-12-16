/*
 * PAC bitstream: entropy coding of the AICA codebook streams into 2 KiB packets.
 *
 * A frame (16 ms) holds, per stream s (0 mid, 1 side, 2 high), bpf[s] blocks; each
 * block = mode header + (block[s] codes of the mode's codebook unless silence), then
 * one pan byte. A code is sign * nm + index of the magnitude in the mode's list.
 *
 * Coder 0 (Huffman, ARM-friendly): codes are grouped into tuples (4 for 2-bit modes,
 * 2 for 3/4-bit modes) and Huffman-coded with canonical tables (max 12 bits) per
 * (stream, mode); headers are Huffman-coded per (stream, previous mode). The header
 * context resets at every packet, so any DATA packet decodes alone given its table.
 *
 * Coder 1 (adaptive binary range coder, LZMA-style, for the SH4): every code bit is
 * coded with an adaptive probability selected by (stream, mode, previous nibble of
 * the stream, bit-tree node); headers by (stream, previous mode). Models persist
 * across packets and reset at key packets (flags & 1), which are the seek points.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NS 3
#define NMODES 8
#define PKT 2048
#define PKT_HDR 16
#define PKT_CAP (PKT - PKT_HDR)
#define MAXLEN 12
#define MAXFR 0xFFFF

typedef struct {
    int32_t spf[NS];          /* samples per frame */
    int32_t block[NS];        /* samples per block */
    int32_t mode_bits[NMODES];
    int32_t mode_nm[NMODES];  /* number of magnitudes (0 = silence) */
    int32_t mode_mags[NMODES][8];
} Layout;

static inline int tuple_of(int bits) { return bits == 2 ? 4 : 2; }

static inline int code_of(const Layout *L, int m, uint8_t nib) {
    int nm = L->mode_nm[m], mag = nib & 7, j = 0;
    for (int i = 0; i < nm; i++) if (L->mode_mags[m][i] == mag) { j = i; break; }
    return ((nib >> 3) ? nm : 0) + j;
}
static inline uint8_t nib_of(const Layout *L, int m, int code) {
    int nm = L->mode_nm[m];
    return (uint8_t)((code >= nm ? 8 : 0) | L->mode_mags[m][code % nm]);
}

/* ------------------------------------------------------------------ bit I/O */
/* Bit p of the stream is bit 31 - (p & 31) of little-endian 32-bit word p >> 5: an
 * ARMv3 core reads the next 16 bits as the top half of an LDR at a halfword address
 * (the load rotates), MSB first. The writer's buffer must start zeroed. */
static inline int64_t bit_byte(int64_t p) { return (p >> 5) * 4 + ((31 - (p & 31)) >> 3); }
static inline int bit_shift(int64_t p) { return (int)((31 - (p & 31)) & 7); }
typedef struct { uint8_t *buf; int64_t cap; int64_t bitpos; } BitW;
static inline void bw_put(BitW *w, uint32_t v, int n) { /* MSB first */
    for (int i = n - 1; i >= 0; i--) {
        int64_t byte = bit_byte(w->bitpos);
        if (byte < w->cap) w->buf[byte] |= (uint8_t)(((v >> i) & 1) << bit_shift(w->bitpos));
        w->bitpos++;
    }
}
typedef struct { const uint8_t *buf; int64_t nbytes; int64_t bitpos; } BitR;
static inline uint32_t br_peek(const BitR *r, int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; i++) {
        int64_t p = r->bitpos + i, byte = bit_byte(p);
        int bit = byte < r->nbytes ? (r->buf[byte] >> bit_shift(p)) & 1 : 0;
        v = (v << 1) | (uint32_t)bit;
    }
    return v;
}

/* ------------------------------------------------------------ Huffman (coder 0) */
/* Table layout (lengths, 0 = unused):  hlen[s][prev][8], plen[s][m][256] */
static void canon(const uint8_t *len, int n, uint16_t *code) {
    int bl_count[MAXLEN + 1] = {0}, next[MAXLEN + 2];
    for (int i = 0; i < n; i++) bl_count[len[i]]++;
    bl_count[0] = 0;
    int c = 0;
    for (int b = 1; b <= MAXLEN; b++) { c = (c + bl_count[b - 1]) << 1; next[b] = c; }
    for (int i = 0; i < n; i++) if (len[i]) code[i] = (uint16_t)next[len[i]]++;
}

/* LUT: lut[peek 12 bits] = sym << 4 | len */
void huff_build_lut(const uint8_t *len, int n, uint16_t *lut) {
    uint16_t code[256];
    canon(len, n, code);
    for (int i = 0; i < (1 << MAXLEN); i++) lut[i] = 0;
    for (int s = 0; s < n; s++) {
        if (!len[s]) continue;
        int shift = MAXLEN - len[s];
        uint32_t base = (uint32_t)code[s] << shift;
        for (uint32_t k = 0; k < (1u << shift); k++) lut[base + k] = (uint16_t)((s << 4) | len[s]);
    }
}

typedef struct { uint16_t hcode[NS][NMODES][8]; uint16_t pcode[NS][NMODES][256]; } HuffCodes;

static void huff_codes(const uint8_t *hlen, const uint8_t *plen, HuffCodes *H) {
    for (int s = 0; s < NS; s++) for (int p = 0; p < NMODES; p++)
        canon(hlen + (s * NMODES + p) * 8, 8, H->hcode[s][p]);
    for (int s = 0; s < NS; s++) for (int m = 0; m < NMODES; m++)
        canon(plen + (s * NMODES + m) * 256, 256, H->pcode[s][m]);
}

/*
 * Encode frames [f0, f1) as one continuous bitstream that the caller cuts into
 * packets of `cap` payload bytes. The first frame starting in each packet is a sync
 * frame where decoding can start: sync_frame[k] / sync_bit[k] / sync_prev[k] (k =
 * packet within this stream) get its frame, bit offset and the header context there
 * (previous mode of each stream, 3 bits each), or -1 if no frame starts in packet k.
 * The header context runs on across packets. Returns total bits.
 */
int64_t huff_pack_stream(const Layout *L, const uint8_t *hlen, const uint8_t *plen,
                         const uint8_t *nib0, const uint8_t *nib1, const uint8_t *nib2,
                         const uint8_t *mod0, const uint8_t *mod1, const uint8_t *mod2,
                         const uint8_t *pan, int64_t f0, int64_t f1, int cap,
                         uint8_t *out, int64_t out_cap, int64_t *sync_frame, int32_t *sync_bit,
                         int32_t *sync_prev, int64_t max_packets) {
    const uint8_t *nib[NS] = {nib0, nib1, nib2}, *mod[NS] = {mod0, mod1, mod2};
    HuffCodes H; huff_codes(hlen, plen, &H);
    BitW w = {out, out_cap, 0};
    int prev[NS] = {0, 0, 0};
    int64_t pbits = (int64_t)cap * 8;
    for (int64_t k = 0; k < max_packets; k++) { sync_frame[k] = -1; sync_bit[k] = -1; }
    for (int64_t f = f0; f < f1; f++) {
        int64_t k = w.bitpos / pbits;
        if (k >= max_packets) return -1;
        if (sync_frame[k] < 0) {
            sync_frame[k] = f; sync_bit[k] = (int32_t)(w.bitpos - k * pbits);
            sync_prev[k] = prev[0] | prev[1] << 3 | prev[2] << 6;
        }
        for (int s = 0; s < NS; s++) {
            int bpf = L->spf[s] / L->block[s];
            for (int b = 0; b < bpf; b++) {
                int64_t bi = f * bpf + b;
                int m = mod[s][bi];
                bw_put(&w, H.hcode[s][prev[s]][m], hlen[(s * NMODES + prev[s]) * 8 + m]);
                prev[s] = m;
                int bits = L->mode_bits[m];
                if (!bits) continue;
                int T = tuple_of(bits), kk = 2 * L->mode_nm[m];
                const uint8_t *x = nib[s] + bi * L->block[s];
                for (int i = 0; i < L->block[s]; i += T) {
                    int sym = 0;
                    for (int t = 0; t < T; t++) sym = sym * kk + code_of(L, m, x[i + t]);
                    bw_put(&w, H.pcode[s][m][sym], plen[(s * NMODES + m) * 256 + sym]);
                }
            }
        }
        bw_put(&w, pan[f], 8);
    }
    return w.bitpos;
}

/*
 * Decode frames [f0, f1) from a continuous bitstream starting at start_bit, where
 * frame f0 is a sync frame with header context prev0 (as sync_prev).
 * hlut[s][prev] and plut[s][m] are 4096-entry LUTs. Returns bits consumed or -1.
 */
int64_t huff_unpack_stream(const Layout *L, const uint16_t *hlut, const uint16_t *plut,
                           const uint8_t *in, int64_t nbytes, int64_t start_bit,
                           int64_t f0, int64_t f1, int prev0,
                           uint8_t *nib0, uint8_t *nib1, uint8_t *nib2,
                           uint8_t *mod0, uint8_t *mod1, uint8_t *mod2, uint8_t *pan) {
    uint8_t *nib[NS] = {nib0, nib1, nib2}, *mod[NS] = {mod0, mod1, mod2};
    BitR r = {in, nbytes, start_bit};
    int prev[NS] = {prev0 & 7, (prev0 >> 3) & 7, (prev0 >> 6) & 7};
    for (int64_t f = f0; f < f1; f++) {
        for (int s = 0; s < NS; s++) {
            int bpf = L->spf[s] / L->block[s];
            for (int b = 0; b < bpf; b++) {
                int64_t bi = f * bpf + b;
                uint16_t e = hlut[(s * NMODES + prev[s]) * 4096 + br_peek(&r, MAXLEN)];
                if (!(e & 15)) return -1;
                r.bitpos += e & 15;
                int m = e >> 4;
                mod[s][bi] = (uint8_t)m; prev[s] = m;
                uint8_t *x = nib[s] + bi * L->block[s];
                int bits = L->mode_bits[m];
                if (!bits) { for (int i = 0; i < L->block[s]; i++) x[i] = (i & 1) ? 8 : 0; continue; }
                int T = tuple_of(bits), k = 2 * L->mode_nm[m];
                const uint16_t *lut = plut + (size_t)(s * NMODES + m) * 4096;
                for (int i = 0; i < L->block[s]; i += T) {
                    uint16_t pe = lut[br_peek(&r, MAXLEN)];
                    if (!(pe & 15)) return -1;
                    r.bitpos += pe & 15;
                    int sym = pe >> 4;
                    for (int t = T - 1; t >= 0; t--) { x[i + t] = nib_of(L, m, sym % k); sym /= k; }
                }
            }
        }
        pan[f] = (uint8_t)br_peek(&r, 8); r.bitpos += 8;
    }
    return r.bitpos - start_bit;
}

/* ---------------------------------------------- adaptive range coder (coder 1) */
#define PB 11
#define PMOVE 5
#define TOP (1u << 24)

typedef struct {
    uint16_t hdr[NS][NMODES][8];          /* bit tree over 3-bit mode */
    uint16_t pay[NS][NMODES][16][16];     /* [prev nibble][tree node] */
    uint8_t prevnib[NS];
    uint8_t prevmode[NS];
} Models;

static void models_reset(Models *M) {
    uint16_t *p = &M->hdr[0][0][0];
    for (size_t i = 0; i < sizeof M->hdr / 2; i++) p[i] = 1 << (PB - 1);
    p = &M->pay[0][0][0][0];
    for (size_t i = 0; i < sizeof M->pay / 2; i++) p[i] = 1 << (PB - 1);
    memset(M->prevnib, 0, sizeof M->prevnib);
    memset(M->prevmode, 0, sizeof M->prevmode);
}

typedef struct { uint64_t low; uint32_t range; uint8_t cache; int64_t csize; uint8_t *out; int pos; } RcE;
static inline void rce_shift(RcE *e) {
    if ((uint32_t)e->low < 0xFF000000u || (e->low >> 32) != 0) {
        uint8_t t = e->cache;
        do { e->out[e->pos++] = (uint8_t)(t + (uint8_t)(e->low >> 32)); t = 0xFF; } while (--e->csize != 0);
        e->cache = (uint8_t)(e->low >> 24);
    }
    e->csize++;
    e->low = (uint32_t)e->low << 8;
}
static inline void rce_bit(RcE *e, uint16_t *p, int bit) {
    uint32_t bound = (e->range >> PB) * *p;
    if (!bit) { e->range = bound; *p += ((1 << PB) - *p) >> PMOVE; }
    else { e->low += bound; e->range -= bound; *p -= *p >> PMOVE; }
    while (e->range < TOP) { e->range <<= 8; rce_shift(e); }
}
static inline void rce_direct(RcE *e, uint32_t v, int n) {
    for (int i = n - 1; i >= 0; i--) {
        e->range >>= 1;
        if ((v >> i) & 1) e->low += e->range;
        while (e->range < TOP) { e->range <<= 8; rce_shift(e); }
    }
}
static inline int rce_size_if_flushed(const RcE *e) { return e->pos + (int)e->csize + 4; }

typedef struct { uint32_t range, code; const uint8_t *in; int pos, n; } RcD;
static inline uint8_t rcd_byte(RcD *d) { return d->pos < d->n ? d->in[d->pos++] : 0; }
static inline int rcd_bit(RcD *d, uint16_t *p) {
    uint32_t bound = (d->range >> PB) * *p; int bit;
    if (d->code < bound) { d->range = bound; *p += ((1 << PB) - *p) >> PMOVE; bit = 0; }
    else { d->code -= bound; d->range -= bound; *p -= *p >> PMOVE; bit = 1; }
    while (d->range < TOP) { d->range <<= 8; d->code = (d->code << 8) | rcd_byte(d); }
    return bit;
}
static inline uint32_t rcd_direct(RcD *d, int n) {
    uint32_t v = 0;
    for (int i = 0; i < n; i++) {
        d->range >>= 1;
        uint32_t b = d->code >= d->range;
        if (b) d->code -= d->range;
        v = (v << 1) | b;
        while (d->range < TOP) { d->range <<= 8; d->code = (d->code << 8) | rcd_byte(d); }
    }
    return v;
}

static inline int code_bits(const Layout *L, int m) { /* sign + index bits */
    int nm = L->mode_nm[m], b = 0;
    while ((1 << b) < nm) b++;
    return 1 + b;
}

static void rc_frame_enc(const Layout *L, Models *M, RcE *e, const uint8_t *const nib[NS],
                         const uint8_t *const mod[NS], const uint8_t *pan, int64_t f) {
    for (int s = 0; s < NS; s++) {
        int bpf = L->spf[s] / L->block[s];
        for (int b = 0; b < bpf; b++) {
            int64_t bi = f * bpf + b;
            int m = mod[s][bi];
            uint16_t *ht = M->hdr[s][M->prevmode[s]];
            for (int i = 2, node = 1; i >= 0; i--) { int bit = (m >> i) & 1; rce_bit(e, &ht[node], bit); node = node * 2 + bit; }
            M->prevmode[s] = (uint8_t)m;
            const uint8_t *x = nib[s] + bi * L->block[s];
            if (!L->mode_bits[m]) { M->prevnib[s] = x[L->block[s] - 1]; continue; }
            int nb = code_bits(L, m);
            for (int i = 0; i < L->block[s]; i++) {
                int code = code_of(L, m, x[i]);
                /* bit tree: sign first, then index bits MSB first */
                int sym = ((code >= L->mode_nm[m]) << (nb - 1)) | (code % L->mode_nm[m]);
                uint16_t *t = M->pay[s][m][M->prevnib[s]];
                for (int k = nb - 1, node = 1; k >= 0; k--) { int bit = (sym >> k) & 1; rce_bit(e, &t[node], bit); node = node * 2 + bit; }
                M->prevnib[s] = x[i];
            }
        }
    }
    rce_direct(e, pan[f], 8);
}

/*
 * Encode frames [f0, f1) as one self-contained range-coded stream (models reset at
 * its start: a key point). Returns bytes written to out (incl. flush).
 */
int64_t rc_pack_stream(const Layout *L, const uint8_t *nib0, const uint8_t *nib1, const uint8_t *nib2,
                       const uint8_t *mod0, const uint8_t *mod1, const uint8_t *mod2,
                       const uint8_t *pan, int64_t f0, int64_t f1, uint8_t *out) {
    const uint8_t *nib[NS] = {nib0, nib1, nib2}, *mod[NS] = {mod0, mod1, mod2};
    Models *M = malloc(sizeof *M);
    models_reset(M);
    RcE e = {0, 0xFFFFFFFFu, 0, 1, out, 0};
    for (int64_t f = f0; f < f1; f++) rc_frame_enc(L, M, &e, nib, mod, pan, f);
    for (int i = 0; i < 5; i++) rce_shift(&e);
    free(M);
    return e.pos;
}

/* Decode frames [f0, f1) from one range-coded stream (starts at a key point). */
int64_t rc_unpack_stream(const Layout *L, const uint8_t *in, int64_t nbytes, int64_t f0, int64_t f1,
                         uint8_t *nib0, uint8_t *nib1, uint8_t *nib2,
                         uint8_t *mod0, uint8_t *mod1, uint8_t *mod2, uint8_t *pan) {
    uint8_t *nib[NS] = {nib0, nib1, nib2}, *mod[NS] = {mod0, mod1, mod2};
    Models *M = malloc(sizeof *M);
    models_reset(M);
    RcD d = {0xFFFFFFFFu, 0, in, 0, (int)nbytes};
    for (int i = 0; i < 5; i++) d.code = (d.code << 8) | rcd_byte(&d);
    for (int64_t f = f0; f < f1; f++) {
        for (int s = 0; s < NS; s++) {
            int bpf = L->spf[s] / L->block[s];
            for (int b = 0; b < bpf; b++) {
                int64_t bi = f * bpf + b;
                uint16_t *ht = M->hdr[s][M->prevmode[s]];
                int node = 1;
                for (int i = 0; i < 3; i++) node = node * 2 + rcd_bit(&d, &ht[node]);
                int m = node - 8;
                mod[s][bi] = (uint8_t)m; M->prevmode[s] = (uint8_t)m;
                uint8_t *x = nib[s] + bi * L->block[s];
                if (!L->mode_bits[m]) {
                    for (int i = 0; i < L->block[s]; i++) x[i] = (i & 1) ? 8 : 0;
                    M->prevnib[s] = x[L->block[s] - 1];
                    continue;
                }
                int nb = code_bits(L, m), nm = L->mode_nm[m];
                for (int i = 0; i < L->block[s]; i++) {
                    uint16_t *t = M->pay[s][m][M->prevnib[s]];
                    int nd = 1;
                    for (int k = 0; k < nb; k++) nd = nd * 2 + rcd_bit(&d, &t[nd]);
                    int sym = nd - (1 << nb);
                    int sign = sym >> (nb - 1), idx = sym & ((1 << (nb - 1)) - 1);
                    x[i] = nib_of(L, m, sign * nm + idx);
                    M->prevnib[s] = x[i];
                }
            }
        }
        pan[f] = (uint8_t)rcd_direct(&d, 8);
    }
    free(M);
    return d.pos;
}
