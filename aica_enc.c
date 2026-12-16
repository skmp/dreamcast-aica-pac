/*
 * AICA ADPCM block codec core: trellis (M-algorithm) encoder over per-block
 * codebook modes, and a bit-exact AICA ADPCM decoder.
 *
 * ADPCM model is bit-exact to fpgadc/caique-rtl model/sample-model decode_adpcm():
 *   delta = (q>>3) + (m&1 ? q>>2) + (m&2 ? q>>1) + (m&4 ? q), capped at 0x7FFF
 *   pred  = clamp(pred +/- delta, -32768, 32767)
 *   q     = clamp((q * QM[m]) >> 8, 127, 24576), initial q = 127, pred = 0
 *
 * Built and loaded by dreamcast_aica_codec_sim.py through ctypes.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SMIN 127
#define SMAX 24576
#define KMAX 64

static const int QM[8] = {230, 230, 230, 230, 307, 409, 512, 614};

static inline int adpcm_delta(int q, int m) {
    int d = (q >> 3) + ((m & 1) ? (q >> 2) : 0) + ((m & 2) ? (q >> 1) : 0) + ((m & 4) ? q : 0);
    return d > 0x7FFF ? 0x7FFF : d;
}

static inline int adpcm_step(int q, int m) {
    q = (q * QM[m]) >> 8;
    return q < SMIN ? SMIN : (q > SMAX ? SMAX : q);
}

static inline int clamp16(int v) { return v < -32768 ? -32768 : (v > 32767 ? 32767 : v); }

typedef struct { double err; int pred, step; } State;

/* Insert a candidate into the K-best list L (sorted by err), merging equal decoder states. */
static inline void insert(State *L, int16_t *par, uint8_t *nib, int *nn, int K,
                          double e, int p, int st, int parent, uint8_t nb) {
    for (int i = 0; i < *nn; i++) {
        if (L[i].pred == p && L[i].step == st) {
            if (e >= L[i].err) return;
            memmove(&L[i], &L[i + 1], (size_t)(*nn - i - 1) * sizeof(State));
            memmove(&par[i], &par[i + 1], (size_t)(*nn - i - 1) * sizeof(int16_t));
            memmove(&nib[i], &nib[i + 1], (size_t)(*nn - i - 1));
            (*nn)--;
            break;
        }
    }
    if (*nn == K && e >= L[K - 1].err) return;
    int pos = *nn < K ? *nn : K - 1;
    while (pos > 0 && L[pos - 1].err > e) {
        L[pos] = L[pos - 1]; par[pos] = par[pos - 1]; nib[pos] = nib[pos - 1];
        pos--;
    }
    L[pos].err = e; L[pos].pred = p; L[pos].step = st;
    par[pos] = (int16_t)parent; nib[pos] = nb;
    if (*nn < K) (*nn)++;
}

/* Encode one block in one codebook (mask of allowed magnitudes; 0 = silence pattern). */
static double encode_block(const int16_t *x, int n, int pred0, int step0, unsigned mask, int K,
                           uint8_t *out, int *pred_end, int *step_end,
                           int16_t *hpar, uint8_t *hnib) {
    if (mask == 0) { /* silence: ARM emits 0x0,0x8,0x0,... */
        double err = 0; int p = pred0, q = step0;
        for (int t = 0; t < n; t++) {
            uint8_t nb = (t & 1) ? 8 : 0;
            int d = adpcm_delta(q, 0);
            p = clamp16(nb ? p - d : p + d);
            double e = (double)(x[t] - p); err += e * e;
            q = adpcm_step(q, 0);
            out[t] = nb;
        }
        *pred_end = p; *step_end = q;
        return err;
    }
    int mags[8], nm = 0;
    for (int m = 0; m < 8; m++) if (mask & (1u << m)) mags[nm++] = m;

    State a[KMAX], b[KMAX];
    State *cur = a, *nxt = b;
    int nc = 1;
    cur[0].err = 0; cur[0].pred = pred0; cur[0].step = step0;
    for (int t = 0; t < n; t++) {
        int nn = 0, s = x[t];
        int16_t *par = hpar + (size_t)t * KMAX;
        uint8_t *nb = hnib + (size_t)t * KMAX;
        for (int k = 0; k < nc; k++) {
            int q = cur[k].step, p0 = cur[k].pred;
            for (int j = 0; j < nm; j++) {
                int m = mags[j], d = adpcm_delta(q, m), st = adpcm_step(q, m);
                for (int sg = 0; sg < 2; sg++) {
                    int p = clamp16(sg ? p0 - d : p0 + d);
                    double e = cur[k].err + (double)(s - p) * (double)(s - p);
                    insert(nxt, par, nb, &nn, K, e, p, st, k, (uint8_t)((sg << 3) | m));
                }
            }
        }
        State *tmp = cur; cur = nxt; nxt = tmp; nc = nn;
    }
    /* backtrack from the best end state */
    int k = 0;
    for (int t = n - 1; t >= 0; t--) {
        out[t] = hnib[(size_t)t * KMAX + k];
        k = hpar[(size_t)t * KMAX + k];
    }
    *pred_end = cur[0].pred; *step_end = cur[0].step;
    return cur[0].err;
}

/*
 * Encode a whole stream in blocks. Modes must be sorted by bits ascending.
 * budget[b] = allowed squared-error sum for block b, or NULL (use the last mode only).
 * Each block takes the cheapest bit width where some mode fits the budget (lowest error
 * among that width's modes); if none fits, the lowest-error mode overall.
 * Returns total packed bits (header_bits per block + payload).
 */
int64_t encode_stream(const int16_t *x, int64_t n, int block, const double *budget, int K,
                      int nmodes, const int *mode_bits, const unsigned *mode_mask, int header_bits,
                      uint8_t *out_nib, uint8_t *out_mode) {
    if (K < 1) K = 1;
    if (K > KMAX) K = KMAX;
    int16_t *hpar = malloc((size_t)block * KMAX * sizeof(int16_t));
    uint8_t *hnib = malloc((size_t)block * KMAX);
    uint8_t *cand = malloc((size_t)block), *best = malloc((size_t)block);
    int pred = 0, step = SMIN;
    int64_t total = 0;
    int64_t nblocks = (n + block - 1) / block;
    for (int64_t bi = 0; bi < nblocks; bi++) {
        int64_t s0 = bi * block;
        int len = (int)((n - s0) < block ? (n - s0) : block);
        int best_mode = -1, best_p = 0, best_q = 0;
        double best_err = 0;
        if (!budget) {
            int pe, qe;
            best_err = encode_block(x + s0, len, pred, step, mode_mask[nmodes - 1], K, best, &pe, &qe, hpar, hnib);
            best_mode = nmodes - 1; best_p = pe; best_q = qe;
        } else {
            double lim = budget[bi];
            int fb_mode = -1, fb_p = 0, fb_q = 0; double fb_err = 0;
            uint8_t *fb = malloc((size_t)len);
            int i = 0;
            while (i < nmodes) {
                int bits = mode_bits[i], grp_mode = -1, gp = 0, gq = 0;
                double grp_err = 0;
                for (; i < nmodes && mode_bits[i] == bits; i++) {
                    int pe, qe;
                    double e = encode_block(x + s0, len, pred, step, mode_mask[i], K, cand, &pe, &qe, hpar, hnib);
                    if (grp_mode < 0 || e < grp_err) {
                        grp_mode = i; grp_err = e; gp = pe; gq = qe;
                        memcpy(best, cand, (size_t)len);
                    }
                }
                if (fb_mode < 0 || grp_err < fb_err) {
                    fb_mode = grp_mode; fb_err = grp_err; fb_p = gp; fb_q = gq;
                    memcpy(fb, best, (size_t)len);
                }
                if (grp_err <= lim) { best_mode = grp_mode; best_err = grp_err; best_p = gp; best_q = gq; break; }
            }
            if (best_mode < 0) {
                best_mode = fb_mode; best_err = fb_err; best_p = fb_p; best_q = fb_q;
                memcpy(best, fb, (size_t)len);
            }
            free(fb);
        }
        (void)best_err;
        memcpy(out_nib + s0, best, (size_t)len);
        out_mode[bi] = (uint8_t)best_mode;
        total += header_bits + (int64_t)mode_bits[best_mode] * len;
        pred = best_p; step = best_q;
    }
    free(hpar); free(hnib); free(cand); free(best);
    return total;
}

/* Bit-exact AICA ADPCM decode of one channel (nibbles in play order). */
void decode_stream(const uint8_t *nib, int64_t n, int16_t *out) {
    int p = 0, q = SMIN;
    for (int64_t i = 0; i < n; i++) {
        int m = nib[i] & 7, d = adpcm_delta(q, m);
        p = clamp16((nib[i] & 8) ? p - d : p + d);
        out[i] = (int16_t)p;
        q = adpcm_step(q, m);
    }
}
