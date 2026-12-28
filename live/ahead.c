/* The look ahead of live/plan.py in plain C: the same numbers as live/model.py (tell, Arm, Foresight.own, worth), about ten times faster. live/ahead.py compiles, feeds and checks it.
   One call plays all candidates with one member of the world model. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

typedef void (*gemm64)(int, int, int, int64_t, int64_t, int64_t, float, const float *, int64_t, const float *, int64_t, float, float *, int64_t);
typedef void (*gemm32)(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
static void *BLAS = 0; static int WIDE = 0;
void set_blas(void *f, int wide) { BLAS = f; WIDE = wide; }
static void times(int n, int a, int b, const float *x, const float *w, float *y) {          /* y (n x b) = x (n x a) w (a x b) */
#ifdef __APPLE__
    if (!BLAS) { cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, b, a, 1.f, x, a, w, b, 0.f, y, b); return; }
#endif
    if (BLAS && WIDE) { ((gemm64)BLAS)(101, 111, 111, n, b, a, 1.f, x, a, w, b, 0.f, y, b); return; }
    if (BLAS) { ((gemm32)BLAS)(101, 111, 111, n, b, a, 1.f, x, a, w, b, 0.f, y, b); return; }
    memset(y, 0, sizeof(float) * n * b);
    for (int i = 0; i < n; i++) for (int k = 0; k < a; k++) { float v = x[i * a + k]; const float *q = w + k * b; float *p = y + i * b; for (int j = 0; j < b; j++) p[j] += v * q[j]; }
}

static inline float ex(float x) {          /* e^x, good to 1e-7 */
    x = x < -87.f ? -87.f : x > 88.f ? 88.f : x; float t = x * 1.4426950408889634f, n = floorf(t + .5f), r = x - n * .693359375f + n * 2.12194440e-4f;
    float p = 1.9875691500e-4f; p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f; p = p * r + 4.1665795894e-2f; p = p * r + 1.6666665459e-1f; p = p * r + 5.0000001201e-1f; p = p * r * r + r + 1.f;
    union { int32_t i; float f; } u; u.i = ((int32_t)n + 127) << 23; return p * u.f;
}
static inline float sig(float x) { return 1.f / (1.f + ex(-x)); }
static inline float cl(float x, float a, float b) { return x < a ? a : x > b ? b : x; }

typedef struct { int deep; int dim[6]; const float *w[6], *b[6], *g[6], *c[6]; } Net;          /* linear, norm, silu, ..., linear */
static void run(const Net *N, const float *x, int n, float *a, float *b, float *y) {
    const float *in = x;
    for (int l = 0; l < N->deep; l++) {
        int A = N->dim[l], B = N->dim[l + 1]; float *out = l == N->deep - 1 ? y : (l & 1) ? b : a; times(n, A, B, in, N->w[l], out); const float *q = N->b[l];
        if (l == N->deep - 1) { for (int i = 0; i < n; i++) for (int j = 0; j < B; j++) out[i * B + j] += q[j]; return; }
        const float *g = N->g[l], *c = N->c[l];
        for (int i = 0; i < n; i++) {
            float *p = out + i * B, m = 0, v = 0; for (int j = 0; j < B; j++) { p[j] += q[j]; m += p[j]; } m /= B; for (int j = 0; j < B; j++) { float d = p[j] - m; v += d * d; } v = 1.f / sqrtf(v / B + 1e-5f);
            for (int j = 0; j < B; j++) { float z = (p[j] - m) * v * g[j] + c[j]; p[j] = z / (1.f + ex(-z)); }
        }
        in = out;
    }
}

/* one state: columns as in live/model.py */
enum { M_ = 0, TOLD = 6, EST = 12, SD = 30, AGE = 36, YAW = 42, HALF = 48, BR = 51, BH = 54, SQ = 57, TZ = 60, CLING = 61, STUCK = 64, LAST = 65, REFUSED = 71, SPEED = 72, NS = 73, NO = 84, NW = 75 };
enum { DM = 0, DM_S = 6, TOLD_ = 12, MOVE = 18, MOVE_S = 36, SD_ = 54, SEEN = 60, YAW_ = 66, CLING_ = 72, STUCK_ = 75, REFUSED_ = 76, REWARD = 77, END = 78, WIN = 79, NY = 80 };

typedef struct { int n; int which[12]; float pos[12][3], rot[12][9], axis[12][3], at[12][3]; int pads; int moves[8]; float corners[8][8][3], extra[8]; float lo, hi, fix[3], pan[2], jlo[5], jhi[5], vstep, bound, bonus, cm, gamma; } Geo;
typedef struct { float x[3], R[9], low; } Hand;

static void mv(const float *R, const float *v, float *o) { for (int i = 0; i < 3; i++) o[i] = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2]; }
static void mm(const float *A, const float *B, float *C) { float T[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) T[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]; memcpy(C, T, sizeof T); }

static void arm(const Geo *G, const float *m, Hand *h) {
    float x[3] = {0, 0, 0}, R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, t[3], q[6]; for (int i = 0; i < 5; i++) q[i] = m[i]; q[5] = G->lo + m[5] * (G->hi - G->lo);
    for (int i = 0; i < G->n; i++) {
        if (i == G->n - 1) { memcpy(h->x, x, sizeof x); memcpy(h->R, R, sizeof R); }
        mv(R, G->pos[i], t); for (int j = 0; j < 3; j++) x[j] += t[j]; mm(R, G->rot[i], R); int w = G->which[i];
        if (w >= 0) {
            float a = q[w], c = cosf(a), s = sinf(a), C = 1 - c, u = G->axis[i][0], v = G->axis[i][1], z = G->axis[i][2]; float Q[9] = {c + u * u * C, u * v * C - z * s, u * z * C + v * s, v * u * C + z * s, c + v * v * C, v * z * C - u * s, z * u * C - v * s, z * v * C + u * s, c + z * z * C};
            mv(R, G->at[i], t); for (int j = 0; j < 3; j++) x[j] += t[j]; mm(R, Q, R); mv(R, G->at[i], t); for (int j = 0; j < 3; j++) x[j] -= t[j];
        }
    }
    float low = 1e9f; for (int k = 0; k < G->pads; k++) { const float *X = G->moves[k] ? x : h->x, *Q = G->moves[k] ? R : h->R; float b = 1e9f; for (int j = 0; j < 8; j++) { const float *c = G->corners[k][j]; float z = Q[6] * c[0] + Q[7] * c[1] + Q[8] * c[2]; if (z < b) b = z; } b += X[2] - G->extra[k]; if (b < low) low = b; } h->low = low;
}

static void tell(const Geo *G, const float *S, int T, const Hand *H, float *o) {
    const float *m = S + M_, *t = S + TOLD, *x = H->x, *R = H->R; float tz = S[TZ], hT = S[HALF + T], g[3], V[6][3], z[6], near[3], sd[6], age[6]; for (int j = 0; j < 3; j++) g[j] = x[j] + R[3 * j] * (G->fix[0] + hT) + R[3 * j + 2] * G->fix[2];
    for (int k = 0; k < 6; k++) { const float *e = S + EST + 3 * k; float d[3] = {e[0] - g[0], e[1] - g[1], e[2] + (k > 2 ? S[BH + k - 3] : 0) - g[2]}; for (int j = 0; j < 3; j++) V[k][j] = cl((d[0] * R[j] + d[1] * R[3 + j] + d[2] * R[6 + j]) / .1f, -4, 4); z[k] = (e[2] - tz) / .05f; sd[k] = S[SD + k] / .01f; age[k] = (S[AGE + k] > 25 ? 25 : S[AGE + k]) / 10; }
    for (int k = 0; k < 3; k++) near[k] = hypotf(S[EST + 3 * k] - S[EST + 9 + 3 * k], S[EST + 3 * k + 1] - S[EST + 10 + 3 * k]);
    float hy = atan2f(R[3], R[0]), w = 4 * (S[YAW + T] - hy), az = m[0], c = cosf(az), s = sinf(az), held = S[CLING + T], hx = g[0] - G->pan[0], hh = g[1] - G->pan[1]; int n = 0;
    for (int j = 0; j < 5; j++) o[n++] = m[j] - (G->jlo[j] + G->jhi[j]) / 2;
    for (int j = 0; j < 5; j++) o[n++] = 8 * (t[j] - m[j]);
    o[n++] = m[5]; o[n++] = t[5]; o[n++] = 5 * (t[5] - m[5]); o[n++] = S[STUCK]; o[n++] = held; o[n++] = S[CLING] + S[CLING + 1] + S[CLING + 2] - held; o[n++] = (g[2] - tz) / .1f; o[n++] = (H->low - tz) / .05f; o[n++] = R[6]; o[n++] = R[7]; o[n++] = R[8]; o[n++] = 4 * (hx * c - hh * s); o[n++] = 4 * (hx * s + hh * c); for (int j = 0; j < 6; j++) o[n++] = S[LAST + j]; o[n++] = S[REFUSED]; o[n++] = S[SPEED];
#define CUBE(i) do { int i_ = (i); for (int j = 0; j < 3; j++) o[n++] = V[i_][j]; o[n++] = cl(z[i_] - S[HALF + i_] / .05f, -1, 4); o[n++] = S[HALF + i_] / .02f - 1; o[n++] = sd[i_]; o[n++] = age[i_]; } while (0)
#define BOX(i) do { int i_ = (i); for (int j = 0; j < 3; j++) o[n++] = V[3 + i_][j]; o[n++] = cl(z[3 + i_], -1, 4); o[n++] = S[BR + i_] / .05f - 1; o[n++] = S[BH + i_] / .05f - 1; o[n++] = sd[3 + i_]; o[n++] = age[3 + i_]; o[n++] = S[SQ + i_]; } while (0)
    CUBE(T); o[n++] = cosf(w); o[n++] = sinf(w); BOX(T); o[n++] = near[T] / .1f; for (int k = 1; k < 3; k++) { int u = (T + k) % 3; CUBE(u); BOX(u); o[n++] = near[u] < S[BR + u]; }
}

static void put(const Geo *G, const float *S, const float *a, const float *w, int T, const float *z, const float *u, Hand *h, float *N) {
    float v = G->vstep * (1 + S[SPEED]); memcpy(N, S, sizeof(float) * NS);
    for (int j = 0; j < 5; j++) N[TOLD + j] = cl(S[TOLD + j] + a[j] * v, G->jlo[j], G->jhi[j]) + G->vstep * w[TOLD_ + j];
    N[TOLD + 5] = cl(S[TOLD + 5] + a[5] * .4f, 0, .95f) + G->vstep * w[TOLD_ + 5];
    for (int j = 0; j < 6; j++) N[M_ + j] = S[M_ + j] + G->vstep * (w[DM + j] + z[j] * ex(cl(w[DM_S + j], -6, 1)));
    N[M_ + 5] = cl(N[M_ + 5], 0, 1); Hand h1; arm(G, N, &h1);
    int best = 0; float top = -1e9f; for (int c = 0; c < 3; c++) { float q = w[CLING_ + (c - T + 3) % 3]; if (q > top) { top = q; best = c; } } int on = sig(top) > u[6];
    for (int k = 0; k < 6; k++) {
        int r = (k % 3 - T + 3) % 3 + (k > 2 ? 3 : 0); const float *e = S + EST + 3 * k; float d[3], q[3], E[3] = {e[0], e[1], e[2]};
        if (k < 3 && S[CLING + k] > 0) { float p[3] = {e[0] - h->x[0], e[1] - h->x[1], e[2] - h->x[2]}, b[3]; for (int j = 0; j < 3; j++) b[j] = h->R[j] * p[0] + h->R[3 + j] * p[1] + h->R[6 + j] * p[2]; mv(h1.R, b, q); for (int j = 0; j < 3; j++) E[j] = h1.x[j] + q[j]; }
        for (int j = 0; j < 3; j++) d[j] = G->cm * (w[MOVE + 3 * r + j] + z[6 + 3 * k + j] * ex(cl(w[MOVE_S + 3 * r + j], -6, 1.5f)));
        mv(h->R, d, q); for (int j = 0; j < 3; j++) N[EST + 3 * k + j] = E[j] + q[j];
        N[SD + k] = cl(S[SD + k] * ex(cl(w[SD_ + r], -3, 3)), .0012f, .3f); N[AGE + k] = sig(w[SEEN + r]) > u[k] ? 0 : S[AGE + k] + 1; N[YAW + k] = S[YAW + k] + w[YAW_ + r] * .3f;
    }
    for (int c = 0; c < 3; c++) N[CLING + c] = c == best && on; N[STUCK] = sig(w[STUCK_]) > u[6]; for (int j = 0; j < 6; j++) N[LAST + j] = a[j]; N[REFUSED] = cl(w[REFUSED_], 0, 1); *h = h1;
}

/* S0: the state now (73); n candidates, each with `luck` courses of luck; eps (H,n,6), own (H,n), T (n); z (H,luck,24), u (H,luck,7); -> total (luck,n), first (n,6), path (H,luck,n,73) or null */
int play(const Geo *G, const Net *hand, const float *om, const float *os, const Net *model, const float *m, const float *s, const Net *value, float vm, float vs, const float *S0, int n, int luck, int H, const float *eps, const float *own, const int *T, const float *z, const float *u, float *total, float *first, float *path) {
    int N = n * luck, w = 0; for (int l = 0; l < 6; l++) { if (l <= hand->deep && hand->dim[l] > w) w = hand->dim[l]; if (l <= model->deep && model->dim[l] > w) w = model->dim[l]; }
    float *B = malloc(sizeof(float) * (size_t)N * (2 * NS + NO + 90 + 6 + NY + 1 + 2 * w)); if (!B) return 1; Hand *h = malloc(sizeof(Hand) * N), h0; float *S = B, *S1 = S + N * NS, *O = S1 + N * NS, *X = O + N * NO, *A = X + N * 90, *Y = A + N * 6, *al = Y + N * NY, *b1 = al + N, *b2 = b1 + N * w; arm(G, S0, &h0); float disc = 1;
    for (int r = 0; r < N; r++) { memcpy(S + r * NS, S0, sizeof(float) * NS); h[r] = h0; al[r] = 1; total[r] = 0; }
    for (int k = 0; k <= H; k++) {
        for (int r = 0; r < N; r++) { tell(G, S + r * NS, T[r % n], h + r, O + r * NO); }
        if (k == H) break;
        for (int r = 0; r < N; r++) for (int j = 0; j < NO; j++) X[r * NO + j] = cl((O[r * NO + j] - om[j]) / os[j], -8, 8);
        run(hand, X, N, b1, b2, A);
        for (int r = 0; r < N; r++) { int i = r % n; for (int j = 0; j < 6; j++) { float v = G->bound * tanhf(A[r * 6 + j] / G->bound) * own[k * n + i] + eps[(k * n + i) * 6 + j]; A[r * 6 + j] = cl(v, -1, 1); } if (!k && r < n) memcpy(first + 6 * i, A + r * 6, sizeof(float) * 6); }
        for (int r = 0; r < N; r++) { float *x = X + r * 90; for (int j = 0; j < 90; j++) x[j] = cl(((j < NO ? O[r * NO + j] : A[r * 6 + j - NO]) - m[j]) / s[j], -8, 8); }
        run(model, X, N, b1, b2, Y);
        for (int r = 0; r < N; r++) { float *y = Y + r * NY; int l = r / n; total[r] += disc * al[r] * (y[REWARD] + G->bonus * sig(y[WIN])); al[r] *= 1 - sig(y[END]); put(G, S + r * NS, A + r * 6, y, T[r % n], z + (k * luck + l) * 24, u + (k * luck + l) * 7, h + r, S1 + r * NS); }
        float *t = S; S = S1; S1 = t; disc *= G->gamma; if (path) memcpy(path + (size_t)k * N * NS, S, sizeof(float) * N * NS);
    }
    for (int r = 0; r < N; r++) for (int j = 0; j < NO; j++) X[r * NO + j] = cl((O[r * NO + j] - m[j]) / s[j], -8, 8);
    run(value, X, N, b1, b2, Y); for (int r = 0; r < N; r++) total[r] += disc * al[r] * (Y[r] * vs + vm); free(B); free(h); return 0;
}

void tells(const Geo *G, const float *S, const int *T, int n, float *o) { Hand h; for (int r = 0; r < n; r++) { arm(G, S + r * NS, &h); tell(G, S + r * NS, T[r], &h, o + r * NO); } }
