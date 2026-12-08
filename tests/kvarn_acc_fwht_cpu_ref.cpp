#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>

static constexpr int PVNt = 32;
static constexpr int D    = 256;
static constexpr int ROWS = 16;

static void hadamard256(float x[D]) {
    for (int len = 1; len < D; len <<= 1)
        for (int i = 0; i < D; i += 2 * len)
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
}

static inline int frag_row(int lane, int j) { return (lane >> 2) + 8 * (j >> 1); }
static inline int frag_ch(int lane, int n, int j) {
    const int lid = lane & 3;
    return 8 * n + 2 * lid + (j & 1);
}

static void fill_frag(float f[32][PVNt][4], const float M[ROWS][D]) {
    for (int l = 0; l < 32; ++l)
        for (int n = 0; n < PVNt; ++n)
            for (int j = 0; j < 4; ++j) f[l][n][j] = M[frag_row(l, j)][frag_ch(l, n, j)];
}
static void read_frag(const float f[32][PVNt][4], float M[ROWS][D]) {
    memset(M, 0, sizeof(float) * ROWS * D);
    for (int l = 0; l < 32; ++l)
        for (int n = 0; n < PVNt; ++n)
            for (int j = 0; j < 4; ++j) M[frag_row(l, j)][frag_ch(l, n, j)] = f[l][n][j];
}

static void acc_fwht(float f[32][PVNt][4]) {
    float g[32][PVNt][4];
    for (int l = 0; l < 32; ++l)
        for (int n = 0; n < PVNt; ++n) {
            const float a = f[l][n][0], b = f[l][n][1];
            f[l][n][0] = a + b; f[l][n][1] = a - b;
            const float c = f[l][n][2], d = f[l][n][3];
            f[l][n][2] = c + d; f[l][n][3] = c - d;
        }
    memcpy(g, f, sizeof g);
    for (int l = 0; l < 32; ++l) {
        const int lid = l & 3;
        for (int n = 0; n < PVNt; ++n)
            for (int j = 0; j < 4; ++j) {
                const float p = g[l ^ 1][n][j];
                f[l][n][j] = (lid & 1) ? (p - g[l][n][j]) : (g[l][n][j] + p);
            }
    }
    memcpy(g, f, sizeof g);
    for (int l = 0; l < 32; ++l) {
        const int lid = l & 3;
        for (int n = 0; n < PVNt; ++n)
            for (int j = 0; j < 4; ++j) {
                const float p = g[l ^ 2][n][j];
                f[l][n][j] = (lid & 2) ? (p - g[l][n][j]) : (g[l][n][j] + p);
            }
    }
    for (int step = 1; step < PVNt; step <<= 1) {
        memcpy(g, f, sizeof g);
        for (int l = 0; l < 32; ++l)
            for (int n = 0; n < PVNt; ++n)
                if (n & step)
                    for (int j = 0; j < 4; ++j) {
                        const float a = g[l][n ^ step][j], b = g[l][n][j];
                        f[l][n ^ step][j] = a + b;
                        f[l][n][j] = a - b;
                    }
    }
}

static double rel_err(const float A[ROWS][D], const float B[ROWS][D]) {
    double num = 0, den = 0;
    for (int r = 0; r < ROWS; ++r)
        for (int c = 0; c < D; ++c) {
            const double d = double(A[r][c]) - B[r][c];
            num += d * d; den += double(B[r][c]) * B[r][c];
        }
    return std::sqrt(num / (den + 1e-30));
}

int main() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nrm(0.f, 1.f);

    double worst1 = 0;
    for (int trial = 0; trial < 20; ++trial) {
        float M[ROWS][D], Mc[ROWS][D], out[ROWS][D];
        float f[32][PVNt][4];
        for (auto& row : M) for (float& x : row) x = nrm(rng);
        memcpy(Mc, M, sizeof M);
        for (int r = 0; r < ROWS; ++r) hadamard256(Mc[r]);
        fill_frag(f, M);
        acc_fwht(f);
        read_frag(f, out);
        worst1 = std::max(worst1, rel_err(out, Mc));
    }
    printf("Test 1 (butterfly vs direct H256): worst rel_err = %.3e  [%s]\n",
           worst1, worst1 < 1e-6 ? "PASS" : "FAIL");

    constexpr int KEYS = 64;
    double worst2 = 0;
    for (int trial = 0; trial < 20; ++trial) {
        float V[KEYS][D];
        float p[ROWS][KEYS];
        for (auto& row : V) for (float& x : row) x = nrm(rng);
        for (auto& row : p) for (float& x : row) x = std::fabs(nrm(rng));
        float accp[ROWS][D], trueout[ROWS][D];
        memset(accp, 0, sizeof accp);
        memset(trueout, 0, sizeof trueout);
        for (int r = 0; r < ROWS; ++r)
            for (int j = 0; j < KEYS; ++j) {
                float hv[D];
                for (int c = 0; c < D; ++c) hv[c] = V[j][c];
                hadamard256(hv);
                for (int c = 0; c < D; ++c) {
                    accp[r][c]    += p[r][j] * hv[c] / 256.f;
                    trueout[r][c] += p[r][j] * V[j][c];
                }
            }
        float f[32][PVNt][4], out[ROWS][D];
        fill_frag(f, accp);
        acc_fwht(f);
        read_frag(f, out);
        worst2 = std::max(worst2, rel_err(out, trueout));
    }
    printf("Test 2 (H(sum p*H(V)/256) vs sum p*V): worst rel_err = %.3e  [%s]\n",
           worst2, worst2 < 1e-4 ? "PASS" : "FAIL");

    const bool ok = worst1 < 1e-6 && worst2 < 1e-4;
    printf("A1 %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
