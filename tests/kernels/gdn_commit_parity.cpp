// tests/kernels/gdn_commit_parity.cpp - the GDN's COMMIT against a float64 reference, at the 122B's width.
//
// WHY this test exists: the commit (gdn_commit_layers) replays the last n rows' recorded
// intermediates (h, gate, beta) into the recurrent state - it is the only thing that builds the
// DECODE's recurrent state, and it is the one path on the 122B's decode with no parity test at any
// width.  The decode's recurrence is now proven exact at both widths
// (tests/kernels/gdn_decode_ref_parity.cpp), so the same float64 recurrence is the reference here.
//
// The shape is the 122B's: n_embd 3072 (NJ = 12), 64 value heads, 16 key heads, state size 128.
// The 35B's (n_embd 2048, NJ = 8, 32 value heads) runs too, as the control: a fault that only one
// width shows is a width fault.
//
// The commit's inputs, as the engine sets them (forward.cpp's commit_window):
//   state  [layer][S][h_v][S] then the conv history [C][3],  the stride = state_stride
//   h      [row][C]                  (the recorded conv output: the NORMALISED q and k, the raw v)
//   gate   [row][h_v]                (the alpha, already softplus'd and scaled by ssm_a)
//   beta   [row][h_v]                (the beta)
//   n_keep the device's n: the number of pending rows the commit replays (the last ones)
//
// The reference: the state the recurrence reaches after the last n rows, on top of the state it
// starts from - the same recurrence, in double precision, with the same convention as the decode's
// (g = exp(alpha), delta = (v - g S^T k) * beta, S = g S + k delta, and the dot's key and value
// axes NOT interchangeable).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/gdn_window.hpp"

namespace kg = basalt::kernels;

namespace {

constexpr int S = 128;   // the state size (ssm.state_size)
constexpr int HK = 16;   // the key heads (ssm.group_count)
constexpr int T = 8;     // the recorded rows (the window's capacity)

int fails = 0;

template <class Tp> Tp* up(const std::vector<Tp>& h) {
    Tp* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(Tp));
    cudaMemcpy(d, h.data(), h.size() * sizeof(Tp), cudaMemcpyHostToDevice);
    return d;
}
template <class Tp> std::vector<Tp> down(const Tp* d, size_t n) {
    std::vector<Tp> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(Tp), cudaMemcpyDeviceToHost);
    return h;
}

// The recurrence, in double precision: the decode's convention, exactly.
void reference_rows(const std::vector<float>& h, const std::vector<float>& gate, const std::vector<float>& beta,
                    std::vector<double>& st, int hv, int C, int t0, int t1, double eps) {
    const double inv_sqrt_S = 1.0 / std::sqrt((double) S);
    for (int t = t0; t < t1; ++t) {
        for (int head = 0; head < hv; ++head) {
            const int qh = head % HK;
            const int cq = qh * S, ck = HK * S + qh * S, cv = 2 * HK * S + head * S;
            // h holds the NORMALISED q and k (the kernel wrote them normalised) and the raw v
            double yq[S], yk[S], yv[S];
            for (int i = 0; i < S; ++i) {
                yq[i] = (double) h[(size_t) t * C + cq + i];
                yk[i] = (double) h[(size_t) t * C + ck + i];
                yv[i] = (double) h[(size_t) t * C + cv + i];
            }
            // the q and k are L2-normalised per head (the kernel's rsqrtf(ssq + eps) over the head's 128 dims)
            double ssq = 0, ssk = 0;
            for (int i = 0; i < S; ++i) {
                ssq += yq[i] * yq[i];
                ssk += yk[i] * yk[i];
            }
            const double nq = 1.0 / std::sqrt(ssq + eps), nk = 1.0 / std::sqrt(ssk + eps);
            for (int i = 0; i < S; ++i) {
                yq[i] *= nq;
                yk[i] *= nk;
            }
            const double g = std::exp((double) gate[(size_t) t * hv + head]);
            const double b = (double) beta[(size_t) t * hv + head];
            // kv[col] = sum over the KEY index of S[key][col] * k[key]
            std::vector<double> dot(S, 0.0);
            for (int col = 0; col < S; ++col) {
                double s = 0;
                for (int r = 0; r < S; ++r) s += st[((size_t) r * hv + head) * S + col] * yk[r];
                dot[col] = s;
            }
            std::vector<double> delta(S, 0.0);
            for (int cc = 0; cc < S; ++cc) delta[cc] = (yv[cc] - g * dot[cc]) * b;
            for (int cc = 0; cc < S; ++cc)
                for (int r = 0; r < S; ++r)
                    st[((size_t) r * hv + head) * S + cc] =
                        g * st[((size_t) r * hv + head) * S + cc] + yk[r] * delta[cc];
            (void) inv_sqrt_S;
        }
    }
}

void run(int n_embd, int h_v, int n_keep, const char* tag) {
    const int hv = h_v;
    const int C = 2 * HK * S + hv * S;
    const size_t state_n = (size_t) S * hv * S;
    const size_t hist_n = (size_t) C * 3;
    const size_t stride = state_n + hist_n;   // the per-layer stride (gdn_floats)

    std::mt19937 rng(97);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> state(stride, 0.0f), h((size_t) T * C), gate((size_t) T * hv), beta((size_t) T * hv);
    for (size_t i = 0; i < state.size(); ++i) state[i] = 0.05f * nd(rng);
    for (size_t i = 0; i < h.size(); ++i) h[i] = 0.2f * nd(rng);      // the normalised q/k and the raw v
    for (size_t i = 0; i < gate.size(); ++i) gate[i] = 0.1f * nd(rng);
    for (size_t i = 0; i < beta.size(); ++i) beta[i] = 0.5f + 0.1f * nd(rng);

    // the reference: the state after the last n_keep rows, on top of the state it starts from
    std::vector<double> st(state.begin(), state.begin() + state_n);
    reference_rows(h, gate, beta, st, hv, C, T - n_keep, T, 1e-6);

    float* d_state = up(state);
    float* d_h = up(h);
    std::vector<float> qkv((size_t) T * C);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.2f * nd(rng);
    float* d_qkv = up(qkv);
    float* d_gate = up(gate);
    float* d_beta = up(beta);
    int32_t n_keep_dev = n_keep;
    int32_t* d_n_keep = nullptr;
    cudaMalloc(&d_n_keep, sizeof(int32_t));
    cudaMemcpy(d_n_keep, &n_keep_dev, sizeof(int32_t), cudaMemcpyHostToDevice);

    kg::GdnCommitLayers a;
    a.state = d_state;
    a.h = d_h;
    a.qkv = d_qkv;
    a.gate = d_gate;
    a.beta = d_beta;
    a.state_stride = stride;
    a.h_stride = (size_t) T * C;
    a.gb_stride = (size_t) T * hv;
    a.C = C;
    a.h_k = HK;
    a.h_v = hv;
    a.n_layers = 1;
    a.n_keep = d_n_keep;
    kg::gdn_commit_layers(a, nullptr, 64, n_keep);

    const auto got = down(d_state, stride);
    double worst = 0, amax = 0;
    for (size_t i = 0; i < state_n; ++i) amax = std::max(amax, std::fabs(st[i]));
    for (size_t i = 0; i < state_n; ++i) worst = std::max(worst, std::fabs(st[i] - (double) got[i]));
    const bool ok = worst < 2e-3 * std::max(amax, 1e-6);
    std::printf("  %-44s n_keep %d: the state's max |err| %.4g (the scale %.4g)  %s\n", tag, n_keep, worst, amax,
                ok ? "ok" : "FAIL");
    if (!ok) ++fails;

    cudaFree(d_state);
    cudaFree(d_h);
    cudaFree(d_qkv);
    cudaFree(d_gate);
    cudaFree(d_beta);
    cudaFree(d_n_keep);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== the GDN's commit against a float64 reference ===\n");
    // the 35B's geometry (NJ = 8) FIRST: it is the CONTROL.  If the 35B passes and the 122B fails, the
    // commit is broken at the 122B's width (the 122B's case faults the GPU, so it has to run last).
    for (int n : {1, 3, 8}) run(2048, 32, n, "35B: n_embd 2048 (NJ 8), h_v 32");
    // the 122B's geometry (NJ = 12): n_embd 3072, 64 value heads, 16 key heads
    for (int n : {1, 2, 3, 8}) run(3072, 64, n, "122B: n_embd 3072 (NJ 12), h_v 64");
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
