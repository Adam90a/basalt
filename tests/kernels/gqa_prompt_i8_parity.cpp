// tests/kernels/gqa_prompt_i8_parity.cpp - the PROMPT's int8 attention against a double reference.
//
// WHY this test exists: the 122B answers correctly with an fp16 K/V cache and garbage with an int8 one,
// and the 35B is healthy in both.  Everything else in the int8 path is covered:
//   kv_int8_parity       the cache's WRITE (the codes and the scales) against the fp16 cache
//   kv_decode_join_parity the prompt's write JOINED with the decode's read
//   gqa_decode_segs_parity the DECODE's attention
// What was NOT covered is the int8 PROMPT attention itself - prompt_i8_kernel, the int8 tensor-core
// QK^T and the 8-bit P V (Infernix's prompt-pv8).  It is the one kernel on the int8 path that no test
// touched, and it is the one the 122B's prompt runs.
//
// THE REFERENCE: the cache's own dequantized values (the int8 codes times their fp16 scales), so this
// test measures the ATTENTION, not the quantization - the quantization is kv_int8_parity's job.  The
// reference is a double softmax over the causal cells:
//     score[t][h][c] = q[t][h] . k[c][kvh] / sqrt(256)
//     out[t][h][d]   = sum over the cells c <= t of p[t][h][c] * v[c][kvh][d]
// The kernel's scores are kept unscaled and multiplied by 1/sqrt(256) at the softmax
// (gqa_attn.cu:1194, kScaleLog2), so the reference's 1/sqrt(256) is the same factor, applied once.
//
// THE SHAPES: the 122B's (32 query heads over 2 KV heads - a group of 16 - and head_dim 256) and the
// 35B's (16 over 4 - a group of 8).  The group width is the one thing that differs between them in this
// kernel: kvh = head / (n_head / n_kv).
//
// The row counts cross the prompt's 16-row chunk boundary (the 122B's prompt is 16 rows at 17 tokens and
// 17 rows at 18), and they cross the key tile's 64 cells (a row's sweep crosses a tile's diagonal).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"

namespace kq = basalt::kernels;

namespace {

int fails = 0;

float halff(uint16_t h) {  // a REAL fp16 (IEEE binary16) -> float
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float f = (float) m * 5.9604645e-8f;
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            u = s | (bits & 0x7fffffffu);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// one shape and row count
void compare(int NH, int NKV, int HD, int T, const char* tag) {
    const int64_t cells = 512;
    const int n_kv = NKV;
    const int G4 = HD / 64;
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // the raw q, k and v the engine would hand to the attention: [T][n_head][hd] and [T][n_kv][hd]
    std::vector<float> qf((size_t) T * NH * HD), k((size_t) T * n_kv * HD), v((size_t) T * n_kv * HD);
    for (float& x : qf) x = nd(rng);
    for (float& x : k) x = nd(rng);
    for (float& x : v) x = nd(rng);
    float* d_qf = up(qf);
    float* d_k = up(k);
    float* d_v = up(v);

    // the positions are [T][3] (the MRoPE layout); all on the time axis
    std::vector<int32_t> pos((size_t) T * 3);
    for (int t = 0; t < T; ++t) {
        pos[(size_t) t * 3 + 0] = t;
        pos[(size_t) t * 3 + 1] = t;
        pos[(size_t) t * 3 + 2] = t;
    }
    int32_t* d_pos = up(pos);
    std::vector<float> knorm(HD, 1.0f);
    float* d_knorm = up(knorm);

    // the model's rotary: 64 entries, 32 pairs, all on the time axis
    kq::RopeSpec rope{};
    rope.theta = 10000.0f;
    rope.rot = 64;
    for (int i = 0; i < rope.rot / 2; ++i) rope.axis[i] = 0;
    rope.scaling.type = kq::RopeScalingType::None;
    rope.scaling.freq_base = 10000.0;
    rope.scaling.factor = 1.0;
    rope.scaling.attn_factor = 1.0;

    // the int8 cache: codes [cell][n_kv][hd], an fp16 scale per 64 values
    kq::KvInt8 q8{};
    const size_t code_bytes = (size_t) cells * n_kv * HD;
    const size_t scale_elems = (size_t) cells * n_kv * G4;
    cudaMalloc(&q8.k, code_bytes);
    cudaMalloc(&q8.v, code_bytes);
    cudaMalloc(&q8.ks, scale_elems * sizeof(uint16_t));
    cudaMalloc(&q8.vs, scale_elems * sizeof(uint16_t));
    cudaMemset(q8.k, 0, code_bytes);
    cudaMemset(q8.v, 0, code_bytes);
    cudaMemset(q8.ks, 0, scale_elems * sizeof(uint16_t));
    cudaMemset(q8.vs, 0, scale_elems * sizeof(uint16_t));

    // the prepared queries: [T][n_head][hd]
    std::vector<float> qo((size_t) T * NH * HD);
    float* d_qo = up(qo);

    // the prompt writes its rows into the cells 0..T-1 and prepares the queries
    kq::attn_qk_prepare(d_qf, d_k, d_v, d_knorm, d_knorm, 1e-5f, rope, d_pos, T, NH, n_kv, d_qo, nullptr, nullptr, 0,
                        nullptr, HD, false, 0, nullptr, q8);
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::printf("    [cuda] the prepare: %s\n", cudaGetErrorString(e));
            ++fails;
            return;
        }
    }

    // the attention: the int8 path
    std::vector<float> out((size_t) T * NH * HD, 0.0f);
    float* d_out = up(out);
    // the split scratch, so the launch may take the split path too (the plan picks it by cost)
    const size_t split_floats = kq::gqa_prompt_split_floats(T, NH, 8);
    std::vector<float> scratch(split_floats ? split_floats : 1, 0.0f);
    float* d_scratch = up(scratch);
    kq::gqa_prompt_attn(d_qo, nullptr, nullptr, NH, n_kv, 0, T, d_out, nullptr, q8, d_scratch, split_floats, {}, HD);
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::printf("    [cuda] the attention: %s\n", cudaGetErrorString(e));
            ++fails;
            return;
        }
    }
    const auto got = down(d_out, out.size());


    // ---- the reference, over the cache's own dequantized values
    const auto kcodes = down((const int8_t*) q8.k, code_bytes);
    const auto vcodes = down((const int8_t*) q8.v, code_bytes);
    const auto kscales = down((const uint16_t*) q8.ks, scale_elems);
    const auto vscales = down((const uint16_t*) q8.vs, scale_elems);
    const auto qo_h = down(d_qo, qo.size());

    // ---- the SAME attention through the BF16 entry point, the one the engine calls for an int8 cache
    // (the engine's chunk writes BF16 queries and takes BF16 output rows; the FP32 entry above is the
    // one the parity reference was built against, so the BF16 path needs its own check)
    std::vector<uint16_t> q16((size_t) T * NH * HD), out16((size_t) T * NH * HD, 0);
    for (size_t i = 0; i < q16.size(); ++i) {
        const float f = qo_h[i];
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        q16[i] = (uint16_t)(u >> 16);   // the BF16 of the value: the float's high half
    }
    uint16_t* d_q16 = up(q16);
    uint16_t* d_out16 = up(out16);
    kq::gqa_prompt_attn_bf16(d_q16, NH, n_kv, 0, T, d_out16, nullptr, q8, d_scratch, split_floats, {});
    {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::printf("    [cuda] the BF16 attention: %s\n", cudaGetErrorString(e));
            ++fails;
            return;
        }
    }
    const auto got16 = down(d_out16, out16.size());


    const double inv_sqrt_hd = 1.0 / std::sqrt((double) HD);
    double worst = 0, scale = 0;
    std::vector<double> want((size_t) T * NH * HD, 0.0);
    std::vector<double> scores;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / (NH / n_kv);
            scores.assign(T, 0.0);
            double mx = -1e300;
            for (int c = 0; c <= t; ++c) {
                double s = 0;
                for (int g = 0; g < G4; ++g) {
                    const double sc = halff(kscales[(size_t)(c * n_kv + kvh) * G4 + g]);
                    double dot = 0;
                    for (int d = g * 64; d < g * 64 + 64; ++d)
                        dot += (double) qo_h[((size_t)t * NH + h) * HD + d] *
                               ((double) kcodes[(size_t)(c * n_kv + kvh) * HD + d] * sc);
                    s += dot;
                }
                scores[c] = s * inv_sqrt_hd;
                mx = std::max(mx, scores[c]);
            }
            double sum = 0;
            for (int c = 0; c <= t; ++c) {
                scores[c] = std::exp(scores[c] - mx);
                sum += scores[c];
            }
            for (int c = 0; c <= t; ++c) scores[c] /= sum;
            for (int g = 0; g < G4; ++g) {
                const double sc = 0;  // the value's scale is per group; the group's values carry it
                (void) sc;
            }
            for (int d = 0; d < HD; ++d) {
                double o = 0;
                for (int c = 0; c <= t; ++c) {
                    const int g = d / 64;
                    const double sc = halff(vscales[(size_t)(c * n_kv + kvh) * G4 + g]);
                    o += scores[c] * ((double) vcodes[(size_t)(c * n_kv + kvh) * HD + d] * sc);
                }
                want[((size_t)t * NH + h) * HD + d] = o;
            }
        }
    }
    for (size_t i = 0; i < want.size(); ++i) scale = std::max(scale, std::fabs(want[i]));
    for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs(want[i] - (double) got[i]));
    // the BF16 entry: its queries are the BF16 of the same values and its output rows are BF16, so the
    // reference is the same, with the query's own BF16 rounding taken into account
    double worst16 = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const float g16 = bf16f(got16[i]);
        worst16 = std::max(worst16, std::fabs(want[i] - (double) g16));
    }

    // the 8-bit P V quantizes each probability against the row's largest product over the tile, so the
    // error is a fraction of that scale - not a rounding error.  The tolerance is a percentage of the
    // output's own scale.
    const double tol = 2e-2 * std::max(scale, 1e-6);
    const bool ok = worst <= tol && worst16 <= tol;
    std::printf("  %-34s T=%3d: the fp32 entry's max |err| %.4g, the bf16 entry's %.4g (the scale %.4g, a %.3f%% tolerance)  %s\n",
                tag, T, worst, worst16, scale, 100.0 * std::max(worst, worst16) / std::max(scale, 1e-12), ok ? "ok" : "FAIL");
    if (!ok) ++fails;

    cudaFree(d_qf);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_pos);
    cudaFree(d_knorm);
    cudaFree(d_qo);
    cudaFree(d_out);
    cudaFree(d_scratch);
    cudaFree(d_q16);
    cudaFree(d_out16);
    cudaFree(q8.k);
    cudaFree(q8.v);
    cudaFree(q8.ks);
    cudaFree(q8.vs);
}

}  // namespace

int main() {
    std::printf("=== the prompt's int8 attention against a double reference ===\n");
    // the 122B's shape: 32 query heads over 2 KV heads (a group of 16), head_dim 256
    for (int T : {16, 17, 32, 64}) compare(32, 2, 256, T, "122B: 32 heads over 2 KV heads");
    // the 35B's shape: 16 query heads over 4 KV heads (a group of 8)
    for (int T : {16, 17, 32, 64}) compare(16, 4, 256, T, "35B: 16 heads over 4 KV heads");
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
