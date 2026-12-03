// tests/kernels/gqa_decode_segs_parity.cpp - the DECODE's two variants must agree.
//
// WHY this test exists:
//   The serve path's decode runs gqa_decode_attn_segs (a batch window's segments in one launch); the
//   plain gqa_decode_attn is one segment alone.  The header promises "every row is what gqa_decode_attn
//   of its segment alone gives".  Only the plain variant had a test (kv_decode_join_parity), so the
//   variant the 122B actually runs was never checked.
//
//   The 122B's decode row carries no layer-0 attention (the residual stays at the embedding's scale,
//   0.0039 against the prompt's 1.02), while its q is healthy and its cells are the prompt's own.  So
//   the kernel that reads them is the suspect - and this test reads them with both variants and with a
//   double reference.
//
// The shape is the 122B's: 32 query heads over 2 KV heads (a group of 16), head_dim 256, one row, and
// the real context (max_cells = 16384, so the kernel takes 512 chunks and many splits).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/gqa_attn.hpp"

namespace kq = basalt::kernels;

namespace {

int fails = 0;

void report(const char* what, double err, double tol) {
    const bool bad = !(err <= tol) || !std::isfinite(err);
    if (bad) ++fails;
    std::printf("  %-46s %12.4e  (tol %8.1e)  %s\n", what, err, tol, bad ? "FAIL" : "ok");
}

float half_to_float(uint16_t h) { return __half2float(__ushort_as_half(h)); }

}  // namespace

int main() {
    const int NH = 32, NKV = 2, HD = 256;
    const int64_t pos0 = 14;         // the decode row's position
    const int64_t max_cells = 16384; // the real context: 512 chunks, many splits
    const int cells = 15;            // the cells the row sees: [0, pos0 + 1)

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    // The K/V cache: row = ce * n_kv + kvh, the head's HD halves in a row.
    std::vector<uint16_t> kc((size_t) max_cells * NKV * HD), vc((size_t) max_cells * NKV * HD);
    std::vector<float> kf(kc.size()), vf(vc.size());
    for (size_t i = 0; i < kf.size(); ++i) {
        kf[i] = u(rng);
        vf[i] = u(rng);
        kc[i] = __half_as_ushort(__float2half(kf[i]));
        vc[i] = __half_as_ushort(__float2half(vf[i]));
    }
    // The q: one row, NH heads of HD, scaled like the engine's (the RMS norm makes it about unit).
    std::vector<float> q((size_t) NH * HD);
    for (auto& x : q) x = u(rng) * 2.0f;

    uint16_t *d_kc = nullptr, *d_vc = nullptr;
    float *d_q = nullptr, *d_scr = nullptr, *d_plain = nullptr, *d_segs = nullptr;
    cudaMalloc(&d_kc, kc.size() * 2);
    cudaMalloc(&d_vc, vc.size() * 2);
    cudaMalloc(&d_q, q.size() * 4);
    cudaMalloc(&d_scr, (size_t) kq::gqa_decode_scratch_floats(max_cells, 1, NH, HD) * 4);
    cudaMalloc(&d_plain, q.size() * 4);
    cudaMalloc(&d_segs, q.size() * 4);
    cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice);

    // 1) the plain variant
    kq::gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, pos0, 1, d_scr, max_cells, d_plain, nullptr, nullptr, kq::KvInt8{});

    // 2) the segments variant, one segment - what the serve path runs
    kq::GqaSeg seg;
    seg.T = 1;
    seg.k_cache = d_kc;
    seg.v_cache = d_vc;
    seg.pos0 = pos0;
    seg.pos_dev = nullptr;
    kq::gqa_decode_attn_segs(d_q, NH, NKV, &seg, 1, d_scr, max_cells, d_segs, nullptr);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("  CUDA: %s\n", cudaGetErrorString(err));
        return 1;
    }

    const int kvh0 = 0;
    std::vector<float> plain(q.size()), segs(q.size());
    cudaMemcpy(plain.data(), d_plain, q.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(segs.data(), d_segs, q.size() * 4, cudaMemcpyDeviceToHost);

    // 3) the double reference, from the same cells the kernels read.
    // The kernel's cell range: two readings.  A: the whole context [0, pos0+1).  B: only the cells from the
    // row's own position on [pos0, pos0+1) - which is what the kernel does if row_lo is the row's position.
    std::vector<double> ref((size_t) NH * HD, 0.0);
    const double scale = 1.4426950408889634 / std::sqrt((double) HD);  // the kernel's softmax scale
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / (NH / NKV);
        std::vector<double> sc(cells), mx(cells, -1e30);
        for (int ce = 0; ce < cells; ++ce) {
            const size_t row = (size_t) ce * NKV + kvh;
            double dot = 0.0;
            for (int d = 0; d < HD; ++d)
                dot += (double) q[(size_t) h * HD + d] * (double) half_to_float(kc[row * HD + d]);
            sc[ce] = dot * scale;
            mx[ce] = sc[ce];
        }
        double m = *std::max_element(sc.begin(), sc.end());
        double sum = 0.0;
        for (int ce = 0; ce < cells; ++ce) {
            sc[ce] = std::exp2(sc[ce] - m);
            sum += sc[ce];
        }
        for (int ce = 0; ce < cells; ++ce) {
            const double p = sc[ce] / sum;
            const size_t row = (size_t) ce * NKV + kvh;
            for (int d = 0; d < HD; ++d)
                ref[(size_t) h * HD + d] += p * (double) half_to_float(vc[row * HD + d]);
        }
    }

    std::printf("  the decode's two variants at the 122B's shape (32 heads over 2 KV heads, HD 256)\n");
    double d_ps = 0.0, d_pr = 0.0, d_sr = 0.0;
    for (size_t i = 0; i < q.size(); ++i) {
        d_ps = std::max(d_ps, std::fabs((double) plain[i] - (double) segs[i]));
        d_pr = std::max(d_pr, std::fabs((double) plain[i] - ref[i]));
        d_sr = std::max(d_sr, std::fabs((double) segs[i] - ref[i]));
    }
    report("the plain variant against the reference", d_pr, 2e-3);
    report("the segments variant against the reference", d_sr, 2e-3);
    report("the segments variant against the plain one", d_ps, 1e-6);

    std::printf("  the first 6 values of each:");
    std::printf("\n    the kernel's output :");
    for (int d = 0; d < 6; ++d) std::printf(" %+8.4f", plain[d]);
    std::printf("\n    V[0] as the host holds it :");
    for (int d = 0; d < 6; ++d) std::printf(" %+8.4f", half_to_float(vc[(size_t) kvh0 * HD + d]));
    std::printf("\n    V[0] as the host generated :");
    for (int d = 0; d < 6; ++d) std::printf(" %+8.4f", vf[(size_t) kvh0 * HD + d]);
    std::printf("\n    K[0] as the host generated :");
    for (int d = 0; d < 6; ++d) std::printf(" %+8.4f", kf[(size_t) kvh0 * HD + d]);
    std::printf("\n");
    std::printf(fails ? "  FAILED\n" : "  passed\n");
    return fails ? 1 : 0;
}
