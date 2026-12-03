// src/dense/forward.cpp - the layer loop of a decode window and of a prompt chunk, and the drafter's passes.
#include "internal.hpp"

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"

#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <cstddef>
#include <vector>

namespace basalt::dense {
namespace {


bool cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

namespace wg = kernels::wgemm;

// A decode window's products: F8 and NVFP4-plane matrices on window_gemm, whose rows' arithmetic never depends on the
// window's rows (up to kBatch) and which applies the tensor scale; others (the drafters' Q8_0) on MMQ with the tile of
// kNarrow or kBatch rows whatever the window's rows (activations quantized for the whole tile, the bounds {0, T} saying
// which rows are written), the scale applied after.  The window gemm's activations go to m.ws.xq, MMQ's to m.ws.x8.
bool on_wg(int type) { return type == kTypeF8 || type == kTypeNvfp4Planes || type == kTypeQ8P; }
// the scale the step after a prompt chunk product applies: an NVFP4 matrix's on MMQ (its product leaves it out), none after
// F8 and NVFP4 planes (their products apply it)
const float* post_scale(const Linear& l) { return l.type == kTypeF8 || l.type == kTypeNvfp4Planes ? nullptr : l.scale; }
int mmq_tile(int T) { return T <= kNarrow ? kNarrow : kBatch; }
// the vocabulary rows the block drafter's head scores: the first kDraftVocab when the head is in planes or F8, else all
int64_t draft_vocab(const Model& m) {
    const Linear& hd = m.w.head;
    return (hd.type == kTypeNvfp4Planes || hd.type == kTypeF8) && hd.rows > kDraftVocab ? kDraftVocab : m.g.n_vocab;
}

// rows 0..T-1 of x readied for products of `type`
const void* wact(Model& m, const float* x, int type, int64_t cols, int T, cudaStream_t s) {
    if (on_wg(type)) {
        wg::pack(x, cols, cols, T, m.ws.xq, s);
        return m.ws.xq;
    }
    prefill::mmq::quantize(x, nullptr, m.ws.x8, type, cols, cols, mmq_tile(T), s);
    return m.ws.x8;
}
// the RMS norm of x's rows into xn, readied for products of `type` (one kernel on the window gemm)
const void* wnorm(Model& m, const float* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the same for BF16 rows (the residual)
const void* wnorm(Model& m, const uint16_t* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the window's first rows: the embedding (BF16 in the pack) into the BF16 residual, exactly

// --diag-dump: the embedding kernel's RAW output (the FP32 rows it wrote), so the prompt's and the
// decode's embedding of the same token can be compared directly.

// --diag-dump: the attention's q row, so the decode's row can be compared with the prompt's row at
// the same position - the same token, the same position, the same cells: the q must be identical.
void dump_attn_q(Model& m, const char* tag, const float* q, int T, int64_t pos, cudaStream_t s) {
    if (m.o.diag_dump.empty()) return;
    const int AQ = m.g.n_head * m.g.head_dim;
    std::vector<float> qf((size_t) T * AQ);
    cudaStreamSynchronize(s);
    cudaMemcpy(qf.data(), q, qf.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; ++t) {
        const std::string qp = m.o.diag_dump + "/q." + std::string(tag) + "." + std::to_string(pos + t) + ".bin";
        if (FILE* f = std::fopen(qp.c_str(), "wb")) {
            std::fwrite(qf.data() + (size_t) t * AQ, sizeof(float), AQ, f);
            std::fclose(f);
        }
    }
}


// --diag-dump: the GDN's gate (alpha) and beta for one row, so the prompt's last row and the decode's row
// can be compared: with the same state and the same kernel, a different beta (or a zero one) is the
// difference between a ~0 output and a ~1 one.
void dump_gdn_gate(const Model& m, const char* tag, int gi, const float* gate, const float* beta, int HV, int row,
                   cudaStream_t s) {
    if (m.o.diag_dump.empty() || gi != 0) return;
    const size_t n = (size_t) HV * 2;
    std::vector<float> x(n);
    cudaStreamSynchronize(s);
    cudaMemcpy(x.data(), gate + (size_t) row * HV, (size_t) HV * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(x.data() + HV, beta + (size_t) row * HV, (size_t) HV * sizeof(float), cudaMemcpyDeviceToHost);
    const std::string f = m.o.diag_dump + "/gdnin." + std::string(tag) + "." + std::to_string(gi) + ".bin";
    if (FILE* fh = std::fopen(f.c_str(), "wb")) {
        std::fwrite(x.data(), sizeof(float), n, fh);
        std::fclose(fh);
    }
}


// --diag-dump: the conv output's per-head norms (the q and k blocks), so the prompt's and the decode's can be
// compared: the prompt's conv NORMALISES q and k per head, and the decode's conv is the one stage never
// checked against a reference.
template <class Tp>
void dump_conv_norms(const Model& m, const char* tag, int gi, const Tp* h, int C, int row, cudaStream_t s) {
    if (m.o.diag_dump.empty() || gi != 0) return;
    const int S = 128, hk = m.g.gdn_k_heads, hv = m.g.gdn_v_heads;
    const size_t n = (size_t) C;
    std::vector<float> x(n);
    cudaStreamSynchronize(s);
    if (sizeof(Tp) == 2) {
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), h + (size_t) row * C, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < n; ++i) {   // bf16 -> fp32
            uint32_t bits = (uint32_t) raw[i] << 16;
            memcpy(&x[i], &bits, 4);
        }
    } else {
        cudaMemcpy(x.data(), h + (size_t) row * C, n * sizeof(float), cudaMemcpyDeviceToHost);
    }
    auto block = [&](int off, int heads) {
        double lo = 1e30, hi = -1e30, sum = 0;
        for (int hd = 0; hd < heads; ++hd) {
            double q = 0;
            for (int i = 0; i < S; ++i) {
                double v = x[(size_t) off + (size_t) hd * S + i];
                q += v * v;
            }
            q = std::sqrt(q);
            lo = std::min(lo, q);
            hi = std::max(hi, q);
            sum += q;
        }
        return std::array<double, 3>{lo, hi, sum / heads};
    };
    const auto qn = block(0, hk);
    const auto kn = block((size_t) S * hk, hk);
    const auto vn = block((size_t) 2 * S * hk, hv);
    const std::string f = m.o.diag_dump + "/conv." + std::string(tag) + "." + std::to_string(gi) + ".txt";
    if (FILE* fh = std::fopen(f.c_str(), "w")) {
        std::fprintf(fh, "the q heads' norms: the min %.6g, the max %.6g, the mean %.6g\n", qn[0], qn[1], qn[2]);
        std::fprintf(fh, "the k heads' norms: the min %.6g, the max %.6g, the mean %.6g\n", kn[0], kn[1], kn[2]);
        std::fprintf(fh, "the v heads' norms: the min %.6g, the max %.6g, the mean %.6g\n", vn[0], vn[1], vn[2]);
        std::fclose(fh);
    }
}


// --diag-dump: the GDN's fp32 output (b.y) for one row, so the chunk's and the window's can be compared.
void dump_gdn_y(const Model& m, const char* tag, int gi, const float* y, int T, int VD, int row, cudaStream_t s) {
    if (m.o.diag_dump.empty() || gi != 0) return;
    std::vector<float> v((size_t) VD);
    cudaStreamSynchronize(s);
    cudaMemcpy(v.data(), y + (size_t) row * VD, (size_t) VD * sizeof(float), cudaMemcpyDeviceToHost);
    double sy = 0, amax = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        sy += (double) v[i] * v[i];
        amax = std::max(amax, std::fabs((double) v[i]));
    }
    const std::string f = m.o.diag_dump + "/gdny." + std::string(tag) + "." + std::to_string(gi) + ".txt";
    if (FILE* fh = std::fopen(f.c_str(), "w")) {
        std::fprintf(fh, "the row %d: the GDN's output rms %.6g, the max %.6g\n", row, std::sqrt(sy / (double) v.size()), amax);
        std::fclose(fh);
    }
}

void dump_embedding_rows(Model& m, const char* tag, const float* rows, int T, int64_t pos, cudaStream_t s) {
    if (m.o.diag_dump.empty()) return;
    const int H = m.g.n_embd;
    std::vector<float> x((size_t) T * H);
    cudaStreamSynchronize(s);
    cudaMemcpy(x.data(), rows, x.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; ++t) {
        const std::string path = m.o.diag_dump + "/e." + std::string(tag) + "." + std::to_string(pos + t) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(x.data() + (size_t) t * H, sizeof(float), H, f);
            std::fclose(f);
        }
    }
}

void embed_rows(Model& m, const int32_t* tok, int T, cudaStream_t s, int64_t pos = -1) {
    const int H = m.g.n_embd;
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, T, H, m.ws.tmp, s);
    if (pos >= 0) dump_embedding_rows(m, "win", m.ws.tmp, T, pos, s);
    kernels::to_bf16(m.ws.tmp, m.ws.x, (int64_t) T * H, s);
}
void mmq_run(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = m.ws.bounds;
    p.ids = m.ws.iota;
    p.total_rows = mmq_tile(T);
    p.max_rows = mmq_tile(T);
    p.opt_rows = mmq_tile(T);
    p.dst = y;
    p.ld_dst = l.rows;
    m.mmq->run(p, s);
}
wg::Call wcall(const Linear& l, wg::Epilogue epi = wg::Epilogue::Store) {
    wg::Call c;
    c.fmt = l.type == kTypeF8 ? wg::Format::F8 : l.type == kTypeQ8P ? wg::Format::Q8 : wg::Format::Nvfp4;
    c.K = l.cols;
    c.epi = epi;
    return c;
}
wg::Matrix wmat(const Linear& l, float* y) {
    wg::Matrix w{(const uint8_t*) l.w, l.rows, l.scale, y, l.rows};
    w.row_scales = l.row_scales;
    return w;
}

// y [T][rows] = scale W x
void prod(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::Call c = wcall(l);
        c.m[0] = wmat(l, y);
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    mmq_run(m, l, xq, y, T, s);
    if (l.scale) kernels::scale_values(y, l.scale, (int64_t) T * l.rows, s);
}
// Several matrices of one input (x, readied in xq for `type`): one window gemm call when they all run there alike.
struct Out {
    const Linear* l;
    float* y;
};
void prod_group(Model& m, const float* x, const void* xq, int type, std::initializer_list<Out> outs, int T, cudaStream_t s) {
    bool one = on_wg(type) && outs.size() <= (size_t) wg::kMaxMatrices;
    for (const Out& o : outs) one = one && o.l->type == type && o.l->cols == outs.begin()->l->cols;
    if (one) {
        wg::Call c = wcall(*outs.begin()->l);
        c.n = 0;
        for (const Out& o : outs) c.m[c.n++] = wmat(*o.l, o.y);
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    for (const Out& o : outs) {
        if (o.l->type != type) xq = wact(m, x, type = o.l->type, o.l->cols, T, s);
        prod(m, *o.l, xq, o.y, T, s);
    }
}
// x [T][rows] += scale W y into the BF16 residual (the add in fp32, rounded once; in the window gemm's epilogue)
void prod_add(Model& m, const Linear& l, const void* yq, uint16_t* x, int T, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::Call c = wcall(l, wg::Epilogue::AddBf16);
        c.m[0] = wmat(l, nullptr);
        c.m[0].y16 = x;
        wg::gemm(c, yq, T, m.ws.w8, s);
        return;
    }
    mmq_run(m, l, yq, m.ws.tmp, T, s);
    kernels::add_scaled(x, m.ws.tmp, l.scale, (int64_t) T * l.rows, s);
}
// h [T][rows] = silu(s_g gate x) (s_u up x): one window gemm call with the SwiGLU epilogue, which can also leave h as the
// next product's bf16 rows (`h16`; h may then be null)
void prod_swiglu(Model& m, const Linear& gate, const Linear& up, const float* x, const void* xq, float* h, int T,
                 cudaStream_t s, void* h16 = nullptr) {
    if (gate.type == kTypeNvfp4Planes && up.type == gate.type) {
        wg::Call c = wcall(gate, wg::Epilogue::SwiGLU);
        c.n = 2;
        c.m[0] = wmat(gate, h);
        c.m[1] = wmat(up, nullptr);
        c.act_out = h16;
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    WindowScratch& b = m.ws;
    float* out = h ? h : b.h;
    if (on_wg(gate.type) || on_wg(up.type)) {   // products (their scales applied), then SwiGLU
        prod_group(m, x, xq, gate.type, {{&gate, b.g}, {&up, b.u}}, T, s);
        kernels::swiglu_scaled(b.g, b.u, nullptr, nullptr, out, T, gate.rows, gate.rows, s);
    } else {
        mmq_run(m, gate, xq, b.g, T, s);
        if (up.type != gate.type) xq = wact(m, x, up.type, up.cols, T, s);
        mmq_run(m, up, xq, b.u, T, s);
        kernels::swiglu_scaled(b.g, b.u, gate.scale, up.scale, out, T, gate.rows, gate.rows, s);
    }
    if (h16) wg::pack(out, gate.rows, gate.rows, T, h16, s);
}

// y [T][rows] = W . x from chunk_act's activations: on MMQ, or for F8 and NVFP4 planes on the FP8 / FP4 tensor cores with
// the tensor scale applied
void gemm(Model& m, const Linear& l, float* y, int T, cudaStream_t s) {
    const void* xq = m.cs.xq;
    if (l.type == kTypeF8) {
        prefill::fp8::gemm((const uint8_t*) l.w, l.rows, l.cols, l.scale, xq, T, y, l.rows, prefill::fp8::Epilogue::Store, s);
        return;
    }
    if (l.type == kTypeNvfp4Planes) {
        prefill::fp4_dense::product(l.w, l.scale, l.rows, l.cols, m.cs.a4, m.cs.gs, T, y, l.rows, false, s);
        return;
    }
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = m.cs.bounds;
    p.ids = m.cs.iota;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = l.rows;
    m.mmq_chunk->run(p, s);
}

// a prompt chunk's FP32 rows x readied for products of `type`: E4M3 (a scale per row) or MMQ's blocks in cs.xq; for NVFP4
// planes W4A4, E2M1 with a UE4M3 scale per 16 values against a per-row FP32 scale, in cs.a4 and cs.gs
void chunk_act(Model& m, const float* x, int type, int64_t cols, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    if (type == kTypeF8) prefill::fp8::quantize(x, T, cols, cols, b.xq, s);
    else if (type == kTypeNvfp4Planes) prefill::fp4_dense::quantize(x, T, cols, cols, b.a4, b.gs, s);
    else prefill::mmq::quantize(x, nullptr, b.xq, type, cols, cols, T, s);
}

// rope positions [T][3] of cells pos.. for text rows
void text_positions(std::vector<int32_t>& p3, int T, int64_t pos, int64_t delta) {
    p3.resize((size_t) T * 3);
    for (int t = 0; t < T; ++t) p3[(size_t) t * 3] = p3[(size_t) t * 3 + 1] = p3[(size_t) t * 3 + 2] = (int32_t) (pos + t + delta);
}

// ---- decode window layers: the residual rows are m.ws.x

// the gated attention output's product: gate, ready and add into the residual rows (on the window gemm the attention
// merge left the gated bf16 rows in m.ws.xq)
void win_attn_out(Model& m, const Layer& L, int T, cudaStream_t s, bool k8v5 = false) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const void* yq;
    if (on_wg(L.o.type) && !k8v5) {   // K8V5's merge cannot gate (the rows are rotated): the gate runs below
        yq = b.xq;
    } else {
        kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s);
        yq = wact(m, b.ag, L.o.type, (int64_t) g.n_head * g.head_dim, T, s);
    }
    prod_add(m, L.o, yq, b.x, T, s);
}

// a GDN layer's recurrence arguments but its rows and state (the window's: the qkv rows, b.xn, b.z in, b.y out)
kernels::DecRecArgs gdn_args(Model& m, const Layer& L) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    kernels::DecRecArgs a;
    a.conv_w = L.conv;
    a.x = b.xn;
    a.w_alpha = L.w_ab;
    a.w_beta = L.w_ab + (size_t) g.gdn_v_heads * H;
    a.dt = L.dt;
    a.ssm_a = L.ssm_a;
    a.z = b.z;
    a.gamma = L.gamma;
    a.yq = b.x8;   // its q8_1 rows go unread
    a.y = b.y;
    a.C = g.conv_channels();
    a.n_embd = H;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.eps = g.eps;
    a.early_trigger = true;   // the out projection stages its weights while the recurrence runs
    a.gate_act = g.gdn_gate;
    return a;
}

// the next window waits for every GDN commit since the last one (they read the window scratch's GDN rows it writes)
void rec_wait(Model& m, cudaStream_t s) {
    for (size_t i = 0; i < m.commit_n; ++i) cudaStreamWaitEvent(s, m.commit_ev[i], 0);
    m.commit_n = 0;
}

// the drafter's fp16 cache: its cells' stride (a pooled session's range)
kernels::KvInt8 mtp_cells(const SessionState& st) {
    kernels::KvInt8 q;
    q.cs = st.pooled.stride();
    return q;
}

void win_attn(Model& m, const Layer& L, uint16_t* kc, uint16_t* vc, int T, int64_t pos, cudaStream_t s,
              kernels::KvInt8 q8 = {}, kernels::KvFar far_kv = {}, const uint32_t* tree_mask = nullptr,
              const int32_t* pos0_dev = nullptr, const int32_t* pos_dev = nullptr) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, T, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, T, s);
    {   // DIAGNOSTIC: the window's position base (pos) and its cell base (b.pos0) must agree, or the rows are
        // written to one cell range while their positions point at another: the content shifts by the
        // difference (the first row furthest, a special at the tail not at all).
        int32_t c0h = -1;
        cudaMemcpy(&c0h, b.pos0, sizeof c0h, cudaMemcpyDeviceToHost);
        if (getenv("BASALT_DEBUG_CELL_BASE")) {
            basalt::log::info("basalt", "prompt KV: the positions start at %lld, the cells at %d (T=%d)",
                              (long long) pos, (int) c0h, (int) T);
        }
    }
    const int32_t* cells = pos0_dev ? pos0_dev : b.pos0;   // the window's own cell base (the drafter's is its own)
    const int32_t* wpos = pos_dev ? pos_dev : b.pos;       // and its own positions (the drafter's are its own)
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, wpos, T, g.n_head, g.n_kv, b.qo, kc, vc,
                             pos, s, 256, true, 0, cells, q8, far_kv);
    // K8V5 stores V rotated: the merge cannot gate, so the output is rotated back here and the gate runs in the epilogue.
    // The MTP drafter's own cache is fp16 and takes no part in this.
    const bool k5 = q8.k8v5;
    const bool gated = on_wg(L.o.type) && !k5;
    kernels::gqa_decode_attn(b.qo, kc, vc, g.n_head, g.n_kv, pos, T, b.attn, m.o.max_context, gated ? nullptr : b.ao, s, cells, q8,
                             gated ? b.qfull : nullptr, gated ? (uint16_t*) b.xq : nullptr, far_kv);
    dump_attn_q(m, "win", b.qo, T, pos, s);
    if (k5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
    win_attn_out(m, L, T, s, k5);
}

void win_gdn(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s, const int32_t* tree_parent = nullptr) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, T, g.eps, s);
    float* qkv = b.rec_qkv + (size_t) gi * kBatch * C;   // a lone window's rows from row 0 (rec_row)
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, qkv}, {&L.z, b.z}}, T, s);
    kernels::DecRecArgs a = gdn_args(m, L);
    a.state = st.gdn + (size_t) gi * st.gdn_floats;
    a.qkv = qkv;
    a.h = b.rec_h + (size_t) gi * kBatch * C;
    a.gate = b.rec_gate + (size_t) gi * kBatch * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) gi * kBatch * g.gdn_v_heads;
    a.tree_parent = tree_parent;
    if (on_wg(L.out.type)) a.y16 = (uint16_t*) b.xq;   // the out product's rows
    if (T == 1 && st.gdn_alt) a.state_out = st.gdn_alt + (size_t) gi * st.gdn_floats;   // the state after the row
    kernels::dec_gdn_rec(a, T, s);
    // A tier's window reads its picks back to the host (the CPU pool computes the experts the card does not hold),
    // and a host readback cannot be captured: the capture fails on the sync and the error surfaces later, at an
    // unrelated kernel.  So a tiered model's window is launched, not captured.
    if (m.tier) {
        window_body(m, st, T, pos);
        dump_window_rows(m, T, pos, s);
        return cuda_ok("dense window", err);
    }
    if (!split) {
        window_body(m, st, T, pos, tree);
        if (!cuda_ok("dense window", err)) return false;
    }
    cudaGraph_t graph = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed); e != cudaSuccess)
        return cuda_fail("dense window capture", e);
    window_body(m, st, T, pos, tree);
    const cudaError_t ec = cudaStreamEndCapture(s, &graph);
    const cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&wg, graph, 0) : ec;
    if (ei != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        wg = nullptr;
        return cuda_fail("dense window capture", ei);
    }
    cudaGraphDestroy(graph);
    if (split) {
        if (const cudaError_t e = cudaGraphLaunch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
    }
    return cuda_ok("dense window", err);
}

// The split's flags lowered for the next window: both cards are past the last one's (the main card's stream has met the
// second card's flag, and the second card met the main card's before raising it).
void lower_flags(SplitHand& h) {
    volatile uint32_t* f = h.flag;
    f[0] = 0;
    f[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

}  // namespace

bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree) {
    if (m.split) {   // the later cards' graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        const core::OnDevice on(m.split_dev);
        if (!forward_window(*m.split_model, *st.peer, nullptr, T, pos, pos3, err, tree)) return false;
    }
    return launch_window(m, st, tokens, T, pos, pos3, err, tree);
}

namespace {

// ---- a batch window: the rows of several sessions packed (m.ws.x), the sequence-bound steps per segment

int32_t* batch_pos0(Model& m) { return reinterpret_cast<int32_t*>(reinterpret_cast<char*>(m.ws.btab) + offsetof(BatchTable, pos0)); }

// The caches a segment's attention reads: its session's cells of attention layer `ai`, or (ai < 0) its MTP drafter's.
struct SegCaches {
    uint16_t *kc = nullptr, *vc = nullptr;
    kernels::KvInt8 q8;
    kernels::KvFar far_kv;
};
SegCaches seg_caches(SessionState& st, int ai) {
    if (ai < 0) return {st.mtp_kc, st.mtp_vc, mtp_cells(st), {}};
    return {st.kc[(size_t) ai], st.vc[(size_t) ai], st.kq[(size_t) ai], st.far_kv[(size_t) ai]};
}

void batch_attn(Model& m, const Layer& L, int ai, const BatchSeg* segs, int S, int rows, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, rows, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, rows, s);
    // every segment's queries and cache cells in one launch, then every segment's attention in one launch
    int row = 0;
    kernels::GqaSeg as[kBatch];
    kernels::PrepSegs ps;
    ps.n = S;
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        const int32_t* p0 = batch_pos0(m) + k;
        const SegCaches c = seg_caches(st, ai);
        ps.row0[k + 1] = row + T;
        ps.kc[k] = c.kc;
        ps.vc[k] = c.vc;
        ps.cell0[k] = p0;
        ps.q8[k] = c.q8;
        ps.far_kv[k] = c.far_kv;
        as[k].T = T;
        as[k].k_cache = c.kc;
        as[k].v_cache = c.vc;
        as[k].pos0 = segs[k].pos;
        as[k].pos_dev = p0;
        as[k].q8 = c.q8;
        as[k].far_kv = c.far_kv;
        as[k].tree_mask = segs[k].tree ? segs[k].tree->mask : nullptr;
        row += T;
    }
    kernels::attn_qk_prepare_segs(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, g.n_head, g.n_kv, b.qo, ps, s);
    const bool k5 = ai >= 0 && m.o.kv_k8v5;   // the MTP drafter's own cache is fp16
    const bool gated = on_wg(L.o.type) && !k5;
    kernels::gqa_decode_attn_segs(b.qo, g.n_head, g.n_kv, as, S, b.attn, m.o.max_context, gated ? nullptr : b.ao, s,
                                  gated ? b.qfull : nullptr, gated ? (uint16_t*) b.xq : nullptr);
    dump_attn_q(m, "win", b.qo, rows, segs[0].pos, s);
    if (k5) kernels::kv8_rotate_rows(b.ao, (int64_t) rows * g.n_head, s);
    win_attn_out(m, L, rows, s, k5);
}

void batch_gdn(Model& m, const Layer& L, int gi, const BatchSeg* segs, int S, int rows, int max_n, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, rows, g.eps, s);
    kernels::DecRecArgs a = gdn_args(m, L);
    a.qkv = b.rq;
    a.single_in_place = true;   // a one-row segment's state goes straight back (stage_batch marks its session)
    // the gates once per row and head (they read b.xn only), beside the qkv/z product
    cudaEventRecord(m.gate_fork, s);
    cudaStreamWaitEvent(m.gate_side, m.gate_fork, 0);
    {
        kernels::PdlScope p(true, true);
        kernels::dec_gdn_gates(a, rows, b.gab, m.gate_side);
    }
    cudaEventRecord(m.gate_join, m.gate_side);
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, b.rq}, {&L.z, b.z}}, rows, s);
    cudaStreamWaitEvent(s, m.gate_join, 0);
    // the raw output in b.y, normed there in place when the out product reads fp32 rows
    a.o = b.y;
    if (on_wg(L.out.type)) { a.y16 = (uint16_t*) b.xq; a.y = nullptr; }
    // a block row a segment, its GDN rows straight into its session's store (the commit's)
    // in a graph the recurrence still starts early behind the product (its edge from the gates is programmatic too,
    // and it reads them after its wait); launched directly it follows the join the plain way
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    {
        kernels::PdlScope p(true, cap != cudaStreamCaptureStatusActive);
        kernels::dec_gdn_rec_seg_split(a, b.btab->first, (size_t) gi * segs[0].st->gdn_floats, S, max_n, rows, s,
                                       b.btab->sdst, (size_t) gi * kBatch * C, (size_t) gi * kBatch * g.gdn_v_heads, b.gab);
    }
    prod_add(m, L.out, on_wg(L.out.type) ? b.xq : wact(m, b.y, L.out.type, g.value_width(), rows, s), b.x, rows, s);
}

}  // namespace

// The batch window's work on the device, all of it from device inputs (tokens, positions, the segment table), so it can be
// captured once per composition (the sessions and their row counts) and replayed at any positions.
void batch_body(Model& m, const BatchSeg* segs, int S) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    const int H = g.n_embd;
    int rows = 0, max_n = 1;
    for (int k = 0; k < S; ++k) {
        rows += segs[k].T;
        max_n = std::max(max_n, segs[k].T);
    }
    const Weights& w = m.wd;
    {
        kernels::PdlScope pdl(true);
        if (m.lb == 0) embed_rows(m, b.tok, rows, s);
        // the block drafter's features packed in b.dacc until every session has its own
        window_layers(m, rows, b.dacc, [&](int il) {
            const Layer& L = w.layers[(size_t) il];
            if (L.kind == Mixer::Gdn) batch_gdn(m, L, m.gdn_index[(size_t) il], segs, S, rows, max_n, s);
            else batch_attn(m, L, m.attn_index[(size_t) il], segs, S, rows, s);
            win_ffn(m, L, rows, s);
        }, s);
        if (m.lb > 0) return;   // the second card of a split has no head
        bool need_xn = !on_wg(w.head.type);
        for (int k = 0; k < S && !need_xn; ++k) need_xn = segs[k].st->hid != nullptr;
        prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, rows, g.eps, s), b.hl, rows, s);
    }
    int row = 0;
    for (int k = 0; k < S; row += segs[k++].T) {
        SessionState& st = *segs[k].st;
        const size_t T = (size_t) segs[k].T;
        if (m.o.drafter == Drafter::Block)
            cudaMemcpyAsync(st.dacc, b.dacc + (size_t) row * H, T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        if (st.hid)   // the drafter's
            cudaMemcpyAsync(st.hid, b.xn + (size_t) row * H, T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(st.logits, b.hl + (size_t) row * g.n_vocab, T * g.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }
}

void stage_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    int rows = 0;
    BatchTable tab{};
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        st.alt_ready = false;   // the batch recurrence leaves its state to the commit, but a one-row segment's
        st.state_written = T == 1 && m.n_gdn > 0;   // state, which it writes in place (the commit keeps the conv history)
        tab.pos0[k] = (int32_t) segs[k].pos;
        tab.first[k] = {st.gdn, rows, 0, T, T, k, (int32_t) segs[k].pos, segs[k].tree ? segs[k].tree->parent : nullptr};
        const size_t C = (size_t) m.g.conv_channels(), HV = (size_t) m.g.gdn_v_heads;
        if (m.n_gdn > 0) tab.sdst[k] = {b.rec_qkv + rows * C, b.rec_h + rows * C, b.rec_gate + rows * HV, b.rec_beta + rows * HV};
        st.rec_row = rows;
        rows += T;
    }
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.btab, &tab, sizeof tab, cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) rows * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

namespace {

// One card of a layer split's batch window (forward_batch); `tokens` null on the second card. Only captured, as
// launch_window's: each card's graph by composition in its model's batch.
bool launch_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    const cudaStream_t s = segs[0].st->stream;
    stage_batch(m, segs, S, tokens, pos3);
    model::GraphLru<core::CapturedGraph>::Key key;
    for (int k = 0; k < S; ++k) key.insert(key.end(), {(uint64_t) (uintptr_t) segs[k].st, (uint64_t) segs[k].T});
    if (core::CapturedGraph* g = m.batch.graphs.find(key)) {
        if (!g->launch(s, err)) return false;
        return cuda_ok("dense batch window", err);
    }
    core::CapturedGraph g;
    if (!g.begin(s, err)) return false;
    batch_body(m, segs, S);
    if (!g.end(s, err)) return false;
    if (!m.batch.graphs.insert(std::move(key), std::move(g)).launch(s, err)) return false;
    return cuda_ok("dense batch window", err);
}

}  // namespace

bool forward_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    if (m.split) {   // the later cards' sessions, their graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        std::vector<BatchSeg> ps((size_t) S);
        for (int k = 0; k < S; ++k) ps[(size_t) k] = {segs[k].st->peer.get(), segs[k].T, segs[k].pos};
        const core::OnDevice on(m.split_dev);
        if (!forward_batch(*m.split_model, ps.data(), S, nullptr, pos3, err)) return false;
    }
    return launch_batch(m, segs, S, tokens, pos3, err);
}

void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    const int32_t own[2] = {0, T};
    cudaMemcpyAsync(b.bounds, bounds ? bounds : own, sizeof own, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (tokens == nullptr && rows == nullptr) return;   // the residual is placed by the caller
    // the chunk's input rows in FP32 (tmp), then the BF16 residual (the BF16 embedding rows exactly)
    if (rows != nullptr) {
        cudaMemcpyAsync(b.tmp, rows, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, s);
    } else {
        cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, T, H, b.tmp, s);
        dump_embedding_rows(m, "chk", b.tmp, T, pos3 ? pos3[0] : -1, s);
    }
    kernels::to_bf16(b.tmp, residual(b), (int64_t) T * H, s);
    // the drafter's history needs the chunk's inputs: its next-token embeddings are the chunk's own rows 1..T-1
    if (st.mtp_kc != nullptr) cudaMemcpyAsync(b.cat, b.tmp, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

// --diag-dump: one file per (layer, row) with that row's hidden state, so two prompt lengths can be
// compared row by row.  A causal layer's row i does not depend on the rows after it, so the SAME
// prompt's first i rows must produce the same hidden states whether the prompt was i+1 rows long or
// longer.  That is the self-consistency a prompt-length-dependent fault breaks.
void dump_layer(Model& m, int layer, int T, int64_t pos, cudaStream_t s) {
    const int H = m.g.n_embd;
    const uint16_t* x = residual(m.cs);
    // the residual is BF16, so the dump converts it to FP32 the same way the next layer reads it
    std::vector<uint16_t> xb((size_t) T * H);
    std::vector<float> h((size_t) T * H);
    cudaStreamSynchronize(s);
    cudaMemcpy(xb.data(), x, xb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < xb.size(); ++i) h[i] = basalt::kernels::f32_from_f16(xb[i]);
    for (int t = 0; t < T; ++t) {
        const std::string path = m.o.diag_dump + "/l." + std::to_string(layer) + "." +
                                 std::to_string(pos + t) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data() + (size_t) t * H, sizeof(float), H, f);
            std::fclose(f);
        }
    }
}

void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps, bool read_last) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    const cudaStream_t s = st.stream;
    // A chunk gives no logits (a prompt's last token runs as a decode window), so the last layer's rows are read only by
    // a drafter: the MTP history takes every row's final hidden state, a block drafter the rows of its target layers.
    // When neither reads them, the last layer leaves only what the session keeps: an attention layer its cells; its FFN
    // is not run.
    const bool last_read = read_last || st.mtp_kc != nullptr ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(), g.n_layers - 1) !=
                                        taps->target_layers.end());
    // K/V streaming: the next attention layer that attends gets its earlier far cells staged meanwhile
    const auto prefetch_from = [&](int il0) {
        if (m.stage.at >= pos) return;
        for (int j = il0; j < l1; ++j)
            if (w.layers[(size_t) j].kind == Mixer::Attention) {
                if (j < g.n_layers - 1 || last_read) stage_prefetch(m, st.far_kv[(size_t) m.attn_index[(size_t) j]], pos, s);
                return;
            }
    };
    prefetch_from(l0);
    size_t next_target = 0;
    if (taps)
        while (next_target < taps->target_layers.size() && taps->target_layers[next_target] < l0) ++next_target;
    for (int il = l0; il < l1; ++il) {
        const Layer& L = w.layers[(size_t) il];
        const bool unread = il == g.n_layers - 1 && !last_read;
        if (L.kind == Mixer::Gdn) {
            chunk_gdn(m, st, L, m.gdn_index[(size_t) il], T, s);
        } else {
            const int ai = m.attn_index[(size_t) il];
            chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], unread, st.far_kv[(size_t) ai]);
            if (!unread) prefetch_from(il + 1);
        }
        if (unread) break;
        chunk_ffn(m, L, T, s);
        if (taps && next_target < taps->target_layers.size() && taps->target_layers[next_target] == il)
            chunk_tap(m, st, T, *taps, next_target++);
        // --diag-dump: each layer's output rows, so a prompt's rows can be compared across two prompt
        // lengths.  A causal layer's row i must be the SAME whether the prompt had i+1 rows or more:
        // that self-consistency is what a prompt-length-dependent fault breaks, and it needs no
        // reference model.
        if (!m.o.diag_dump.empty()) dump_layer(m, il, T, pos, s);
    }
}

void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j) {
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    const Linear& fc = taps.fc[j];
    kernels::to_f32(residual(b), b.xn, (int64_t) T * H, s);   // the target layer's rows for the drafter's fc
    chunk_act(m, b.xn, fc.type, H, T, s);
    gemm(m, fc, j == 0 ? b.dacc : b.tmp, T, s);
    if (j > 0) kernels::add_scaled(b.dacc, b.tmp, nullptr, (int64_t) T * H, s);
}

void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos) {
    const BlockDrafter& bd = m.w.dflash;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    kernels::rms_norm_rows(dacc, bd.hidden_norm, b.xn, n, H, bd.eps, s);
    chunk_act(m, b.xn, bd.layers[0].k.type, H, n, s);
    std::vector<int32_t> p3;
    text_positions(p3, n, pos, 0);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::RopeSpec rope = block_rope(bd);
    for (size_t l = 0; l < bd.layers.size(); ++l) {
        const BlockDrafter::Layer& D = bd.layers[l];
        gemm(m, D.k, b.k, n, s);
        gemm(m, D.v, b.v, n, s);
        kernels::attn_qk_prepare(nullptr, b.k, b.v, nullptr, D.k_norm, bd.eps, rope, b.pos, n, 0, bd.n_kv, nullptr,
                                 st.dk[l], st.dv[l], pos, s, bd.head_dim, false, st.dctx_cap);
    }
}

bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    if (m.o.drafter == Drafter::Block) block_ctx_chunk(m, st, b.dacc, T, pos);   // the chunk's rows become its context
    if (!cuda_ok("dense chunk", err)) return false;
    if (st.mtp_kc == nullptr) return true;
    // the drafter's pairs (main's normed row at cell c, the input row at c + 1): the waiting tail first
    kernels::rms_norm_rows(residual(b), w.out_norm, b.hn + H, T, H, g.eps, s);
    const bool tail = st.tail_cell == pos - 1 && pos > 0;
    const int32_t prev_tail[3] = {st.tail_pos3[0], st.tail_pos3[1], st.tail_pos3[2]};
    if (tail) cudaMemcpyAsync(b.hn, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(st.tail, b.hn + (size_t) T * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    st.tail_cell = pos + T - 1;
    if (pos3 != nullptr) {
        const int32_t* last = pos3 + (size_t) (T - 1) * 3;
        st.tail_pos3[0] = last[0];
        st.tail_pos3[1] = last[1];
        st.tail_pos3[2] = last[2];
    } else {
        st.tail_pos3[0] = st.tail_pos3[1] = st.tail_pos3[2] = (int32_t) (pos + T - 1 + st.rope_delta);
    }
    // the embeddings moved past the normed rows: emb rows [T][H] at b.cat, normed rows at b.hn (+H when no tail)
    const int n = tail ? T : T - 1;
    if (n <= 0) return true;
    std::vector<int32_t> mtp_pos3;
    if (pos3 != nullptr) {
        mtp_pos3.resize((size_t) n * 3);
        size_t dst = 0;
        if (tail) {
            mtp_pos3[0] = prev_tail[0];
            mtp_pos3[1] = prev_tail[1];
            mtp_pos3[2] = prev_tail[2];
            dst = 3;
        }
        if (T > 1) std::copy(pos3, pos3 + (size_t) (T - 1) * 3, mtp_pos3.data() + dst);
    }
    return mtp_chunk(m, st, tail ? b.hn : b.hn + H, nullptr, tail ? b.cat : b.cat + H, n, tail ? pos - 1 : pos, err,
                     pos3 != nullptr ? mtp_pos3.data() : nullptr);
}

bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err, bool paced) {
    if (m.split) return split_chunk(m, st, tokens, rows, T, pos, pos3, err);
    if (!m.ensure_chunk(err)) return false;
    chunk_start(m, st, tokens, rows, T, pos3);
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    if (!paced) {
        chunk_layers(m, st, T, pos, 0, m.g.n_layers, taps);
    } else {
        constexpr int kSlice = 2;   // layers a slice launches
        for (int l0 = 0, i = 0; l0 < m.g.n_layers; l0 += kSlice, ++i) {
            if (i >= 2) cudaEventSynchronize(m.pace[i % 2]);   // the slice before the last has run
            // the slice's share of the step budget: its rows times its part of the layers
            const int64_t cost = ((int64_t) T * std::min(kSlice, m.g.n_layers - l0) + m.g.n_layers - 1) / m.g.n_layers;
            model::beside_take(cost);
            chunk_layers(m, st, T, pos, l0, std::min(m.g.n_layers, l0 + kSlice), taps);
            cudaEventRecord(m.pace[i % 2], st.stream);
        }
    }
    return chunk_finish(m, st, T, pos, err, pos3);
}

bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err) {
    if (n <= 0 || n > kWindow) {
        err = "block drafter context: invalid row count";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    int32_t p3[kWindow * 3];
    for (int t = 0; t < n; ++t) p3[t * 3] = p3[t * 3 + 1] = p3[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(b.bpos, p3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    bool all_wg = on_wg(bd.layers[0].k.type);
    for (const BlockDrafter::Layer& D : bd.layers)
        all_wg = all_wg && D.k.type == bd.layers[0].k.type && D.v.type == bd.layers[0].k.type;
    const kernels::RopeSpec rope = block_rope(bd);
    auto run_body = [&]() {
        kernels::PdlScope pdl(true, true);
        const void* xq = wnorm(m, st.dacc, bd.hidden_norm, all_wg ? nullptr : b.xn, bd.layers[0].k.type, H, n, bd.eps, s);
        for (size_t l = 0; l < bd.layers.size(); ++l) {
            const BlockDrafter::Layer& D = bd.layers[l];
            prod_group(m, all_wg ? nullptr : b.xn, xq, D.k.type, {{&D.k, b.bk}, {&D.v, b.bv}}, n, s);
            kernels::attn_qk_prepare(nullptr, b.bk, b.bv, nullptr, D.k_norm, bd.eps, rope, b.bpos, n, 0, bd.n_kv, nullptr,
                                     st.dk[l], st.dv[l], pos, s, bd.head_dim, false, st.dctx_cap, b.pos0);
        }
    };
    cudaGraphExec_t& ge = st.bctx_wg[n];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter context graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("block drafter context", err);
    }
    run_body();
    if (!cuda_ok("block drafter context", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        run_body();
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
            cudaGraphDestroy(graph);
        } else {
            if (graph) cudaGraphDestroy(graph);
            ge = nullptr;
        }
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter context", err);
}

bool block_draft(Model& m, SessionState& st, int32_t anchor, int64_t pos, int width, std::string& err) {
    SessionState* sts[1] = {&st};
    return block_draft_batch(m, sts, &anchor, &pos, &width, 1, err);
}

bool block_draft_batch(Model& m, SessionState* const* sts, const int32_t* anchors, const int64_t* pos, const int* widths, int S,
                       std::string& err, cudaStream_t stream) {
    if (S < 1 || S > kBatch) {
        err = "block drafter: a batch of " + std::to_string(S) + " sessions";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = stream ? stream : sts[0]->stream;
    const int H = g.n_embd, AQ = bd.n_head * bd.head_dim, KV = bd.n_kv * bd.head_dim;
    const bool has_conv = bd.conv_group > 0;
    const int groups = has_conv ? H / bd.conv_group : 0;
    // session k's rows: r0[k] .. r0[k] + widths[k] - 1
    int r0[kBatch + 1] = {};
    for (int k = 0; k < S; ++k) {
        if (widths[k] < bd.block || widths[k] > kWindow) {
            err = "block drafter: a block of " + std::to_string(widths[k]) + " rows";
            return false;
        }
        r0[k + 1] = r0[k] + widths[k];
    }
    const int R = r0[S];
    if (R > kBatch) {
        err = "block drafter: a batch of " + std::to_string(R) + " rows";
        return false;
    }
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    // each block: its anchor, then mask tokens, at positions pos ..
    int32_t tok[kBatch];
    int32_t p3[kBatch * 3];
    for (int k = 0; k < S; ++k) {
        tok[r0[k]] = anchors[k];
        for (int i = 1; i < widths[k]; ++i) tok[r0[k] + i] = bd.mask_id;
        for (int i = 0; i < widths[k]; ++i) {
            int32_t* q = &p3[(r0[k] + i) * 3];
            q[0] = q[1] = q[2] = (int32_t) (pos[k] + i);
        }
        cudaMemcpyAsync(sts[k]->win_tok, &tok[r0[k]], sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    const int32_t bounds[2] = {0, R};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.tok, tok, (size_t) R * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.bpos, p3, (size_t) R * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const bool use_tree0 = S == 1 && bd.sel_u_scale != nullptr && sts[0]->dtree != nullptr && sts[0]->dgreedy;
    const bool can_capture = S == 1 && on_wg(m.w.head.type) && bd.window >= m.o.max_context && sts[0]->dctx_from == 0 &&
                             widths[0] == bd.block && sts[0]->dtemp == 0.0f;
    if (can_capture) {
        const int32_t first[2] = {(int32_t) pos[0], 0};
        cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    }
    auto run_body = [&](bool captured) {
    kernels::PdlScope pdl(true, true);   // after the uploads: each product stages its weights during the kernel before
    embed_rows(m, b.tok, R, s);
    const kernels::RopeSpec rope = block_rope(bd);
    // the dynamic convolution runs along each block's own rows into b.bh
    kernels::WindowSegs wsegs;
    wsegs.n = S;
    for (int k = 0; k <= S; ++k) wsegs.row0[k] = r0[k];
    const auto conv = [&](const float* x, const float* dyn, int64_t ld_dyn, const float* base) {
        kernels::dyn_conv2(x, dyn, ld_dyn, base, b.bh, R, H, bd.conv_group, s, &wsegs);
    };
    for (size_t l = 0; l < bd.layers.size(); ++l) {
        const BlockDrafter::Layer& D = bd.layers[l];
        // attention, optionally through the dynamic convolution (DFlash 2)
        if (has_conv) {
            prod(m, D.conv_a, wnorm(m, b.x, D.attn_norm, b.xn, D.conv_a.type, H, R, bd.eps, s), b.dyn, R, s);
            conv(b.xn, b.dyn, D.conv_a.rows, D.base_a);
            prod_group(m, b.bh, wact(m, b.bh, D.q.type, H, R, s), D.q.type, {{&D.q, b.bq}, {&D.k, b.bk}, {&D.v, b.bv}}, R, s);
        } else {
            const void* aq = wnorm(m, b.x, D.attn_norm, b.xn, D.q.type, H, R, bd.eps, s);
            prod_group(m, b.xn, aq, D.q.type, {{&D.q, b.bq}, {&D.k, b.bk}, {&D.v, b.bv}}, R, s);
        }
        kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
        int64_t cells = 0;
        for (int k = 0; k < S; ++k) {
            SessionState& st = *sts[k];
            const size_t q0 = (size_t) r0[k];
            const int B = widths[k];
            kernels::attn_qk_prepare(b.bq + q0 * AQ, b.bk + q0 * KV, b.bv + q0 * KV, D.q_norm, D.k_norm, bd.eps, rope,
                                     b.bpos + q0 * 3, B, bd.n_head, bd.n_kv, b.bqo + q0 * AQ, st.dk[l], st.dv[l], pos[k], s,
                                     bd.head_dim, false, st.dctx_cap, captured ? b.pos0 : nullptr);
            gs[k].k_cache = st.dk[l];
            gs[k].v_cache = st.dv[l];
            gs[k].pos0 = pos[k];
            gs[k].T = B;
            gs[k].hi = pos[k] + B;
            gs[k].window = bd.window;
            gs[k].cap = st.dctx_cap;
            gs[k].min_pos = std::clamp<int64_t>(st.dctx_from, 0, pos[k]);   // context below dctx_from is gone
            gs[k].pos_dev = captured ? b.pos0 : nullptr;
            cells = std::max<int64_t>(cells, st.dctx_cap);
        }
        // every block's attention in one launch (a drafter's rows: the launch shape may differ from a lone block's)
        kernels::gqa_window_attn_segs(b.bqo, bd.n_head, bd.n_kv, bd.head_dim, gs, S, b.battn, cells, b.bao, s, true);
        prod(m, D.o, wact(m, b.bao, D.o.type, AQ, R, s), b.tmp, R, s);
        if (has_conv) {
            conv(b.tmp, b.dyn + 2 * groups, D.conv_a.rows, D.base_a + 2 * H);
            kernels::add_scaled(b.x, b.bh, nullptr, (int64_t) R * H, s);
        } else {
            kernels::add_scaled(b.x, b.tmp, nullptr, (int64_t) R * H, s);
        }
        // the FFN, likewise
        if (has_conv) {
            prod(m, D.conv_f, wnorm(m, b.x, D.ffn_norm, b.xn, D.conv_f.type, H, R, bd.eps, s), b.dyn, R, s);
            conv(b.xn, b.dyn, D.conv_f.rows, D.base_f);
            prod_swiglu(m, D.gate, D.up, b.bh, wact(m, b.bh, D.gate.type, H, R, s), b.h, R, s);
        } else {
            const void* fq = wnorm(m, b.x, D.ffn_norm, b.xn, D.gate.type, H, R, bd.eps, s);
            prod_swiglu(m, D.gate, D.up, b.xn, fq, b.h, R, s);
        }
        prod(m, D.down, wact(m, b.h, D.down.type, D.gate.rows, R, s), b.tmp, R, s);
        if (has_conv) {
            conv(b.tmp, b.dyn + 2 * groups, D.conv_f.rows, D.base_f + 2 * H);
            kernels::add_scaled(b.x, b.bh, nullptr, (int64_t) R * H, s);
        } else {
            kernels::add_scaled(b.x, b.tmp, nullptr, (int64_t) R * H, s);
        }
    }
    // slots 1 .. B-1 of each block: the head's candidates, then one path through them
    // the head over the vocabulary's first rows only (a BPE vocabulary's ids run roughly by frequency): its picks there
    // for a lone block, skip its unused anchor row 0 through the head and selector
    const bool skip0 = S == 1;
    const int Rh = skip0 ? R - 1 : R;
    const bool head_wg = on_wg(m.w.head.type);
    if (!head_wg && skip0) {
        const int32_t hb[2] = {0, Rh};
        cudaMemcpyAsync(b.bounds, hb, sizeof hb, cudaMemcpyHostToDevice, s);
    }
    const int64_t nv = draft_vocab(m);
    const void* hq = wnorm(m, skip0 ? b.x + (size_t) H : b.x, bd.norm, head_wg ? nullptr : b.xn, m.w.head.type, H, Rh, bd.eps, s);
    if (nv < g.n_vocab) {
        const Linear& hd = m.w.head;   // its first nv rows: F8 rows (and their scales) lead; planes keep the whole scale plane
        wg::Call c = wcall(hd);
        c.m[0] = wmat(hd, b.hl);
        c.m[0].rows = c.m[0].ld_y = nv;
        if (hd.type == kTypeNvfp4Planes) c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
        wg::gemm(c, hq, Rh, m.ws.w8, s);
    } else {
        prod(m, m.w.head, hq, b.hl, Rh, s);
    }
    {   // the selector's projection of every row (BF16 weights) on the window gemm; wnorm already packed b.xq when head_wg
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.m[0] = {(const uint8_t*) bd.sel_h, bd.rank, nullptr, b.bsel, bd.rank};
        if (!head_wg) wg::pack(b.xn, H, H, Rh, b.xq, s);
        wg::gemm(c, b.xq, Rh, m.ws.w8, s);
    }
    for (int k = 0; k < S; ++k) {
        const size_t q0 = (size_t) r0[k];
        const size_t h0 = skip0 ? 0 : q0 + 1;
        const int B = widths[k];
        kernels::row_logprobs(b.hl + h0 * (size_t) nv, B - 1, nv, b.tok + q0 + 1, bd.top_k, b.blp, b.lp_scratch, s);
        if (bd.sel_u_scale != nullptr && sts[k]->dtree != nullptr && sts[k]->dgreedy) {
            kernels::candidate_tree(b.blp, kernels::kLogprobStride, bd.top_k, b.bsel + h0 * (size_t) bd.rank, bd.pred,
                                    bd.succ, bd.rank, sts[k]->win_tok, B - 1, std::clamp(m.o.spec, 2, kWindow), sts[k]->dtree, s, bd.sel_u_scale,
                                    bd.sel_c_scale);
        } else {
            kernels::CandidateDraw draw;
            draw.temperature = sts[k]->dtemp;
            draw.seed = sts[k]->dseed;
            draw.pos0 = pos[k] + 1;
            draw.q_ids = sts[k]->dq_ids;
            draw.q_p = sts[k]->dq_p;
            kernels::candidate_path(b.blp, kernels::kLogprobStride, bd.top_k, b.bsel + h0 * (size_t) bd.rank, bd.pred, bd.succ, bd.rank,
                                    sts[k]->win_tok, B - 1, sts[k]->dids, sts[k]->dconf, draw, s, bd.sel_u_scale, bd.sel_c_scale);
        }
    }
    };
    if (can_capture) {
        cudaGraphExec_t& ge = sts[0]->bd_wg[use_tree0 ? 1 : 0];
        if (ge) {
            if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter graph", err) && false;
            if (m.ws_done) cudaEventRecord(m.ws_done, s);
            return cuda_ok("block drafter", err);
        }
        run_body(true);
        if (!cuda_ok("block drafter", err)) return false;
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            run_body(true);
            if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
                cudaGraphDestroy(graph);
            } else {
                if (graph) cudaGraphDestroy(graph);
                ge = nullptr;
            }
        }
    } else {
        run_body(false);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter", err);
}

bool mtp_chunk(Model& m, SessionState& st, const float* hid, const int32_t* tok, const float* emb, int n, int64_t c0,
               std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Mtp& d = m.w.mtp;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    (void) tok;
    // the input [n][2H] goes to b.qkv-sized phase memory: b.g holds n_ff >= 2H floats per row
    float* cat = b.g;
    mtp_input(m, emb, hid, cat, n, s);
    const int32_t bounds[2] = {0, n};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    if (pos3 != nullptr) {
        cudaMemcpyAsync(b.pos, pos3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    } else {
        std::vector<int32_t> p3;
        text_positions(p3, n, c0, st.rope_delta);
        cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    chunk_act(m, cat, d.fc.type, 2 * H, n, s);
    gemm(m, d.fc, b.tmp, n, s);
    kernels::to_bf16(b.tmp, residual(b), (int64_t) n * H, s);   // the chunk path's residual is BF16
    chunk_attn(m, d.layer, st.mtp_kc, st.mtp_vc, n, c0, s, mtp_cells(st), true);
    return cuda_ok("drafter history", err);
}

namespace {
// the drafter window's row bounds, first cell and positions to the device (`pos3`, [n][3]: explicit M-RoPE positions)
void mtp_upload(Model& m, SessionState& st, int n, int64_t c0, const int32_t* pos3, cudaStream_t s) {
    WindowScratch& b = m.ws;
    std::vector<int32_t> p3;
    if (pos3 == nullptr) text_positions(p3, n, c0, st.rope_delta);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) c0, 0};
    cudaMemcpyAsync(b.dpos0, first, sizeof first, cudaMemcpyHostToDevice, s);   // the drafter's own: it must not
    // clobber the main window's cell base, whose captured graph reads it at replay
    cudaMemcpyAsync(b.dpos, pos3 ? pos3 : p3.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

// the drafter window's kernels, from device inputs only (the uploads above, `hid` and `tok`)
void mtp_body(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out, float* lp_row,
              cudaStream_t s) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true, true);   // as a decode window's (its first launch follows the uploads)
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, n, H, b.tmp, s);
    mtp_input(m, b.tmp, hid, b.cat, n, s);
    prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, n, s), b.tmp, n, s);
    kernels::to_bf16(b.tmp, b.x, (int64_t) n * H, s);
    win_attn(m, d.layer, st.mtp_kc, st.mtp_vc, n, c0, s, mtp_cells(st), {}, nullptr, b.dpos0, b.dpos);
    if (out) {
        win_ffn(m, d.layer, n, s);
        // the head's first rows (scaled), of which the last is read: the drafter's pick is a proposal, so it scores fewer rows
        const int64_t nv = mtp_vocab(m);
        const Linear& hd = m.mtp_head.w ? m.mtp_head : m.w.head;   // (its NVFP4 copy has the nv rows alone)
        const void* hq = wnorm(m, b.x, d.norm, b.xn, hd.type, H, n, g.eps, s);
        if (hd.type == kTypeNvfp4Planes && nv < hd.rows) {   // NVFP4 planes keep one scale plane behind all the rows
            wg::Call c = wcall(hd);
            c.m[0] = wmat(hd, b.hl);
            c.m[0].rows = c.m[0].ld_y = nv;
            c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
            wg::gemm(c, hq, n, m.ws.w8, s);
        } else {
            Linear head = hd;
            head.rows = nv;
            prod(m, head, hq, b.hl, n, s);
        }
        cudaMemcpyAsync(out, b.xn, (size_t) n * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        kernels::row_logprobs(b.hl + (size_t) (n - 1) * nv, 1, (int) nv, tok + n - 1, 1, lp_row, b.lp_scratch, s);
    }
}
}  // namespace

bool mtp_window(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out,
                float* lp_row, std::string& err, const int32_t* pos3, cudaStream_t stream) {
    if (n <= 0 || n > kWindow) {
        err = "drafter: invalid row count";
        return false;
    }
    const cudaStream_t s = stream ? stream : st.stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    mtp_upload(m, st, n, c0, pos3, s);
    mtp_body(m, st, hid, tok, n, c0, out, lp_row, s);
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("drafter", err);
}

bool mtp_batch(Model& m, const MtpRow* rows, int S, cudaStream_t s, std::string& err) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    if (S < 1 || S > kBatch) {
        err = "a batched drafter step of " + std::to_string(S) + " rows";
        return false;
    }
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    // each row's hidden input (b.y holds S rows of n_embd) and token, its rope position and its cell
    std::vector<int32_t> p3((size_t) S * 3), first((size_t) S);
    std::vector<BatchSeg> segs((size_t) S);
    for (int i = 0; i < S; ++i) {
        const MtpRow& r = rows[i];
        cudaMemcpyAsync(b.y + (size_t) i * H, r.hid, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(b.tok + i, r.tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        for (int a = 0; a < 3; ++a) p3[(size_t) i * 3 + a] = r.pos3 ? r.pos3[a] : (int32_t) (r.c0 + r.st->rope_delta);
        first[(size_t) i] = (int32_t) r.c0;
        segs[(size_t) i] = {r.st, 1, r.c0};
    }
    const int32_t bounds[2] = {0, S};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(batch_pos0(m), first.data(), first.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    {   // the rows through the drafter as mtp_body takes one, each row's attention over its own session's cache
        kernels::PdlScope pdl(true, true);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, S, H, b.tmp, s);
        mtp_input(m, b.tmp, b.y, b.cat, S, s);
        prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, S, s), b.tmp, S, s);
        kernels::to_bf16(b.tmp, b.x, (int64_t) S * H, s);
        batch_attn(m, d.layer, -1, segs.data(), S, S, s);
        win_ffn(m, d.layer, S, s);
        const int64_t nv = mtp_vocab(m);
        const Linear& hd = m.mtp_head.w ? m.mtp_head : m.w.head;
        const void* hq = wnorm(m, b.x, d.norm, b.xn, hd.type, H, S, g.eps, s);
        if (hd.type == kTypeNvfp4Planes && nv < hd.rows) {
            wg::Call c = wcall(hd);
            c.m[0] = wmat(hd, b.hl);
            c.m[0].rows = c.m[0].ld_y = nv;
            c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
            wg::gemm(c, hq, S, m.ws.w8, s);
        } else {
            Linear head = hd;
            head.rows = nv;
            prod(m, head, hq, b.hl, S, s);
        }
        kernels::row_logprobs(b.hl, S, (int) nv, b.tok, 1, b.lp, b.lp_scratch, s);
    }
    for (int i = 0; i < S; ++i) {   // each row's output and pick into its session's chain
        cudaMemcpyAsync(rows[i].out, b.xn + (size_t) i * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(rows[i].lp, b.lp + (size_t) i * kernels::kLogprobStride, kernels::kLogprobStride * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("batched drafter", err);
}

bool mtp_history_batch(Model& m, const MtpHist* hs, int S, cudaStream_t s, std::string& err) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    std::vector<int32_t> p3, first;
    std::vector<BatchSeg> segs;
    int rows = 0;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    for (int i = 0; i < S; ++i) {
        const MtpHist& h = hs[i];
        SessionState& st = *h.st;
        const int T = h.n - 1 + (h.tail ? 1 : 0);
        if (T <= 0) continue;
        if (rows + T > kBatch) {
            err = "a batched drafter history of more than " + std::to_string(kBatch) + " rows";
            return false;
        }
        const int64_t c0 = h.tail ? h.pos - 1 : h.pos;
        int r = rows;
        if (h.tail) {   // the waiting row with the window's first token
            cudaMemcpyAsync(b.y + (size_t) r * H, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
            ++r;
        }
        if (h.n > 1)   // each kept row with the token after it
            cudaMemcpyAsync(b.y + (size_t) r * H, st.hid, (size_t) (h.n - 1) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(b.tok + rows, st.win_tok + (h.tail ? 0 : 1), (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < 3; ++a) p3.push_back(h.tail && t == 0 ? st.tail_pos3[a] : (int32_t) (c0 + t + st.rope_delta));
        first.push_back((int32_t) c0);
        segs.push_back({&st, T, c0});
        rows += T;
    }
    if (rows == 0) return true;
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(batch_pos0(m), first.data(), first.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    {   // as mtp_body without an output: the drafter's cells of every row, each segment in its own session's cache
        kernels::PdlScope pdl(true, true);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, rows, H, b.tmp, s);
        mtp_input(m, b.tmp, b.y, b.cat, rows, s);
        prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, rows, s), b.tmp, rows, s);
        kernels::to_bf16(b.tmp, b.x, (int64_t) rows * H, s);
        batch_attn(m, d.layer, -1, segs.data(), (int) segs.size(), rows, s);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("batched drafter history", err);
}

bool mtp_step(Model& m, SessionState& st, int k, const float* hid, const int32_t* tok, int64_t c0, float* out, float* lp_row,
              std::string& err, const int32_t* pos3, cudaStream_t stream) {
    const cudaStream_t s = stream ? stream : st.stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    mtp_upload(m, st, 1, c0, pos3, s);
    cudaGraphExec_t& ge = st.mtp_wg[k];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("drafter graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("drafter", err);
    }
    // the first run goes as launched (kernels load lazily), then the step is captured for the next ones
    mtp_body(m, st, hid, tok, 1, c0, out, lp_row, s);
    if (!cuda_ok("drafter", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) return cuda_ok("drafter capture", err);
    mtp_body(m, st, hid, tok, 1, c0, out, lp_row, s);
    if (cudaStreamEndCapture(s, &graph) != cudaSuccess || cudaGraphInstantiate(&ge, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        ge = nullptr;
        return cuda_ok("drafter capture", err);
    }
    cudaGraphDestroy(graph);
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("drafter", err);
}

}  // namespace basalt::dense
