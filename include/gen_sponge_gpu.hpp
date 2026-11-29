#pragma once

// =============================================================================
// Phase 4: 100% GPU-Native Global Comprehension 5-Sphere Engine (`GGEN` v3)
//
// Combines ALL 4 Global Comprehension mechanisms on NVIDIA GPU VRAM:
//   1. Joint Compound Question Shape (`qp2a_ht`: (q_i, q_j) -> a_wid)
//   2. Strict Multi-Drop Intersection Basin (Top-256 concepts; 1-word traps like
//      paper->scissors are strictly zeroed out when multi-drop hits exist!)
//   3. Persistent Global State S_t[28][256] (ALL generated words 0..t-1 folded
//      incrementally in L2 cache -> O(1) read!) + Live Q-Coverage Q_rem[28][24]
//   4. 4-Gram + Trigram + Bigram Sphere-3 syntax probed in O(1) on GPU!
// =============================================================================

#include "cuda_driver_min.hpp"
#include "gen_sponge.hpp"
#include "hud_canvas.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace gllm {

struct alignas(16) GpuConceptRec {
    uint32_t wid;
    float    energy;
    uint32_t drops;
    uint32_t mask;
};

struct alignas(16) GpuBeamRec {
    float    score;
    float    knowledge_sum;
    uint32_t len;
    uint32_t src_mask;
    uint32_t finished;
    uint32_t words[123];
};
static_assert(sizeof(GpuBeamRec) == 512, "GpuBeamRec must be 512 bytes");

struct alignas(16) GpuTriSpanRec {
    uint32_t off;
    uint32_t cnt;
    float    inv_tot;
    uint32_t pad;
};
static_assert(sizeof(GpuTriSpanRec) == 16, "GpuTriSpanRec must be 16 bytes");

struct alignas(16) GpuTriHashSlot {
    uint32_t w1;
    uint32_t w2;
    uint32_t span_idx;
    uint32_t pad;
};
static_assert(sizeof(GpuTriHashSlot) == 16, "GpuTriHashSlot must be 16 bytes");

struct alignas(16) GpuQPairReq {
    uint32_t q1;
    uint32_t q2;
    uint32_t bitmask;
    uint32_t pad;
};

class GpuGenerativeEngine {
public:
    static constexpr uint32_t kTriEmptySent = 0xFFFFFFFDu;
    static constexpr uint32_t kMaxTouched   = 262144u;
    static constexpr uint32_t kMaxFinished  = 1024u;
    static constexpr uint32_t kBasinSize      = 256u;
    static constexpr uint32_t kTotalStateSlot = 512u; // Tier 1 (0..255) + Tier 2 Follow-Up (256..511)!

    uint32_t tri_hash_size = 1u << 20, tri_hash_mask = (1u << 20) - 1u;
    uint32_t quad_hash_size = 0,       quad_hash_mask = 0;
    uint32_t qp_hash_size = 0,         qp_hash_mask = 0;
    uint32_t num_hash_size = 0,        num_hash_mask = 0;

    CUmodule   mod = nullptr;
    CUfunction fn_pour = nullptr, fn_qp_pour = nullptr, fn_collect = nullptr, fn_basin = nullptr;
    CUfunction fn_followup = nullptr;
    CUfunction fn_init_beams = nullptr, fn_expand = nullptr, fn_prune = nullptr;
    CUfunction fn_update_state = nullptr, fn_finalize = nullptr, fn_clear = nullptr;
    CUevent    ev_s = nullptr, ev_e = nullptr;

    // Static VRAM tables (0 stored answer strings!)
    CUdeviceptr d_q2a_off = 0, d_q2a_cnt = 0, d_q2a_invpq = 0, d_q2a_ph_edges = 0;
    CUdeviceptr d_q2s_off = 0, d_q2s_cnt = 0, d_q2s_invps = 0, d_q2s_edges = 0;
    CUdeviceptr d_bi_off  = 0, d_bi_cnt  = 0, d_bi_invtot = 0, d_bi_edges  = 0;
    CUdeviceptr d_a2a_off = 0, d_a2a_cnt = 0, d_a2a_invtot = 0, d_a2a_edges = 0;
    CUdeviceptr d_bos_edges = 0;
    CUdeviceptr d_tri_ht = 0,  d_tri_spans = 0,  d_tri_edges = 0;
    CUdeviceptr d_quad_ht = 0, d_quad_spans = 0, d_quad_edges = 0;
    CUdeviceptr d_qp_ht = 0,   d_qp_spans = 0,   d_qp_edges = 0;
    CUdeviceptr d_num_ht = 0,  d_num_spans = 0,  d_num_edges = 0, d_num_cls = 0;
    CUdeviceptr d_log_aw_hits = 0, d_primary_pos = 0;

    // Per-query Global Comprehension working VRAM buffers
    CUdeviceptr d_q_wids = 0, d_qpairs = 0, d_log_vp = 0;
    CUdeviceptr d_qnum_keys = 0, d_qnum_wts = 0;
    CUdeviceptr d_acc_energy = 0, d_acc_early = 0, d_acc_mid = 0, d_acc_late = 0;
    CUdeviceptr d_acc_mask = 0, d_start_energy = 0;
    CUdeviceptr d_kfield = 0, d_kf_early = 0, d_kf_mid = 0, d_kf_late = 0;
    CUdeviceptr d_concept_mask = 0, d_wid_to_slot = 0;
    CUdeviceptr d_followup_acc = 0, d_followup_touched = 0, d_followup_tcnt = 0;
    CUdeviceptr d_followup_wids = 0, d_followup_cnt = 0;
    CUdeviceptr d_gstate_a = 0, d_gstate_b = 0;
    CUdeviceptr d_qsat_a = 0,   d_qsat_b = 0;
    CUdeviceptr d_beam_parent = 0;
    CUdeviceptr d_touched = 0, d_touched_cnt = 0, d_touched_starts = 0, d_tstart_cnt = 0;
    CUdeviceptr d_top_concepts = 0, d_top_cnt = 0;
    CUdeviceptr d_start_scores = 0, d_start_wids = 0;
    CUdeviceptr d_beams_a = 0, d_beams_b = 0, d_nbeams_a = 0, d_nbeams_b = 0;
    CUdeviceptr d_step_cands = 0;
    CUdeviceptr d_finished = 0, d_fin_cnt = 0, d_top_streams = 0, d_top_stream_cnt = 0;

    uint32_t num_words = 0;
    uint32_t qa_count = 0;
    uint32_t bos_cnt = 0;
    float    bos_invtot = 0.0f;
    size_t   vram_bytes = 0;
    float    last_gpu_ms = 0.0f;
    bool     ready = false;

    static inline uint32_t pair_hash(uint32_t w1, uint32_t w2, uint32_t mask) {
        uint32_t h = (w1 * 2654435761u) ^ (w2 * 2246822519u);
        h ^= (h >> 16);
        return h & mask;
    }

    bool init_module() {
        if (mod) return true;
        std::string dir = get_exe_dir();
        std::vector<std::string> cands = {
            dir + "../kernels/gllm_gen_kernels.ptx",
            dir + "kernels/gllm_gen_kernels.ptx",
            "./kernels/gllm_gen_kernels.ptx",
            "/home/liveuser/Desktop/geometry-based-large-language-model/kernels/gllm_gen_kernels.ptx"
        };
        std::string ptx;
        for (const auto& p : cands) {
            std::ifstream ifs(p);
            if (ifs.good()) { std::ostringstream ss; ss << ifs.rdbuf(); ptx = ss.str(); break; }
        }
        if (ptx.empty()) { std::cerr << "[GPU-GEN ERROR] Cannot find kernels/gllm_gen_kernels.ptx\n"; return false; }

        char info[4096] = {}, err[4096] = {};
        int opts[4] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                       CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* vals[4] = {info, reinterpret_cast<void*>(sizeof(info)), err, reinterpret_cast<void*>(sizeof(err))};
        if (cuModuleLoadDataEx(&mod, ptx.c_str(), 4, opts, vals) != CUDA_SUCCESS) {
            std::cerr << "[GPU-GEN PTX JIT ERROR]\n" << err << "\n";
            return false;
        }
        CU_CHECK(cuModuleGetFunction(&fn_pour,         mod, "gpu_bayes_phase_pour"));
        CU_CHECK(cuModuleGetFunction(&fn_qp_pour,      mod, "gpu_bayes_qpair_pour"));
        CU_CHECK(cuModuleGetFunction(&fn_collect,      mod, "gpu_collect_active"));
        CU_CHECK(cuModuleGetFunction(&fn_basin,        mod, "gpu_select_global_basin"));
        CU_CHECK(cuModuleGetFunction(&fn_followup,     mod, "gpu_expand_followup_basin"));
        CU_CHECK(cuModuleGetFunction(&fn_init_beams,   mod, "gpu_init_beams"));
        CU_CHECK(cuModuleGetFunction(&fn_expand,       mod, "gpu_beam_expand_global"));
        CU_CHECK(cuModuleGetFunction(&fn_prune,        mod, "gpu_beam_prune_global"));
        CU_CHECK(cuModuleGetFunction(&fn_update_state, mod, "gpu_update_global_state"));
        CU_CHECK(cuModuleGetFunction(&fn_finalize,     mod, "gpu_finalize_streams"));
        CU_CHECK(cuModuleGetFunction(&fn_clear,        mod, "gpu_clear_touched_global"));
        CU_CHECK(cuEventCreate(&ev_s, 0));
        CU_CHECK(cuEventCreate(&ev_e, 0));
        return true;
    }

    void free_vram() {
        auto freep = [](CUdeviceptr& p) { if (p) { cuMemFree_v2(p); p = 0; } };
        freep(d_q2a_off); freep(d_q2a_cnt); freep(d_q2a_invpq); freep(d_q2a_ph_edges);
        freep(d_q2s_off); freep(d_q2s_cnt); freep(d_q2s_invps); freep(d_q2s_edges);
        freep(d_bi_off);  freep(d_bi_cnt);  freep(d_bi_invtot); freep(d_bi_edges);
        freep(d_a2a_off); freep(d_a2a_cnt); freep(d_a2a_invtot); freep(d_a2a_edges);
        freep(d_bos_edges);
        freep(d_tri_ht);  freep(d_tri_spans);  freep(d_tri_edges);
        freep(d_quad_ht); freep(d_quad_spans); freep(d_quad_edges);
        freep(d_qp_ht);   freep(d_qp_spans);   freep(d_qp_edges);
        freep(d_num_ht);  freep(d_num_spans);  freep(d_num_edges); freep(d_num_cls);
        freep(d_log_aw_hits); freep(d_primary_pos);
        freep(d_q_wids); freep(d_qpairs); freep(d_log_vp);
        freep(d_qnum_keys); freep(d_qnum_wts);
        freep(d_acc_energy); freep(d_acc_early); freep(d_acc_mid); freep(d_acc_late);
        freep(d_acc_mask); freep(d_start_energy);
        freep(d_kfield); freep(d_kf_early); freep(d_kf_mid); freep(d_kf_late);
        freep(d_concept_mask); freep(d_wid_to_slot);
        freep(d_followup_acc); freep(d_followup_touched); freep(d_followup_tcnt);
        freep(d_followup_wids); freep(d_followup_cnt);
        freep(d_gstate_a); freep(d_gstate_b); freep(d_qsat_a); freep(d_qsat_b); freep(d_beam_parent);
        freep(d_touched); freep(d_touched_cnt); freep(d_touched_starts); freep(d_tstart_cnt);
        freep(d_top_concepts); freep(d_top_cnt);
        freep(d_start_scores); freep(d_start_wids);
        freep(d_beams_a); freep(d_beams_b); freep(d_nbeams_a); freep(d_nbeams_b);
        freep(d_step_cands);
        freep(d_finished); freep(d_fin_cnt); freep(d_top_streams); freep(d_top_stream_cnt);
        vram_bytes = 0;
        ready = false;
    }

    template <typename LexT>
    bool upload_from(const GenerativeSponge& gs, const LexT& lex) {
        if (!gs.loaded()) return false;
        if (!init_module()) return false;
        free_vram();

        num_words = gs.num_words;
        qa_count  = gs.qa_count;
        const double N_qa = static_cast<double>(std::max<uint32_t>(1u, qa_count));

        auto alloc_copy = [&](CUdeviceptr& dst, const void* src, size_t bytes) {
            size_t ab = std::max<size_t>(16u, bytes);
            CU_CHECK(cuMemAlloc_v2(&dst, ab));
            if (src && bytes > 0) CU_CHECK(cuMemcpyHtoD_v2(dst, src, bytes));
            vram_bytes += ab;
        };
        auto alloc_fill = [&](CUdeviceptr& dst, size_t bytes, uint32_t val) {
            size_t ab = std::max<size_t>(16u, (bytes + 3u) & ~size_t(3u));
            CU_CHECK(cuMemAlloc_v2(&dst, ab));
            CU_CHECK(cuMemsetD32_v2(dst, val, ab / 4u));
            vram_bytes += ab;
        };
        auto alloc_zero = [&](CUdeviceptr& dst, size_t bytes) { alloc_fill(dst, bytes, 0u); };

        std::vector<uint32_t> off(num_words, 0u), cnt(num_words, 0u);
        std::vector<float> flt(num_words, 0.0f);

        // 1. 3-Phase Q->A CSR
        for (uint32_t w = 0; w < num_words; ++w) {
            off[w] = gs.q2a_idx[w].edge_off;
            cnt[w] = gs.q2a_idx[w].edge_cnt;
            flt[w] = gs.q2a_idx[w].total_count > 0 ? static_cast<float>(std::log(N_qa / static_cast<double>(gs.q2a_idx[w].total_count))) : 0.0f;
        }
        alloc_copy(d_q2a_off,      off.data(), off.size() * 4);
        alloc_copy(d_q2a_cnt,      cnt.data(), cnt.size() * 4);
        alloc_copy(d_q2a_invpq,    flt.data(), flt.size() * 4);
        alloc_copy(d_q2a_ph_edges, gs.q2a_ph_edges.data(), gs.q2a_ph_edges.size() * sizeof(GenPhaseTargetEdge));

        // 2. Q->Start CSR
        for (uint32_t w = 0; w < num_words; ++w) {
            off[w] = gs.q2s_idx[w].edge_off;
            cnt[w] = gs.q2s_idx[w].edge_cnt;
            flt[w] = gs.q2s_idx[w].total_count > 0 ? static_cast<float>(std::log(N_qa / static_cast<double>(gs.q2s_idx[w].total_count))) : 0.0f;
        }
        alloc_copy(d_q2s_off,   off.data(), off.size() * 4);
        alloc_copy(d_q2s_cnt,   cnt.data(), cnt.size() * 4);
        alloc_copy(d_q2s_invps, flt.data(), flt.size() * 4);
        alloc_copy(d_q2s_edges, gs.q2s_edges.data(), gs.q2s_edges.size() * sizeof(GenTargetEdge));

        // 3. Bigram CSR
        for (uint32_t w = 0; w < num_words; ++w) {
            off[w] = gs.bi_idx[w].edge_off;
            cnt[w] = gs.bi_idx[w].edge_cnt;
            flt[w] = gs.bi_idx[w].total_count > 0 ? static_cast<float>(1.0 / static_cast<double>(gs.bi_idx[w].total_count)) : 0.0f;
        }
        alloc_copy(d_bi_off,    off.data(), off.size() * 4);
        alloc_copy(d_bi_cnt,    cnt.data(), cnt.size() * 4);
        alloc_copy(d_bi_invtot, flt.data(), flt.size() * 4);
        alloc_copy(d_bi_edges,  gs.bi_edges.data(), gs.bi_edges.size() * sizeof(GenTargetEdge));

        // 4. Directional Forward History Resonance CSR (feeds persistent S_t[28][256]!)
        std::fill(off.begin(), off.end(), 0u);
        std::fill(cnt.begin(), cnt.end(), 0u);
        std::fill(flt.begin(), flt.end(), 0.0f);
        for (uint32_t w = 0; w < std::min<size_t>(num_words, gs.a2a_idx.size()); ++w) {
            off[w] = gs.a2a_idx[w].edge_off;
            cnt[w] = gs.a2a_idx[w].edge_cnt;
            flt[w] = gs.a2a_idx[w].total_count > 0 ? static_cast<float>(std::log(N_qa / static_cast<double>(gs.a2a_idx[w].total_count))) : 0.0f;
        }
        alloc_copy(d_a2a_off,    off.data(), off.size() * 4);
        alloc_copy(d_a2a_cnt,    cnt.data(), cnt.size() * 4);
        alloc_copy(d_a2a_invtot, flt.data(), flt.size() * 4);
        if (!gs.a2a_edges.empty()) alloc_copy(d_a2a_edges, gs.a2a_edges.data(), gs.a2a_edges.size() * sizeof(GenTargetEdge));
        else alloc_zero(d_a2a_edges, 16);

        bos_cnt    = gs.bos_bi_span.edge_cnt;
        bos_invtot = gs.bos_bi_span.total_count > 0 ? static_cast<float>(1.0 / static_cast<double>(gs.bos_bi_span.total_count)) : 0.0f;
        if (bos_cnt > 0) alloc_copy(d_bos_edges, gs.bi_edges.data() + gs.bos_bi_span.edge_off, bos_cnt * sizeof(GenTargetEdge));
        else alloc_zero(d_bos_edges, 16);

        // Helper to build a GPU open-addressing hash table for any (w1, w2) -> span table!
        auto upload_hash_table = [&](const std::vector<GenTriKeySpan>& spans_in,
                                     const std::vector<GenTargetEdge>& edges_in,
                                     bool store_log_inv_qa,
                                     CUdeviceptr& d_ht, CUdeviceptr& d_sp, CUdeviceptr& d_ed,
                                     uint32_t& h_size, uint32_t& h_mask) -> uint32_t {
            if (spans_in.empty() || edges_in.empty()) {
                h_size = 0; h_mask = 0;
                alloc_zero(d_ht, 16); alloc_zero(d_sp, 16); alloc_zero(d_ed, 16);
                return 0u;
            }
            h_size = 1u << 16;
            while (h_size < spans_in.size() * 2u) h_size <<= 1;
            h_mask = h_size - 1u;
            std::vector<GpuTriHashSlot> htab(h_size, {kTriEmptySent, 0u, 0u, 0u});
            std::vector<GpuTriSpanRec>  sp(spans_in.size());
            uint32_t max_pr = 0;
            for (uint32_t i = 0; i < spans_in.size(); ++i) {
                const auto& s = spans_in[i];
                float inv = store_log_inv_qa
                    ? static_cast<float>(std::log(N_qa / static_cast<double>(std::max<uint32_t>(1u, s.total_count))))
                    : (1.0f / static_cast<float>(std::max<uint32_t>(1u, s.total_count)));
                sp[i] = {s.edge_off, s.edge_cnt, inv, 0u};
                uint32_t slot = pair_hash(s.w1, s.w2, h_mask);
                uint32_t pr = 0;
                while (htab[slot].w1 != kTriEmptySent) { slot = (slot + 1u) & h_mask; pr++; }
                if (pr > max_pr) max_pr = pr;
                htab[slot] = {s.w1, s.w2, i, 0u};
            }
            alloc_copy(d_ht, htab.data(), htab.size() * sizeof(GpuTriHashSlot));
            alloc_copy(d_sp, sp.data(),   sp.size()   * sizeof(GpuTriSpanRec));
            alloc_copy(d_ed, edges_in.data(), edges_in.size() * sizeof(GenTargetEdge));
            return max_pr;
        };

        uint32_t tri_pr  = upload_hash_table(gs.tri_spans,  gs.tri_edges,  false, d_tri_ht,  d_tri_spans,  d_tri_edges,  tri_hash_size,  tri_hash_mask);
        uint32_t quad_pr = upload_hash_table(gs.quad_spans, gs.quad_edges, false, d_quad_ht, d_quad_spans, d_quad_edges, quad_hash_size, quad_hash_mask);
        uint32_t qp_pr   = upload_hash_table(gs.qp2a_spans, gs.qp2a_edges, true,  d_qp_ht,   d_qp_spans,   d_qp_edges,   qp_hash_size,   qp_hash_mask);
        uint32_t num_pr  = upload_hash_table(gs.num_spans,  gs.num_edges,  false, d_num_ht,  d_num_spans,  d_num_edges,  num_hash_size,  num_hash_mask);

        std::vector<uint8_t> ncls(num_words, kNumClsNone);
        for (size_t w = 0; w < std::min<size_t>(num_words, gs.num_cls.size()); ++w) ncls[w] = gs.num_cls[w];
        alloc_copy(d_num_cls, ncls.data(), ncls.size());

        // log_aw_hits + primary_pos
        std::vector<float> law(num_words, -1.0f);
        for (uint32_t w = 0; w < num_words; ++w) if (gs.aw_hits[w] > 0) law[w] = gs.log_aw_hits[w];
        alloc_copy(d_log_aw_hits, law.data(), law.size() * 4);

        std::vector<uint8_t> ppos(num_words, 11u);
        for (uint32_t w = 0; w < std::min(num_words, lex.num_words); ++w) ppos[w] = lex.primary_pos[w];
        alloc_copy(d_primary_pos, ppos.data(), ppos.size());

        // Per-query Global Comprehension scratch buffers
        alloc_zero(d_q_wids, 32 * 4);
        alloc_zero(d_qpairs, 64 * sizeof(GpuQPairReq));
        alloc_zero(d_log_vp, 12 * 4);
        alloc_zero(d_qnum_keys, 128 * 4);
        alloc_zero(d_qnum_wts,  128 * 4);
        alloc_zero(d_acc_energy,   static_cast<size_t>(num_words) * 4);
        alloc_zero(d_acc_early,    static_cast<size_t>(num_words) * 4);
        alloc_zero(d_acc_mid,      static_cast<size_t>(num_words) * 4);
        alloc_zero(d_acc_late,     static_cast<size_t>(num_words) * 4);
        alloc_zero(d_acc_mask,     static_cast<size_t>(num_words) * 4);
        alloc_zero(d_start_energy, static_cast<size_t>(num_words) * 4);
        alloc_zero(d_kfield,       static_cast<size_t>(num_words) * 4);
        alloc_zero(d_kf_early,     static_cast<size_t>(num_words) * 4);
        alloc_zero(d_kf_mid,       static_cast<size_t>(num_words) * 4);
        alloc_zero(d_kf_late,      static_cast<size_t>(num_words) * 4);
        alloc_zero(d_concept_mask, static_cast<size_t>(num_words) * 4);
        alloc_fill(d_wid_to_slot,  static_cast<size_t>(num_words) * 4, 0xFFFFFFFFu);
        alloc_zero(d_followup_acc,     static_cast<size_t>(num_words) * 4);
        alloc_zero(d_followup_touched, 4096 * 4);
        alloc_zero(d_followup_tcnt,    4);
        alloc_zero(d_followup_wids,    kBasinSize * 4);
        alloc_zero(d_followup_cnt,     4);

        // Persistent Global State S_t[28][512] (56 KB each, Tier 1 + Tier 2!) & Q_sat[28][24]!
        alloc_zero(d_gstate_a,    28 * kTotalStateSlot * 4);
        alloc_zero(d_gstate_b,    28 * kTotalStateSlot * 4);
        alloc_zero(d_qsat_a,      28 * 24 * 4);
        alloc_zero(d_qsat_b,      28 * 24 * 4);
        alloc_zero(d_beam_parent, 28 * 4);

        alloc_zero(d_touched,        static_cast<size_t>(kMaxTouched) * sizeof(GpuConceptRec));
        alloc_zero(d_touched_cnt,    4);
        alloc_zero(d_touched_starts, static_cast<size_t>(kMaxTouched) * 4);
        alloc_zero(d_tstart_cnt,     4);
        alloc_zero(d_top_concepts,   kBasinSize * sizeof(GpuConceptRec));
        alloc_zero(d_top_cnt,        4);
        alloc_zero(d_start_scores,   static_cast<size_t>(bos_cnt + 32) * 4);
        alloc_zero(d_start_wids,     static_cast<size_t>(bos_cnt + 32) * 4);
        alloc_zero(d_beams_a,        28 * sizeof(GpuBeamRec));
        alloc_zero(d_beams_b,        28 * sizeof(GpuBeamRec));
        alloc_zero(d_nbeams_a,       4);
        alloc_zero(d_nbeams_b,       4);
        alloc_zero(d_step_cands,     28 * 128 * 32);
        alloc_zero(d_finished,       static_cast<size_t>(kMaxFinished) * sizeof(GpuBeamRec));
        alloc_zero(d_fin_cnt,        4);
        alloc_zero(d_top_streams,    32 * sizeof(GpuBeamRec));
        alloc_zero(d_top_stream_cnt, 4);

        ready = true;
        std::cout << "[GPU-GEN v3] Uploaded Global Comprehension Sponge to VRAM ("
                  << (static_cast<double>(vram_bytes) / (1024.0 * 1024.0))
                  << " MB | probes tri=" << tri_pr << ", quad=" << quad_pr
                  << ", qpair=" << qp_pr << ", gnum=" << num_pr << ")\n";
        return true;
    }

    // 100% ON-GPU GLOBAL COMPREHENSION SYNTHESIS!
    template <typename LexT>
    GenWaveResult generate_gpu(const GenerativeSponge& gs, const LexT& lex,
                               const std::string& q_text, int max_gen_words = 88) {
        GenWaveResult res;
        if (!ready || !gs.loaded()) return res;

        res.enc_tokens = gs.token_sponge.encode_input_from_chars(q_text, lex);
        if (res.enc_tokens.empty()) return res;
        for (const auto& et : res.enc_tokens) {
            if (et.typo_fixed) {
                if (!res.token_note.empty()) res.token_note += ", ";
                res.token_note += et.raw_chars + "->" + et.resolved_word;
            }
        }

        std::array<double, 12> vc{}; double vtot = 0.0;
        for (size_t k = 0; k < std::min<size_t>(2, res.enc_tokens.size()); ++k) {
            auto it = gs.opener_pos.find(res.enc_tokens[k].word_id);
            if (it == gs.opener_pos.end()) continue;
            double wt = (k == 0) ? 2.0 : 1.0;
            for (int p = 0; p < 12; ++p) { vc[p] += it->second[p] * wt; vtot += it->second[p] * wt; }
        }
        float h_log_vp[12];
        uint32_t top_vpos = 0; double top_vf = 0.0;
        for (int p = 0; p < 12; ++p) {
            double f = vtot > 0.0 ? vc[p] / vtot : (1.0 / 12.0);
            h_log_vp[p] = std::log(std::max(1e-5f, static_cast<float>(f)));
            if (f > top_vf) { top_vf = f; top_vpos = static_cast<uint32_t>(p); }
        }
        static const char* kPosNames[12] = {"noun","verb","adj","adv","name","pron","prep","det","conj","num","intj","other"};
        char vbuf[64];
        std::snprintf(vbuf, sizeof(vbuf), "%s (%.0f%%)", kPosNames[top_vpos], top_vf * 100.0);
        res.pos_valve_label = vbuf;

        std::unordered_set<uint32_t> seen_q;
        uint32_t base_w = lex.base_word_count ? lex.base_word_count : num_words;
        for (const auto& et : res.enc_tokens) {
            if (!seen_q.insert(et.word_id).second) continue;
            if (et.word_id < num_words && gs.q2a_idx[et.word_id].edge_cnt > 0 && res.q_active_wids.size() < 24) {
                res.q_active_wids.push_back(et.word_id);
                res.q_active_pos.push_back(et.pos_id);
            }
        }
        uint32_t K = static_cast<uint32_t>(res.q_active_wids.size());
        if (K == 0) return res;

        // Build all compound content-word pairs (q_i, q_j) for Joint Question Shape pour!
        std::vector<GpuQPairReq> h_qpairs;
        for (uint32_t i = 0; i < K && h_qpairs.size() < 64; ++i) {
            if (res.q_active_wids[i] >= base_w) continue;
            for (uint32_t j = i + 1; j < K && h_qpairs.size() < 64; ++j) {
                if (res.q_active_wids[j] >= base_w) continue;
                uint32_t w1 = std::min(res.q_active_wids[i], res.q_active_wids[j]);
                uint32_t w2 = std::max(res.q_active_wids[i], res.q_active_wids[j]);
                uint32_t bmask = (1u << std::min(i, 31u)) | (1u << std::min(j, 31u));
                h_qpairs.push_back({w1, w2, bmask, 0u});
            }
        }

        // Build concept-conditioned digit-order probe keys (single Q-words + Q-pairs)
        std::vector<uint32_t> h_qnum_keys;
        std::vector<float>    h_qnum_wts;
        if (num_hash_mask > 0) {
            for (uint32_t i = 0; i < K && h_qnum_keys.size() < 128; ++i) {
                if (res.q_active_wids[i] < base_w) {
                    h_qnum_keys.push_back(res.q_active_wids[i]);
                    h_qnum_wts.push_back(0.6f);
                }
            }
            for (const auto& qp : h_qpairs) {
                if (h_qnum_keys.size() >= 128) break;
                h_qnum_keys.push_back(qpair_num_key(qp.q1, qp.q2));
                h_qnum_wts.push_back(3.5f);
            }
        }
        uint32_t n_qnum = static_cast<uint32_t>(h_qnum_keys.size());
        uint32_t nhmask = num_hash_mask;

        CU_CHECK(cuEventRecord(ev_s, nullptr));

        CU_CHECK(cuMemcpyHtoD_v2(d_q_wids, res.q_active_wids.data(), K * sizeof(uint32_t)));
        CU_CHECK(cuMemcpyHtoD_v2(d_log_vp, h_log_vp, sizeof(h_log_vp)));
        if (n_qnum > 0) {
            CU_CHECK(cuMemcpyHtoD_v2(d_qnum_keys, h_qnum_keys.data(), n_qnum * sizeof(uint32_t)));
            CU_CHECK(cuMemcpyHtoD_v2(d_qnum_wts,  h_qnum_wts.data(),  n_qnum * sizeof(float)));
        }
        CU_CHECK(cuMemsetD32_v2(d_touched_cnt,   0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_tstart_cnt,    0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_fin_cnt,       0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_followup_tcnt, 0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_followup_cnt,  0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_gstate_a,      0u, 28 * kTotalStateSlot));
        CU_CHECK(cuMemsetD32_v2(d_qsat_a,        0u, 28 * 24));

        // 1. 3-Phase Q->A Bayes Pour on GPU!
        uint32_t nw = num_words;
        void* a_pour[] = {&d_q_wids, &K, &nw, &d_q2a_off, &d_q2a_cnt, &d_q2a_invpq, &d_q2a_ph_edges,
                          &d_q2s_off, &d_q2s_cnt, &d_q2s_invps, &d_q2s_edges,
                          &d_log_aw_hits, &d_acc_energy, &d_acc_early, &d_acc_mid, &d_acc_late,
                          &d_acc_mask, &d_start_energy};
        CU_CHECK(cuLaunchKernel(fn_pour, K, 1, 1, 256, 1, 1, 0, nullptr, a_pour, nullptr));

        // 2. Joint Compound Question-Pair Pour on GPU ((paper, airplane) != paper + airplane)!
        float log_N = static_cast<float>(std::log(static_cast<double>(std::max<uint32_t>(1u, qa_count))));
        if (!h_qpairs.empty() && qp_hash_mask > 0) {
            uint32_t np = static_cast<uint32_t>(h_qpairs.size());
            uint32_t qpmask = qp_hash_mask;
            CU_CHECK(cuMemcpyHtoD_v2(d_qpairs, h_qpairs.data(), np * sizeof(GpuQPairReq)));
            void* a_qp[] = {&d_qpairs, &np, &nw, &log_N, &d_qp_ht, &qpmask, &d_qp_spans, &d_qp_edges,
                            &d_log_aw_hits, &d_acc_energy, &d_acc_early, &d_acc_mid, &d_acc_late, &d_acc_mask};
            CU_CHECK(cuLaunchKernel(fn_qp_pour, np, 1, 1, 256, 1, 1, 0, nullptr, a_qp, nullptr));
        }

        // 3. Collect Active Touched Words
        uint32_t max_t = kMaxTouched;
        void* a_coll[] = {&nw, &log_N, &d_log_aw_hits, &d_acc_energy, &d_acc_mask, &d_start_energy,
                          &d_touched, &d_touched_cnt, &max_t, &d_touched_starts, &d_tstart_cnt};
        CU_CHECK(cuLaunchKernel(fn_collect, (nw + 255u) / 256u, 1, 1, 256, 1, 1, 0, nullptr, a_coll, nullptr));

        // 4. Strict Multi-Drop Intersection Basin (Tier 1: slots 0..255) + O(1) d_wid_to_slot!
        void* a_basin[] = {&d_touched, &d_touched_cnt, &max_t, &d_top_concepts, &d_top_cnt,
                           &d_acc_energy, &d_acc_early, &d_acc_mid, &d_acc_late,
                           &d_kfield, &d_kf_early, &d_kf_mid, &d_kf_late, &d_concept_mask, &d_wid_to_slot};
        CU_CHECK(cuLaunchKernel(fn_basin, 1, 1, 1, 256, 1, 1, 0, nullptr, a_basin, nullptr));

        // 4b. Follow-Up Expansion Basin (Tier 2: slots 256..511 seeded from Top-16 Core via a2a_fwd!)
        void* a_fup[] = {&d_top_concepts, &d_top_cnt, &nw,
                         &d_a2a_off, &d_a2a_cnt, &d_a2a_invtot, &d_a2a_edges, &d_log_aw_hits,
                         &d_wid_to_slot, &d_followup_acc, &d_followup_touched, &d_followup_tcnt,
                         &d_followup_wids, &d_followup_cnt};
        CU_CHECK(cuLaunchKernel(fn_followup, 1, 1, 1, 256, 1, 1, 0, nullptr, a_fup, nullptr));

        // 5. Parallel <BOS> + Concept Seed Beam Init
        uint32_t bcnt = bos_cnt;
        float binv = bos_invtot;
        void* a_init[] = {&d_bos_edges, &bcnt, &binv, &nw, &d_top_concepts, &d_top_cnt,
                          &d_kfield, &d_start_energy, &d_acc_mask, &d_primary_pos, &d_log_vp,
                          &d_beams_a, &d_nbeams_a, &d_start_scores, &d_start_wids};
        CU_CHECK(cuLaunchKernel(fn_init_beams, 1, 1, 1, 256, 1, 1, 0, nullptr, a_init, nullptr));

        // 6. Global Comprehension Walk (Persistent S_t[28][256] + Q_rem[28][24] + 4-Gram/Tri/Bi!)
        CUdeviceptr cur_b = d_beams_a, nxt_b = d_beams_b;
        CUdeviceptr cur_n = d_nbeams_a, nxt_n = d_nbeams_b;
        CUdeviceptr cur_gs = d_gstate_a, nxt_gs = d_gstate_b;
        CUdeviceptr cur_qs = d_qsat_a,   nxt_qs = d_qsat_b;
        uint32_t hmask = tri_hash_mask, qhmask = quad_hash_mask, max_fin = kMaxFinished;
        int steps = std::min(120, max_gen_words);
        for (int step = 1; step < steps; ++step) {
            float u = static_cast<float>(step) / static_cast<float>(std::max(1, steps - 1));
            float w_e = std::max(0.25f, 2.2f * std::max(0.0f, 1.0f - 2.0f * u));
            float w_m = std::max(0.35f, 2.2f * (1.0f - std::abs(2.0f * u - 1.0f)));
            float w_l = std::max(0.25f, 2.2f * std::max(0.0f, 2.0f * u - 1.0f));
            float wsum = w_e + w_m + w_l;
            w_e = 3.0f * w_e / wsum; w_m = 3.0f * w_m / wsum; w_l = 3.0f * w_l / wsum;

            void* a_exp[] = {&cur_b, &cur_n, &nw, &base_w, &K, &w_e, &w_m, &w_l,
                             &d_bi_off, &d_bi_cnt, &d_bi_invtot, &d_bi_edges,
                             &d_tri_ht, &hmask, &d_tri_spans, &d_tri_edges,
                             &d_quad_ht, &qhmask, &d_quad_spans, &d_quad_edges,
                             &d_wid_to_slot, &cur_gs, &cur_qs,
                             &d_kf_early, &d_kf_mid, &d_kf_late, &d_concept_mask,
                             &d_step_cands, &d_finished, &d_fin_cnt, &max_fin,
                             &d_a2a_off, &d_a2a_cnt, &d_a2a_invtot, &d_a2a_edges, &d_log_aw_hits,
                             &d_qnum_keys, &d_qnum_wts, &n_qnum,
                             &d_num_ht, &nhmask, &d_num_spans, &d_num_edges, &d_num_cls};
            CU_CHECK(cuLaunchKernel(fn_expand, 28, 1, 1, 128, 1, 1, 0, nullptr, a_exp, nullptr));

            void* a_prn[] = {&cur_b, &cur_n, &d_step_cands, &nxt_b, &nxt_n, &d_beam_parent};
            CU_CHECK(cuLaunchKernel(fn_prune, 1, 1, 1, 256, 1, 1, 0, nullptr, a_prn, nullptr));

            // Incrementally fold w_t into Persistent Global State S_{t+1}[28][256] & Q_sat[28][24]!
            void* a_upd[] = {&nxt_b, &nxt_n, &d_beam_parent, &base_w, &nw,
                             &cur_gs, &nxt_gs, &cur_qs, &nxt_qs,
                             &d_a2a_off, &d_a2a_cnt, &d_a2a_invtot, &d_a2a_edges,
                             &d_log_aw_hits, &d_wid_to_slot, &d_concept_mask};
            CU_CHECK(cuLaunchKernel(fn_update_state, 28, 1, 1, 256, 1, 1, 0, nullptr, a_upd, nullptr));

            std::swap(cur_b, nxt_b);
            std::swap(cur_n, nxt_n);
            std::swap(cur_gs, nxt_gs);
            std::swap(cur_qs, nxt_qs);
        }

        // 7. Finalize Top-32 Streams
        void* a_fin[] = {&cur_b, &cur_n, &d_finished, &d_fin_cnt, &max_fin, &d_top_streams, &d_top_stream_cnt};
        CU_CHECK(cuLaunchKernel(fn_finalize, 1, 1, 1, 256, 1, 1, 0, nullptr, a_fin, nullptr));

        // 8. Reset ONLY touched VRAM slots (including Tier 1 & Tier 2 d_wid_to_slot -> 0xFFFFFFFF)!
        void* a_clr[] = {&d_touched, &d_touched_cnt, &d_touched_starts, &d_tstart_cnt, &max_t,
                         &d_acc_energy, &d_acc_early, &d_acc_mid, &d_acc_late, &d_acc_mask,
                         &d_kfield, &d_kf_early, &d_kf_mid, &d_kf_late, &d_concept_mask, &d_wid_to_slot, &d_start_energy,
                         &d_followup_wids, &d_followup_cnt};
        CU_CHECK(cuLaunchKernel(fn_clear, (kMaxTouched + 255u) / 256u, 1, 1, 256, 1, 1, 0, nullptr, a_clr, nullptr));

        CU_CHECK(cuEventRecord(ev_e, nullptr));
        CU_CHECK(cuEventSynchronize(ev_e));
        CU_CHECK(cuEventElapsedTime(&last_gpu_ms, ev_s, ev_e));

        uint32_t h_top_c_cnt = 0, h_top_s_cnt = 0;
        GpuConceptRec h_concepts[kBasinSize];
        GpuBeamRec    h_streams[32];
        CU_CHECK(cuMemcpyDtoH_v2(&h_top_c_cnt, d_top_cnt, sizeof(uint32_t)));
        CU_CHECK(cuMemcpyDtoH_v2(&h_top_s_cnt, d_top_stream_cnt, sizeof(uint32_t)));
        if (h_top_c_cnt > kBasinSize) h_top_c_cnt = kBasinSize;
        if (h_top_s_cnt > 32) h_top_s_cnt = 32;
        if (h_top_c_cnt > 0) CU_CHECK(cuMemcpyDtoH_v2(h_concepts, d_top_concepts, h_top_c_cnt * sizeof(GpuConceptRec)));
        if (h_top_s_cnt > 0) CU_CHECK(cuMemcpyDtoH_v2(h_streams,  d_top_streams,  h_top_s_cnt * sizeof(GpuBeamRec)));

        res.top_concepts.reserve(std::min<uint32_t>(48u, h_top_c_cnt));
        for (uint32_t i = 0; i < std::min<uint32_t>(48u, h_top_c_cnt); ++i) {
            res.top_concepts.push_back({h_concepts[i].wid, h_concepts[i].energy, h_concepts[i].drops, h_concepts[i].mask});
        }

        std::unordered_set<std::string> seen_txt;
        for (uint32_t i = 0; i < h_top_s_cnt; ++i) {
            const auto& bm = h_streams[i];
            uint32_t blen = std::min<uint32_t>(bm.len, 123u);
            if (blen < 3) continue;
            std::vector<uint32_t> wids;
            wids.reserve(blen);
            for (uint32_t j = 0; j < blen; ++j) {
                uint32_t w = bm.words[j];
                if (w < lex.num_words) wids.push_back(w);
            }
            std::string sent = format_tokens_natural(wids, lex);
            if (sent.empty() || !seen_txt.insert(sent).second) continue;

            GeneratedStream gso;
            gso.word_ids = std::move(wids);
            gso.text = std::move(sent);
            gso.score = bm.score;
            gso.anchor_word_id = gso.word_ids.empty() ? 0u : gso.word_ids[0];
            gso.primary_pos = gso.anchor_word_id < lex.num_words ? lex.primary_pos[gso.anchor_word_id] : 0u;
            gso.pos_valve_ok = (gso.primary_pos == top_vpos);
            gso.src_mask = bm.src_mask;
            gso.drop_sources = std::max<uint32_t>(1u, static_cast<uint32_t>(__builtin_popcount(bm.src_mask)));
            gso.total_sources = K;
            res.streams.push_back(std::move(gso));
            if (res.streams.size() >= 8) break;
        }

        if (!res.streams.empty()) {
            float mx = res.streams[0].score;
            float sum = 0.0f;
            for (auto& s : res.streams) { s.display_ml = std::exp(std::max(-20.0f, s.score - mx)); sum += s.display_ml; }
            for (auto& s : res.streams) { s.display_ml = sum > 0.0f ? (100.0f * s.display_ml / sum) : 0.0f; }
        }
        return res;
    }
};

} // namespace gllm
