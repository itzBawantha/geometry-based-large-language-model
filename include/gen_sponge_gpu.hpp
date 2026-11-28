#pragma once

// =============================================================================
// 100% GPU-Native CUDA PTX Phase 2 Generative 5-Sphere Engine (`GGEN` v1)
//
// Uploads the entire 89.65 MB zero-text-blob generative sponge directly into
// NVIDIA GPU VRAM (~180 MB total) and executes:
//   - Sphere 4 Bayes Multi-Drop Concept Collision (`gpu_bayes_concept_pour`)
//   - Top-48 Concept Selection & Knowledge Field (`gpu_select_top48_kfield`)
//   - Parallel <BOS> Beam Initialization (`gpu_init_beams`)
//   - 25-Step Parallel 28-Beam Trigram/Bigram Expansion & Pruning on GPU
//   - Final Stream Selection (`gpu_finalize_streams`)
//
// Host CPU ONLY converts the input string to <=24 integer word IDs and maps the
// final <=32 winning word-ID sequences back to text via `kaikki_lexicon.bin`!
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

class GpuGenerativeEngine {
public:
    static constexpr uint32_t kTriEmptySent = 0xFFFFFFFDu;
    static constexpr uint32_t kMaxTouched   = 262144u;
    static constexpr uint32_t kMaxFinished  = 1024u;
    static constexpr uint32_t kTopConcepts  = 96u;

    uint32_t tri_hash_size = 1u << 20;
    uint32_t tri_hash_mask = (1u << 20) - 1u;

    CUmodule   mod = nullptr;
    CUfunction fn_pour = nullptr, fn_rec_pour = nullptr, fn_collect = nullptr, fn_top96 = nullptr;
    CUfunction fn_init_beams = nullptr, fn_expand = nullptr, fn_prune = nullptr;
    CUfunction fn_finalize = nullptr, fn_clear = nullptr;
    CUevent    ev_s = nullptr, ev_e = nullptr;

    // Static VRAM tables
    CUdeviceptr d_q2a_off = 0, d_q2a_cnt = 0, d_q2a_invpq = 0, d_q2a_edges = 0;
    CUdeviceptr d_q2s_off = 0, d_q2s_cnt = 0, d_q2s_invps = 0, d_q2s_edges = 0;
    CUdeviceptr d_bi_off  = 0, d_bi_cnt  = 0, d_bi_invtot = 0, d_bi_edges  = 0;
    CUdeviceptr d_bos_edges = 0;
    CUdeviceptr d_tri_ht = 0, d_tri_spans = 0, d_tri_edges = 0;
    CUdeviceptr d_log_aw_hits = 0, d_primary_pos = 0;

    // Per-query working VRAM buffers
    CUdeviceptr d_q_wids = 0, d_log_vp = 0;
    CUdeviceptr d_acc_energy = 0, d_acc_mask = 0, d_start_energy = 0;
    CUdeviceptr d_kfield = 0, d_concept_mask = 0;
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

    static inline uint32_t tri_hash(uint32_t w1, uint32_t w2, uint32_t mask) {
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
        CU_CHECK(cuModuleGetFunction(&fn_pour,       mod, "gpu_bayes_concept_pour"));
        CU_CHECK(cuModuleGetFunction(&fn_rec_pour,   mod, "gpu_recurrent_pour"));
        CU_CHECK(cuModuleGetFunction(&fn_collect,    mod, "gpu_collect_active"));
        CU_CHECK(cuModuleGetFunction(&fn_top96,      mod, "gpu_select_top96_kfield"));
        CU_CHECK(cuModuleGetFunction(&fn_init_beams, mod, "gpu_init_beams"));
        CU_CHECK(cuModuleGetFunction(&fn_expand,     mod, "gpu_beam_expand_step"));
        CU_CHECK(cuModuleGetFunction(&fn_prune,      mod, "gpu_beam_prune_step"));
        CU_CHECK(cuModuleGetFunction(&fn_finalize,   mod, "gpu_finalize_streams"));
        CU_CHECK(cuModuleGetFunction(&fn_clear,      mod, "gpu_clear_touched"));
        CU_CHECK(cuEventCreate(&ev_s, 0));
        CU_CHECK(cuEventCreate(&ev_e, 0));
        return true;
    }

    void free_vram() {
        auto freep = [](CUdeviceptr& p) { if (p) { cuMemFree_v2(p); p = 0; } };
        freep(d_q2a_off); freep(d_q2a_cnt); freep(d_q2a_invpq); freep(d_q2a_edges);
        freep(d_q2s_off); freep(d_q2s_cnt); freep(d_q2s_invps); freep(d_q2s_edges);
        freep(d_bi_off);  freep(d_bi_cnt);  freep(d_bi_invtot); freep(d_bi_edges);
        freep(d_bos_edges);
        freep(d_tri_ht); freep(d_tri_spans); freep(d_tri_edges);
        freep(d_log_aw_hits); freep(d_primary_pos);
        freep(d_q_wids); freep(d_log_vp);
        freep(d_acc_energy); freep(d_acc_mask); freep(d_start_energy);
        freep(d_kfield); freep(d_concept_mask);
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
        auto alloc_zero = [&](CUdeviceptr& dst, size_t bytes) {
            size_t ab = std::max<size_t>(16u, (bytes + 3u) & ~size_t(3u));
            CU_CHECK(cuMemAlloc_v2(&dst, ab));
            CU_CHECK(cuMemsetD32_v2(dst, 0u, ab / 4u));
            vram_bytes += ab;
        };

        // 1. Flat CSR index arrays for q2a, q2s, bi
        std::vector<uint32_t> off(num_words, 0u), cnt(num_words, 0u);
        std::vector<float> flt(num_words, 0.0f);

        for (uint32_t w = 0; w < num_words; ++w) {
            off[w] = gs.q2a_idx[w].edge_off;
            cnt[w] = gs.q2a_idx[w].edge_cnt;
            flt[w] = gs.q2a_idx[w].total_count > 0 ? static_cast<float>(std::log(N_qa / static_cast<double>(gs.q2a_idx[w].total_count))) : 0.0f;
        }
        alloc_copy(d_q2a_off,   off.data(), off.size() * 4);
        alloc_copy(d_q2a_cnt,   cnt.data(), cnt.size() * 4);
        alloc_copy(d_q2a_invpq, flt.data(), flt.size() * 4);
        alloc_copy(d_q2a_edges, gs.q2a_edges.data(), gs.q2a_edges.size() * sizeof(GenTargetEdge));

        for (uint32_t w = 0; w < num_words; ++w) {
            off[w] = gs.q2s_idx[w].edge_off;
            cnt[w] = gs.q2s_idx[w].edge_cnt;
            flt[w] = gs.q2s_idx[w].total_count > 0 ? static_cast<float>(std::log(N_qa / static_cast<double>(gs.q2s_idx[w].total_count))) : 0.0f;
        }
        alloc_copy(d_q2s_off,   off.data(), off.size() * 4);
        alloc_copy(d_q2s_cnt,   cnt.data(), cnt.size() * 4);
        alloc_copy(d_q2s_invps, flt.data(), flt.size() * 4);
        alloc_copy(d_q2s_edges, gs.q2s_edges.data(), gs.q2s_edges.size() * sizeof(GenTargetEdge));

        for (uint32_t w = 0; w < num_words; ++w) {
            off[w] = gs.bi_idx[w].edge_off;
            cnt[w] = gs.bi_idx[w].edge_cnt;
            flt[w] = gs.bi_idx[w].total_count > 0 ? static_cast<float>(1.0 / static_cast<double>(gs.bi_idx[w].total_count)) : 0.0f;
        }
        alloc_copy(d_bi_off,    off.data(), off.size() * 4);
        alloc_copy(d_bi_cnt,    cnt.data(), cnt.size() * 4);
        alloc_copy(d_bi_invtot, flt.data(), flt.size() * 4);
        alloc_copy(d_bi_edges,  gs.bi_edges.data(), gs.bi_edges.size() * sizeof(GenTargetEdge));

        // <BOS> edges
        bos_cnt    = gs.bos_bi_span.edge_cnt;
        bos_invtot = gs.bos_bi_span.total_count > 0 ? static_cast<float>(1.0 / static_cast<double>(gs.bos_bi_span.total_count)) : 0.0f;
        if (bos_cnt > 0) {
            alloc_copy(d_bos_edges, gs.bi_edges.data() + gs.bos_bi_span.edge_off, bos_cnt * sizeof(GenTargetEdge));
        } else {
            alloc_zero(d_bos_edges, 16);
        }

        // 2. Dynamically-sized GPU open-addressing trigram hash table (<= 50% load factor, O(1) probe on GPU!)
        tri_hash_size = 1u << 20;
        while (tri_hash_size < gs.tri_spans.size() * 2u) tri_hash_size <<= 1;
        tri_hash_mask = tri_hash_size - 1u;
        std::vector<GpuTriHashSlot> htab(tri_hash_size, {kTriEmptySent, 0u, 0u, 0u});
        std::vector<GpuTriSpanRec>  tspans(gs.tri_spans.size());
        uint32_t max_probe = 0;
        for (uint32_t i = 0; i < gs.tri_spans.size(); ++i) {
            const auto& ts = gs.tri_spans[i];
            tspans[i] = {ts.edge_off, ts.edge_cnt, 1.0f / static_cast<float>(std::max<uint32_t>(1u, ts.total_count)), 0u};
            uint32_t slot = tri_hash(ts.w1, ts.w2, tri_hash_mask);
            uint32_t pr = 0;
            while (htab[slot].w1 != kTriEmptySent) {
                slot = (slot + 1u) & tri_hash_mask;
                pr++;
            }
            if (pr > max_probe) max_probe = pr;
            htab[slot] = {ts.w1, ts.w2, i, 0u};
        }
        alloc_copy(d_tri_ht,    htab.data(),   htab.size()   * sizeof(GpuTriHashSlot));
        alloc_copy(d_tri_spans, tspans.data(), tspans.size() * sizeof(GpuTriSpanRec));
        alloc_copy(d_tri_edges, gs.tri_edges.data(), gs.tri_edges.size() * sizeof(GenTargetEdge));

        // 3. log_aw_hits (-1.0f sentinel where aw_hits == 0) + primary_pos
        std::vector<float> law(num_words, -1.0f);
        for (uint32_t w = 0; w < num_words; ++w) {
            if (gs.aw_hits[w] > 0) law[w] = gs.log_aw_hits[w];
        }
        alloc_copy(d_log_aw_hits, law.data(), law.size() * 4);

        std::vector<uint8_t> ppos(num_words, 11u);
        for (uint32_t w = 0; w < std::min(num_words, lex.num_words); ++w) ppos[w] = lex.primary_pos[w];
        alloc_copy(d_primary_pos, ppos.data(), ppos.size());

        // 4. Per-query GPU scratch buffers
        alloc_zero(d_q_wids, 32 * 4);
        alloc_zero(d_log_vp, 12 * 4);
        alloc_zero(d_acc_energy,   static_cast<size_t>(num_words) * 4);
        alloc_zero(d_acc_mask,     static_cast<size_t>(num_words) * 4);
        alloc_zero(d_start_energy, static_cast<size_t>(num_words) * 4);
        alloc_zero(d_kfield,       static_cast<size_t>(num_words) * 4);
        alloc_zero(d_concept_mask, static_cast<size_t>(num_words) * 4);

        alloc_zero(d_touched,        static_cast<size_t>(kMaxTouched) * sizeof(GpuConceptRec));
        alloc_zero(d_touched_cnt,    4);
        alloc_zero(d_touched_starts, static_cast<size_t>(kMaxTouched) * 4);
        alloc_zero(d_tstart_cnt,     4);
        alloc_zero(d_top_concepts,   kTopConcepts * sizeof(GpuConceptRec));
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
        std::cout << "[GPU-GEN] Uploaded 100% GPU Generative Sponge to VRAM ("
                  << (static_cast<double>(vram_bytes) / (1024.0 * 1024.0))
                  << " MB, tri_hash max_probe=" << max_probe << ")\n";
        return true;
    }

    // 100% ON-GPU MULTI-SENTENCE GENERATIVE SYNTHESIS (up to 96 tokens + recurrent Sphere-4 memory!)
    template <typename LexT>
    GenWaveResult generate_gpu(const GenerativeSponge& gs, const LexT& lex,
                               const std::string& q_text, int max_gen_words = 88) {
        GenWaveResult res;
        if (!ready || !gs.loaded()) return res;

        // Host micro-step 1 (<0.1ms): Sphere 0 chars -> <=24 integer word IDs + Sphere 2 POS valve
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
        for (const auto& et : res.enc_tokens) {
            if (!seen_q.insert(et.word_id).second) continue;
            if (et.word_id < num_words && gs.q2a_idx[et.word_id].edge_cnt > 0 && res.q_active_wids.size() < 24) {
                res.q_active_wids.push_back(et.word_id);
                res.q_active_pos.push_back(et.pos_id);
            }
        }
        uint32_t K = static_cast<uint32_t>(res.q_active_wids.size());
        if (K == 0) return res;

        // Upload tiny query payload (<= 144 bytes total!) & execute ENTIRE pipeline on GPU!
        CU_CHECK(cuEventRecord(ev_s, nullptr));

        CU_CHECK(cuMemcpyHtoD_v2(d_q_wids, res.q_active_wids.data(), K * sizeof(uint32_t)));
        CU_CHECK(cuMemcpyHtoD_v2(d_log_vp, h_log_vp, sizeof(h_log_vp)));
        CU_CHECK(cuMemsetD32_v2(d_touched_cnt, 0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_tstart_cnt,  0u, 1));
        CU_CHECK(cuMemsetD32_v2(d_fin_cnt,     0u, 1));

        // 1. Sphere 4 Parallel Bayes Concept Pour on GPU!
        uint32_t nw = num_words;
        void* a_pour[] = {&d_q_wids, &K, &nw, &d_q2a_off, &d_q2a_cnt, &d_q2a_invpq, &d_q2a_edges,
                          &d_q2s_off, &d_q2s_cnt, &d_q2s_invps, &d_q2s_edges,
                          &d_log_aw_hits, &d_acc_energy, &d_acc_mask, &d_start_energy};
        CU_CHECK(cuLaunchKernel(fn_pour, K, 1, 1, 256, 1, 1, 0, nullptr, a_pour, nullptr));

        // 2. Collect Active Touched Words on GPU!
        float log_N = static_cast<float>(std::log(static_cast<double>(std::max<uint32_t>(1u, qa_count))));
        uint32_t max_t = kMaxTouched;
        void* a_coll[] = {&nw, &log_N, &d_log_aw_hits, &d_acc_energy, &d_acc_mask, &d_start_energy,
                          &d_touched, &d_touched_cnt, &max_t, &d_touched_starts, &d_tstart_cnt};
        CU_CHECK(cuLaunchKernel(fn_collect, (nw + 255u) / 256u, 1, 1, 256, 1, 1, 0, nullptr, a_coll, nullptr));

        // 3. Exact Top-96 Concept Selection & Live Knowledge Field in VRAM!
        void* a_top96[] = {&d_touched, &d_touched_cnt, &max_t, &d_top_concepts, &d_top_cnt, &d_kfield, &d_concept_mask};
        CU_CHECK(cuLaunchKernel(fn_top96, 1, 1, 1, 256, 1, 1, 0, nullptr, a_top96, nullptr));

        // 4. Parallel <BOS> + Concept Seed Beam Init on GPU!
        uint32_t bcnt = bos_cnt;
        float binv = bos_invtot;
        void* a_init[] = {&d_bos_edges, &bcnt, &binv, &nw, &d_top_concepts, &d_top_cnt,
                          &d_kfield, &d_start_energy, &d_acc_mask, &d_primary_pos, &d_log_vp,
                          &d_beams_a, &d_nbeams_a, &d_start_scores, &d_start_wids};
        CU_CHECK(cuLaunchKernel(fn_init_beams, 1, 1, 1, 256, 1, 1, 0, nullptr, a_init, nullptr));

        // 5. Multi-Sentence Parallel 28-Beam Walk (up to 120 tokens) + Recurrent Sphere-4 Working Memory!
        CUdeviceptr cur_b = d_beams_a, nxt_b = d_beams_b;
        CUdeviceptr cur_n = d_nbeams_a, nxt_n = d_nbeams_b;
        uint32_t hmask = tri_hash_mask, max_fin = kMaxFinished;
        uint32_t base_w = lex.base_word_count ? lex.base_word_count : nw;
        int steps = std::min(120, max_gen_words);
        for (int step = 1; step < steps; ++step) {
            // Every 16 tokens, trigger Recurrent Sphere-4 Working Memory from the active frontier!
            if (step % 16 == 0) {
                void* a_rec[] = {&cur_b, &cur_n, &base_w, &nw, &d_q2a_off, &d_q2a_cnt, &d_q2a_invpq, &d_q2a_edges,
                                 &d_log_aw_hits, &d_acc_mask, &d_kfield, &d_touched, &d_touched_cnt};
                CU_CHECK(cuLaunchKernel(fn_rec_pour, 6, 1, 1, 256, 1, 1, 0, nullptr, a_rec, nullptr));
            }
            void* a_exp[] = {&cur_b, &cur_n, &nw, &d_bi_off, &d_bi_cnt, &d_bi_invtot, &d_bi_edges,
                             &d_tri_ht, &hmask, &d_tri_spans, &d_tri_edges,
                             &d_kfield, &d_concept_mask, &d_step_cands, &d_finished, &d_fin_cnt, &max_fin};
            CU_CHECK(cuLaunchKernel(fn_expand, 28, 1, 1, 128, 1, 1, 0, nullptr, a_exp, nullptr));

            void* a_prn[] = {&cur_b, &cur_n, &d_step_cands, &nxt_b, &nxt_n};
            CU_CHECK(cuLaunchKernel(fn_prune, 1, 1, 1, 256, 1, 1, 0, nullptr, a_prn, nullptr));

            std::swap(cur_b, nxt_b);
            std::swap(cur_n, nxt_n);
        }

        // 6. Finalize Top-32 Streams on GPU (ranked by exact per-token mean flow!)
        void* a_fin[] = {&cur_b, &cur_n, &d_finished, &d_fin_cnt, &max_fin, &d_top_streams, &d_top_stream_cnt};
        CU_CHECK(cuLaunchKernel(fn_finalize, 1, 1, 1, 256, 1, 1, 0, nullptr, a_fin, nullptr));

        // 7. Reset ONLY touched VRAM words on GPU!
        void* a_clr[] = {&d_touched, &d_touched_cnt, &d_touched_starts, &d_tstart_cnt, &max_t,
                         &d_acc_energy, &d_acc_mask, &d_kfield, &d_concept_mask, &d_start_energy};
        CU_CHECK(cuLaunchKernel(fn_clear, (kMaxTouched + 255u) / 256u, 1, 1, 256, 1, 1, 0, nullptr, a_clr, nullptr));

        CU_CHECK(cuEventRecord(ev_e, nullptr));
        CU_CHECK(cuEventSynchronize(ev_e));
        CU_CHECK(cuEventElapsedTime(&last_gpu_ms, ev_s, ev_e));

        // Download ONLY tiny winning outputs (~17 KB total!)
        uint32_t h_top_c_cnt = 0, h_top_s_cnt = 0;
        GpuConceptRec h_concepts[kTopConcepts];
        GpuBeamRec    h_streams[32];
        CU_CHECK(cuMemcpyDtoH_v2(&h_top_c_cnt, d_top_cnt, sizeof(uint32_t)));
        CU_CHECK(cuMemcpyDtoH_v2(&h_top_s_cnt, d_top_stream_cnt, sizeof(uint32_t)));
        if (h_top_c_cnt > kTopConcepts) h_top_c_cnt = kTopConcepts;
        if (h_top_s_cnt > 32) h_top_s_cnt = 32;
        if (h_top_c_cnt > 0) CU_CHECK(cuMemcpyDtoH_v2(h_concepts, d_top_concepts, h_top_c_cnt * sizeof(GpuConceptRec)));
        if (h_top_s_cnt > 0) CU_CHECK(cuMemcpyDtoH_v2(h_streams,  d_top_streams,  h_top_s_cnt * sizeof(GpuBeamRec)));

        res.top_concepts.reserve(h_top_c_cnt);
        for (uint32_t i = 0; i < h_top_c_cnt; ++i) {
            res.top_concepts.push_back({h_concepts[i].wid, h_concepts[i].energy, h_concepts[i].drops, h_concepts[i].mask});
        }

        // Map winning integer word_ids + punctuation tokens to natural text via kaikki_lexicon.bin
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
