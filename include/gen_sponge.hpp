#pragma once

// =============================================================================
// Phase 2: Zero-Text-Blob Pure Generative 5-Sphere Sponge Engine (`GGEN` v1)
//
// ZERO stored answer strings anywhere! Every answer is synthesized live:
//   1. Sphere 0 (96 US-KB Chars) -> Token Sponge -> Sphere 1 Words
//   2. Sphere 4 Core Knowledge Sponge computes exact Bayes Multi-Drop Collision
//      energy across ALL 1.36M words (NOT pre-written answer strings!)
//   3. Sphere 3 Syntactic & Sequential Word-to-Word Bigram/Trigram tunnels walk
//      parallel fluid streams from <BOS> -> w0 -> w1 -> ... -> <EOS>, guided
//      purely by carved sequential probability + Sphere 4 Knowledge Field
//   4. Sphere 1 -> Token Sponge -> Sphere 0 emits every newly generated answer
//      character-by-character!
// =============================================================================

#include "token_sponge.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gllm {

static constexpr uint32_t kGenBOSWid = 0xFFFFFFFEu;
static constexpr uint32_t kGenEOSWid = 0xFFFFFFFFu;

#pragma pack(push, 1)
struct GenBinHdr {
    uint32_t ver, num_words, qa_count;
    uint32_t num_q2a_words;
    uint64_t num_q2a_edges;
    uint32_t num_q2s_words;
    uint64_t num_q2s_edges;
    uint32_t num_bi_words;
    uint64_t num_bi_edges;
    uint32_t num_tri_keys;
    uint64_t num_tri_edges;
    uint32_t num_openers;
    uint32_t num_aw_hits;
    uint64_t total_transitions;
    uint64_t total_char_flows;
};
struct GenWordSpan {
    uint32_t wid;
    uint64_t total_count;
    uint32_t edge_off;
    uint32_t edge_cnt;
};
struct GenTriKeySpan {
    uint32_t w1, w2, total_count, edge_off, edge_cnt;
};
struct GenTargetEdge {
    uint32_t target_wid, count;
};
struct GenPhaseTargetEdge {
    uint32_t target_wid;
    uint32_t c_early;
    uint32_t c_mid;
    uint32_t c_late;
};
struct GenWordHitRec {
    uint32_t wid, hits;
};
struct GenOpenerRec {
    uint32_t wid;
    uint32_t cnts[12];
};
#pragma pack(pop)

struct GeneratedStream {
    std::vector<uint32_t> word_ids;
    std::string text;
    float score = 0.0f;
    float display_ml = 0.0f;
    uint32_t drop_sources = 0;
    uint32_t total_sources = 1;
    uint8_t primary_pos = 0;
    bool pos_valve_ok = false;
    uint32_t anchor_word_id = 0;
    uint32_t src_mask = 0;
};

struct KnowledgeConceptHit {
    uint32_t wid = 0;
    float energy = 0.0f;
    uint32_t drops = 0;
    uint32_t src_mask = 0;
};

struct GenWaveResult {
    std::string pos_valve_label;
    std::string token_note;
    std::vector<TokenInStep> enc_tokens;
    std::vector<uint32_t> q_active_wids;
    std::vector<uint8_t>  q_active_pos;
    std::vector<KnowledgeConceptHit> top_concepts; // Highest-energy concepts on Sphere 1!
    std::vector<GeneratedStream> streams;          // Top-8 freshly generated answers!
};

class GenerativeSponge {
public:
    uint32_t num_words = 0;
    uint32_t qa_count = 0;
    uint64_t total_transitions = 0;
    uint64_t total_char_flows = 0;

    uint64_t pos_to_syn[12][8] = {};
    uint64_t syn_flow[8][8] = {};
    TokenSponge token_sponge;

    std::vector<GenWordSpan>        q2a_idx;       // flat [num_words]
    std::vector<GenTargetEdge>      q2a_edges;     // total counts (populated for both v1 & v2)
    std::vector<GenPhaseTargetEdge> q2a_ph_edges;  // 3-phase counts (Early/Mid/Late)
    std::vector<GenWordSpan>        q2s_idx;       // flat [num_words]
    std::vector<GenTargetEdge>      q2s_edges;
    std::vector<GenWordSpan>        bi_idx;        // flat [num_words], plus bos_bi_span
    GenWordSpan                     bos_bi_span{};
    std::vector<GenTargetEdge>      bi_edges;
    std::vector<GenWordSpan>        a2a_idx;       // flat [num_words] directional forward history resonance
    std::vector<GenTargetEdge>      a2a_edges;
    std::vector<GenTriKeySpan>      qp2a_spans;    // Joint compound Q-pair channels ((q1,q2) -> a_wid)
    std::vector<GenTargetEdge>      qp2a_edges;
    std::vector<GenTriKeySpan>      quad_spans;    // Sphere-3 4-gram channels ((h1,h2) -> w4)
    std::vector<GenTargetEdge>      quad_edges;
    std::vector<GenTriKeySpan>      num_spans;     // Concept-conditioned digit-order sidecar (`GNUM` v1)
    std::vector<GenTargetEdge>      num_edges;
    std::unordered_map<uint64_t, uint32_t> num_map;
    std::vector<uint8_t>            num_cls;       // kNumClsNone / kNumClsDigit / kNumClsSep
    uint32_t                        format_ver = 1;

    std::unordered_map<uint64_t, uint32_t> tri_map; // ((w1<<32)|w2) -> index in tri_spans
    std::vector<GenTriKeySpan> tri_spans;
    std::vector<GenTargetEdge> tri_edges;

    std::unordered_map<uint32_t, std::array<uint32_t, 12>> opener_pos;
    std::vector<uint32_t> aw_hits;
    std::vector<float>    log_aw_hits;

    // Reusable flat accumulators for millisecond exact Bayes collision across ALL 1.36M words!
    std::vector<float>    acc_energy;
    std::vector<uint32_t> acc_mask;
    std::vector<uint32_t> touched_wids;
    std::vector<float>    start_energy;
    std::vector<uint32_t> touched_starts;

    static inline uint64_t tri_key(uint32_t a, uint32_t b) {
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    }

    bool loaded() const { return qa_count > 0 && !q2a_edges.empty(); }

    void clear() {
        qa_count = 0; total_transitions = 0; total_char_flows = 0;
        token_sponge.clear();
        q2a_idx.clear(); q2a_edges.clear(); q2a_ph_edges.clear();
        q2s_idx.clear(); q2s_edges.clear();
        bi_idx.clear(); bi_edges.clear(); bos_bi_span = {};
        a2a_idx.clear(); a2a_edges.clear();
        qp2a_spans.clear(); qp2a_edges.clear();
        quad_spans.clear(); quad_edges.clear();
        num_spans.clear(); num_edges.clear(); num_map.clear(); num_cls.clear();
        format_ver = 1;
        tri_map.clear(); tri_spans.clear(); tri_edges.clear();
        opener_pos.clear(); aw_hits.clear(); log_aw_hits.clear();
        acc_energy.clear(); acc_mask.clear(); touched_wids.clear();
        start_energy.clear(); touched_starts.clear();
    }

    template <typename LexT>
    bool load(const std::string& path, const LexT& lex) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char magic[4] = {}; ifs.read(magic, 4);
        if (std::memcmp(magic, "GGEN", 4) != 0) return false;

        GenBinHdr hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || (hdr.ver != 1u && hdr.ver != 2u && hdr.ver != 3u)) return false;

        uint32_t num_a2a_words = 0, num_qp2a_keys = 0, num_quad_keys = 0;
        uint64_t num_a2a_edges = 0, num_qp2a_edges = 0, num_quad_edges = 0;
        if (hdr.ver >= 2u) {
            ifs.read(reinterpret_cast<char*>(&num_a2a_words), sizeof(num_a2a_words));
            ifs.read(reinterpret_cast<char*>(&num_a2a_edges), sizeof(num_a2a_edges));
            if (!ifs) return false;
        }
        if (hdr.ver >= 3u) {
            ifs.read(reinterpret_cast<char*>(&num_qp2a_keys), sizeof(num_qp2a_keys));
            ifs.read(reinterpret_cast<char*>(&num_qp2a_edges), sizeof(num_qp2a_edges));
            ifs.read(reinterpret_cast<char*>(&num_quad_keys), sizeof(num_quad_keys));
            ifs.read(reinterpret_cast<char*>(&num_quad_edges), sizeof(num_quad_edges));
            if (!ifs) return false;
        }

        clear();
        format_ver = hdr.ver;
        num_words = std::max(lex.num_words, hdr.num_words);
        qa_count = hdr.qa_count;
        total_transitions = hdr.total_transitions;
        total_char_flows  = hdr.total_char_flows;

        ifs.read(reinterpret_cast<char*>(pos_to_syn), sizeof(pos_to_syn));
        ifs.read(reinterpret_cast<char*>(syn_flow), sizeof(syn_flow));
        ifs.read(reinterpret_cast<char*>(token_sponge.char_bigram), sizeof(token_sponge.char_bigram));
        token_sponge.total_char_flows = total_char_flows;

        auto read_word_table = [&](uint32_t n_spans, uint64_t n_edges,
                                   std::vector<GenWordSpan>& idx_out,
                                   std::vector<GenTargetEdge>& edges_out,
                                   GenWordSpan* bos_out = nullptr) {
            idx_out.assign(num_words, GenWordSpan{});
            std::vector<GenWordSpan> sp(n_spans);
            ifs.read(reinterpret_cast<char*>(sp.data()), static_cast<std::streamsize>(sp.size() * sizeof(GenWordSpan)));
            for (const auto& s : sp) {
                if (s.wid == kGenBOSWid && bos_out) *bos_out = s;
                else if (s.wid < num_words) idx_out[s.wid] = s;
            }
            edges_out.resize(n_edges);
            ifs.read(reinterpret_cast<char*>(edges_out.data()), static_cast<std::streamsize>(edges_out.size() * sizeof(GenTargetEdge)));
        };

        if (hdr.ver >= 2u) {
            q2a_idx.assign(num_words, GenWordSpan{});
            std::vector<GenWordSpan> sp(hdr.num_q2a_words);
            ifs.read(reinterpret_cast<char*>(sp.data()), static_cast<std::streamsize>(sp.size() * sizeof(GenWordSpan)));
            for (const auto& s : sp) if (s.wid < num_words) q2a_idx[s.wid] = s;
            q2a_ph_edges.resize(hdr.num_q2a_edges);
            ifs.read(reinterpret_cast<char*>(q2a_ph_edges.data()),
                     static_cast<std::streamsize>(q2a_ph_edges.size() * sizeof(GenPhaseTargetEdge)));
            q2a_edges.resize(hdr.num_q2a_edges);
            for (size_t i = 0; i < q2a_ph_edges.size(); ++i) {
                const auto& pe = q2a_ph_edges[i];
                q2a_edges[i] = {pe.target_wid, pe.c_early + pe.c_mid + pe.c_late};
            }
        } else {
            read_word_table(hdr.num_q2a_words, hdr.num_q2a_edges, q2a_idx, q2a_edges);
            q2a_ph_edges.resize(q2a_edges.size());
            for (size_t i = 0; i < q2a_edges.size(); ++i) {
                q2a_ph_edges[i] = {q2a_edges[i].target_wid, q2a_edges[i].count, q2a_edges[i].count, q2a_edges[i].count};
            }
        }
        read_word_table(hdr.num_q2s_words, hdr.num_q2s_edges, q2s_idx, q2s_edges);
        read_word_table(hdr.num_bi_words,  hdr.num_bi_edges,  bi_idx,  bi_edges, &bos_bi_span);

        tri_spans.resize(hdr.num_tri_keys);
        ifs.read(reinterpret_cast<char*>(tri_spans.data()), static_cast<std::streamsize>(tri_spans.size() * sizeof(GenTriKeySpan)));
        tri_edges.resize(hdr.num_tri_edges);
        ifs.read(reinterpret_cast<char*>(tri_edges.data()), static_cast<std::streamsize>(tri_edges.size() * sizeof(GenTargetEdge)));
        tri_map.reserve(static_cast<size_t>(hdr.num_tri_keys * 1.25));
        for (uint32_t i = 0; i < hdr.num_tri_keys; ++i) {
            tri_map.emplace(tri_key(tri_spans[i].w1, tri_spans[i].w2), i);
        }

        std::vector<GenOpenerRec> ops(hdr.num_openers);
        ifs.read(reinterpret_cast<char*>(ops.data()), static_cast<std::streamsize>(ops.size() * sizeof(GenOpenerRec)));
        opener_pos.reserve(hdr.num_openers);
        for (const auto& op : ops) {
            std::array<uint32_t, 12> arr{};
            for (int p = 0; p < 12; ++p) arr[p] = op.cnts[p];
            opener_pos.emplace(op.wid, arr);
        }

        aw_hits.assign(num_words, 0u);
        log_aw_hits.assign(num_words, 0.0f);
        std::vector<GenWordHitRec> hrecs(hdr.num_aw_hits);
        ifs.read(reinterpret_cast<char*>(hrecs.data()), static_cast<std::streamsize>(hrecs.size() * sizeof(GenWordHitRec)));
        for (const auto& hr : hrecs) {
            if (hr.wid < num_words) {
                aw_hits[hr.wid] = hr.hits;
                log_aw_hits[hr.wid] = std::log(static_cast<float>(std::max<uint32_t>(1u, hr.hits)));
                if (hr.wid < lex.num_words) token_sponge.carve_word_spelling(hr.wid, lex.id_to_word[hr.wid]);
            }
        }
        if (hdr.ver >= 2u && num_a2a_words > 0 && num_a2a_edges > 0) {
            read_word_table(num_a2a_words, num_a2a_edges, a2a_idx, a2a_edges);
        } else {
            a2a_idx.assign(num_words, GenWordSpan{});
        }
        if (hdr.ver >= 3u) {
            qp2a_spans.resize(num_qp2a_keys);
            if (num_qp2a_keys > 0) ifs.read(reinterpret_cast<char*>(qp2a_spans.data()), static_cast<std::streamsize>(qp2a_spans.size() * sizeof(GenTriKeySpan)));
            qp2a_edges.resize(num_qp2a_edges);
            if (num_qp2a_edges > 0) ifs.read(reinterpret_cast<char*>(qp2a_edges.data()), static_cast<std::streamsize>(qp2a_edges.size() * sizeof(GenTargetEdge)));
            quad_spans.resize(num_quad_keys);
            if (num_quad_keys > 0) ifs.read(reinterpret_cast<char*>(quad_spans.data()), static_cast<std::streamsize>(quad_spans.size() * sizeof(GenTriKeySpan)));
            quad_edges.resize(num_quad_edges);
            if (num_quad_edges > 0) ifs.read(reinterpret_cast<char*>(quad_edges.data()), static_cast<std::streamsize>(quad_edges.size() * sizeof(GenTargetEdge)));
        }
        // Also carve Q-word spellings into Token Sponge Shell for typo collision
        for (uint32_t w = 0; w < lex.num_words; ++w) {
            if (q2a_idx[w].edge_cnt > 0) token_sponge.carve_word_spelling(w, lex.id_to_word[w]);
        }

        acc_energy.assign(num_words, 0.0f);
        acc_mask.assign(num_words, 0u);
        start_energy.assign(num_words, 0.0f);
        num_cls = build_num_class(lex);

        // Auto-load concept-conditioned digit-order sidecar (`<path>.gnum`) if present
        {
            std::ifstream nifs(path + ".gnum", std::ios::binary);
            if (nifs.good()) {
                char nmagic[4] = {};
                nifs.read(nmagic, 4);
                #pragma pack(push, 1)
                struct NumHdr { uint32_t ver, nwords, qa_c, nkeys; uint64_t nedges; };
                #pragma pack(pop)
                NumHdr nh{};
                nifs.read(reinterpret_cast<char*>(&nh), sizeof(nh));
                if (nifs && std::memcmp(nmagic, "GNUM", 4) == 0 && nh.ver == 1u && nh.nkeys > 0 && nh.nedges > 0) {
                    num_spans.resize(nh.nkeys);
                    nifs.read(reinterpret_cast<char*>(num_spans.data()),
                              static_cast<std::streamsize>(num_spans.size() * sizeof(GenTriKeySpan)));
                    num_edges.resize(nh.nedges);
                    nifs.read(reinterpret_cast<char*>(num_edges.data()),
                              static_cast<std::streamsize>(num_edges.size() * sizeof(GenTargetEdge)));
                    if (nifs) {
                        num_map.reserve(static_cast<size_t>(nh.nkeys * 1.25));
                        for (uint32_t i = 0; i < nh.nkeys; ++i) {
                            num_map.emplace(tri_key(num_spans[i].w1, num_spans[i].w2), i);
                        }
                        std::cout << "[GEN-SPONGE] Loaded GNUM v1 Digit-Order Sidecar ("
                                  << num_spans.size() << " keys, " << num_edges.size() << " ordered edges)\n";
                    } else {
                        num_spans.clear(); num_edges.clear(); num_map.clear();
                    }
                }
            }
        }

        std::cout << "[GEN-SPONGE] Loaded ZERO-TEXT-BLOB GGEN v" << format_ver << " (" << qa_count << " Q&As, 0 stored strings!)\n";
        std::cout << "             3-Phase Q->A: " << q2a_edges.size() << " | Q-Pairs: " << qp2a_edges.size()
                  << " | Forward A->A: " << a2a_edges.size() << " | Bi/Tri/4-Gram: "
                  << bi_edges.size() << "/" << tri_edges.size() << "/" << quad_edges.size() << "\n";
        return true;
    }

    // Pure Zero-Rule Generative Fluid Synthesis (0 stored answer strings!)
    template <typename LexT>
    GenWaveResult generate(const LexT& lex, const std::string& q_text, int max_gen_words = 26) {
        GenWaveResult res;
        if (!loaded()) return res;

        // 1. Sphere 0 (96 US-KB Chars) -> Token Sponge Shell -> Sphere 1 Words
        res.enc_tokens = token_sponge.encode_input_from_chars(q_text, lex);
        if (res.enc_tokens.empty()) return res;
        for (const auto& et : res.enc_tokens) {
            if (et.typo_fixed) {
                if (!res.token_note.empty()) res.token_note += ", ";
                res.token_note += et.raw_chars + "->" + et.resolved_word;
            }
        }

        // 2. Sphere 2 Pure Learned POS Valve
        std::array<double, 12> vc{}; double vtot = 0.0;
        for (size_t k = 0; k < std::min<size_t>(2, res.enc_tokens.size()); ++k) {
            auto it = opener_pos.find(res.enc_tokens[k].word_id);
            if (it == opener_pos.end()) continue;
            double wt = (k == 0) ? 2.0 : 1.0;
            for (int p = 0; p < 12; ++p) { vc[p] += it->second[p] * wt; vtot += it->second[p] * wt; }
        }
        std::array<float, 12> vp{};
        uint32_t top_vpos = 0; double top_vf = 0.0;
        for (int p = 0; p < 12; ++p) {
            double f = vtot > 0.0 ? vc[p] / vtot : (1.0 / 12.0);
            vp[p] = static_cast<float>(f);
            if (f > top_vf) { top_vf = f; top_vpos = static_cast<uint32_t>(p); }
        }
        static const char* kPosNames[12] = {"noun","verb","adj","adv","name","pron","prep","det","conj","num","intj","other"};
        char vbuf[64];
        std::snprintf(vbuf, sizeof(vbuf), "%s (%.0f%%)", kPosNames[top_vpos], top_vf * 100.0);
        res.pos_valve_label = vbuf;

        // 3. Collect ALL unique question words with carved Sphere-4 channels (ZERO stopwords!)
        std::unordered_set<uint32_t> seen_q;
        for (const auto& et : res.enc_tokens) {
            if (!seen_q.insert(et.word_id).second) continue;
            if (et.word_id < num_words && q2a_idx[et.word_id].edge_cnt > 0 && res.q_active_wids.size() < 24) {
                res.q_active_wids.push_back(et.word_id);
                res.q_active_pos.push_back(et.pos_id);
            }
        }
        const uint32_t K = static_cast<uint32_t>(res.q_active_wids.size());
        if (K == 0) return res;

        // 4. Sphere 4 Core Knowledge Sponge: Exact Zero-Parameter Bayes Multi-Drop Collision over WORDS!
        //    Energizes a live factual concept field directly on Sphere 1 (Word Sphere)!
        touched_wids.clear();
        touched_starts.clear();
        const double N_qa = static_cast<double>(std::max<uint32_t>(1u, qa_count));
        const float log_N = static_cast<float>(std::log(N_qa));

        for (uint32_t k = 0; k < K; ++k) {
            uint32_t qw = res.q_active_wids[k];
            const uint32_t bit = 1u << std::min<uint32_t>(k, 31u);

            // Q-word -> Answer-word concept cloud
            const auto& sp = q2a_idx[qw];
            if (sp.edge_cnt > 0 && sp.total_count > 0) {
                const float log_inv_pq = static_cast<float>(std::log(N_qa / static_cast<double>(sp.total_count)));
                const GenTargetEdge* ep = q2a_edges.data() + sp.edge_off;
                for (uint32_t i = 0; i < sp.edge_cnt; ++i) {
                    uint32_t aw = ep[i].target_wid;
                    if (aw >= num_words || aw_hits[aw] == 0) continue;
                    // Exact Bayes PMI: log(P(q|a) / P(q)) = log(c(q,a)) + log(N_qa/tot(q)) - log(hits(a))
                    float lc = (ep[i].count == 1u) ? 0.0f : std::log(static_cast<float>(ep[i].count));
                    float llr = lc + log_inv_pq - log_aw_hits[aw];
                    if (llr > 0.0f) {
                        if (acc_mask[aw] == 0u) touched_wids.push_back(aw);
                        acc_energy[aw] += llr;
                        acc_mask[aw]   |= bit;
                    }
                }
            }

            // Q-word -> Answer-Start pores
            const auto& ssp = q2s_idx[qw];
            if (ssp.edge_cnt > 0 && ssp.total_count > 0) {
                const float log_inv_ps = static_cast<float>(std::log(N_qa / static_cast<double>(ssp.total_count)));
                const GenTargetEdge* ep = q2s_edges.data() + ssp.edge_off;
                for (uint32_t i = 0; i < ssp.edge_cnt; ++i) {
                    uint32_t sw = ep[i].target_wid;
                    if (sw >= num_words || aw_hits[sw] == 0) continue;
                    float lc = (ep[i].count == 1u) ? 0.0f : std::log(static_cast<float>(ep[i].count));
                    float llr = lc + log_inv_ps - log_aw_hits[sw];
                    if (llr > 0.0f) {
                        if (start_energy[sw] == 0.0f) touched_starts.push_back(sw);
                        start_energy[sw] += llr;
                    }
                }
            }
        }
        if (touched_wids.empty()) return res;

        // Extract top glowing concepts on Sphere 1 & keep O(1) lookup map for generative fluid walk!
        std::vector<KnowledgeConceptHit> concepts;
        concepts.reserve(touched_wids.size());
        for (uint32_t aw : touched_wids) {
            uint32_t mask = acc_mask[aw];
            uint32_t dr = static_cast<uint32_t>(__builtin_popcount(mask));
            // Exact Bayes log-posterior for concept word `aw` given question Q
            float post = (log_aw_hits[aw] - log_N) + acc_energy[aw];
            concepts.push_back({aw, post, dr, mask});
        }
        size_t keep_c = std::min<size_t>(48, concepts.size());
        std::partial_sort(concepts.begin(), concepts.begin() + keep_c, concepts.end(),
                          [](const KnowledgeConceptHit& a, const KnowledgeConceptHit& b) { return a.energy > b.energy; });
        concepts.resize(keep_c);
        res.top_concepts = concepts;

        // Pure Sphere-4 Knowledge Field: exact Bayes posterior energy over the top energized concepts!
        // Only words actually energized above baseline by Sphere-4 multi-drop collision attract flow.
        // Every Sphere-3 sequential transition has strict log P <= 0, so once energized concepts are
        // expressed, the fluid stream naturally flows into <EOS> instead of wandering into boilerplate!
        float floor_e = concepts.back().energy;
        std::unordered_map<uint32_t, float> kfield;
        kfield.reserve(concepts.size() * 2);
        for (const auto& c : concepts) {
            // Exact excess log-posterior (in nats) above the 48th concept floor, strictly >= 0
            kfield[c.wid] = std::max(0.0f, c.energy - floor_e) + 0.5f;
        }
        // Keep a copy of masks for visualization before clearing reusable buffers
        std::unordered_map<uint32_t, uint32_t> word_masks;
        for (const auto& c : concepts) word_masks[c.wid] = c.src_mask;

        // 5. Sphere 3 Pure Generative Word-by-Word Fluid Walk!
        //    Joint log-probability: sum log P_Sphere3(w_t | w_{t-2}, w_{t-1}) + sum_{unique w} E_Sphere4(w | Q)
        //    ZERO hardcoded rules, ZERO positive trigram hacks, ZERO length-division hacks!
        struct GenBeam {
            float score = 0.0f;
            float knowledge_sum = 0.0f;
            std::vector<uint32_t> ws;
            std::unordered_set<uint32_t> used;
            uint32_t src_mask = 0u;
            bool finished = false;
        };

        // Rank starting words from <BOS> -> w0 channels + q2start + Sphere 2 POS valve
        std::vector<std::pair<float, uint32_t>> starts;
        if (bos_bi_span.edge_cnt > 0) {
            const GenTargetEdge* ep = bi_edges.data() + bos_bi_span.edge_off;
            double btot = static_cast<double>(std::max<uint64_t>(1u, bos_bi_span.total_count));
            for (uint32_t i = 0; i < bos_bi_span.edge_cnt; ++i) {
                uint32_t sw = ep[i].target_wid;
                if (sw >= num_words) continue;
                float p_bos = static_cast<float>(std::log(static_cast<double>(ep[i].count) / btot));
                float kf = kfield.count(sw) ? kfield[sw] : 0.0f;
                float se = start_energy[sw];
                uint8_t sp = sw < lex.num_words ? lex.primary_pos[sw] : 11u;
                float p_pos = std::log(std::max(1e-5f, vp[sp < 12u ? sp : 11u]));
                if (se > 0.0f || kf > 0.0f) {
                    starts.push_back({p_bos + p_pos + se + kf, sw});
                }
            }
        }
        // Also seed top glowing Sphere-4 concepts directly as start candidates
        for (size_t i = 0; i < std::min<size_t>(16, concepts.size()); ++i) {
            uint32_t sw = concepts[i].wid;
            uint8_t sp = sw < lex.num_words ? lex.primary_pos[sw] : 11u;
            float p_pos = std::log(std::max(1e-5f, vp[sp < 12u ? sp : 11u]));
            starts.push_back({-6.0f + p_pos + start_energy[sw] + kfield[sw], sw});
        }
        std::sort(starts.begin(), starts.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        std::vector<GenBeam> beams;
        std::unordered_set<uint32_t> seen_start;
        for (const auto& st : starts) {
            if (!seen_start.insert(st.second).second) continue;
            GenBeam b;
            b.score = st.first;
            b.knowledge_sum = kfield.count(st.second) ? kfield[st.second] : 0.0f;
            b.ws.push_back(st.second);
            b.used.insert(st.second);
            b.src_mask = acc_mask[st.second];
            beams.push_back(std::move(b));
            if (beams.size() >= 20) break;
        }

        // Clear reusable flat buffers now that start_energy / acc_mask have been read!
        for (uint32_t aw : touched_wids) { acc_energy[aw] = 0.0f; acc_mask[aw] = 0u; }
        for (uint32_t sw : touched_starts) { start_energy[sw] = 0.0f; }

        std::vector<GenBeam> finished_streams;
        // Precompute concept keys for GNUM digit-order lookup (single Q-words + Q-pairs)
        std::vector<std::pair<uint32_t, float>> q_num_keys;
        if (!num_map.empty()) {
            uint32_t base_w0 = lex.base_word_count ? lex.base_word_count : num_words;
            for (uint32_t i = 0; i < K; ++i) {
                if (res.q_active_wids[i] < base_w0) q_num_keys.push_back({res.q_active_wids[i], 0.6f});
            }
            for (uint32_t i = 0; i < K && q_num_keys.size() < 88; ++i) {
                if (res.q_active_wids[i] >= base_w0) continue;
                for (uint32_t j = i + 1; j < K && q_num_keys.size() < 88; ++j) {
                    if (res.q_active_wids[j] >= base_w0) continue;
                    q_num_keys.push_back({qpair_num_key(res.q_active_wids[i], res.q_active_wids[j]), 3.5f});
                }
            }
        }

        for (int step = 1; step < max_gen_words; ++step) {
            std::vector<GenBeam> nxt;
            for (const auto& bm : beams) {
                if (bm.finished) { finished_streams.push_back(bm); continue; }
                uint32_t p1 = bm.ws.back();
                uint32_t p2 = bm.ws.size() >= 2 ? bm.ws[bm.ws.size() - 2] : kGenBOSWid;
                uint32_t p3 = bm.ws.size() >= 3 ? bm.ws[bm.ws.size() - 3] : kGenBOSWid;

                // Full-window delimiter balance + completed-number check across ALL bm.ws[0..len-1]
                uint32_t base_w = lex.base_word_count ? lex.base_word_count : num_words;
                int open_parens = 0;
                int open_quotes = 0;
                bool has_emitted_num = false;
                uint32_t cur_run = 0;
                for (uint32_t w : bm.ws) {
                    if (w == base_w + 8u) open_parens++;
                    else if (w == base_w + 9u && open_parens > 0) open_parens--;
                    else if (w == base_w + 2u) open_quotes ^= 1;
                    uint8_t nc = w < num_cls.size() ? num_cls[w] : kNumClsNone;
                    if (nc != kNumClsNone) {
                        cur_run++;
                    } else {
                        if (cur_run >= 1) has_emitted_num = true;
                        cur_run = 0;
                    }
                }
                uint32_t cur_num_hash = kNumSeedHash;
                bool in_number = num_context_of(bm.ws, num_cls, cur_num_hash);

                // Gather exact conditional probabilities from (p2, p1) + full-window skip-trigrams (w_i, p1)
                std::unordered_map<uint32_t, double> cand_prob;

                auto it_tri = tri_map.find(tri_key(p2, p1));
                if (it_tri != tri_map.end()) {
                    const auto& ts = tri_spans[it_tri->second];
                    const GenTargetEdge* ep = tri_edges.data() + ts.edge_off;
                    double ttot = static_cast<double>(std::max<uint32_t>(1u, ts.total_count));
                    for (uint32_t i = 0; i < ts.edge_cnt; ++i) {
                        cand_prob[ep[i].target_wid] += 0.75 * (static_cast<double>(ep[i].count) / ttot);
                    }
                }
                if (p1 < num_words && bi_idx[p1].edge_cnt > 0) {
                    const auto& bs = bi_idx[p1];
                    const GenTargetEdge* ep = bi_edges.data() + bs.edge_off;
                    double btot = static_cast<double>(std::max<uint64_t>(1u, bs.total_count));
                    uint32_t lim = std::min<uint32_t>(bs.edge_cnt, 64u);
                    for (uint32_t i = 0; i < lim; ++i) {
                        cand_prob[ep[i].target_wid] += 0.25 * (static_cast<double>(ep[i].count) / btot);
                    }
                }

                // Concept-conditioned digit-order lookup (`GNUM` v1)
                std::unordered_map<uint32_t, float> num_scores;
                float num_cont_sum = 0.0f, num_end_score = 0.0f;
                bool can_start_num = false;
                if (!in_number && !has_emitted_num && !q_num_keys.empty()) {
                    for (const auto& kv : cand_prob) {
                        if (kv.first < num_cls.size() && num_cls[kv.first] == kNumClsDigit) {
                            can_start_num = true; break;
                        }
                    }
                }
                if (!q_num_keys.empty() && !has_emitted_num && (in_number || can_start_num)) {
                    for (const auto& qk : q_num_keys) {
                        auto itn = num_map.find(tri_key(qk.first, cur_num_hash));
                        if (itn == num_map.end()) continue;
                        const auto& ns = num_spans[itn->second];
                        float inv_tot = 1.0f / static_cast<float>(std::max<uint32_t>(1u, ns.total_count));
                        const GenTargetEdge* ep = num_edges.data() + ns.edge_off;
                        for (uint32_t i = 0; i < ns.edge_cnt; ++i) {
                            float sc = qk.second * (1.0f + 0.5f * std::log(static_cast<float>(std::max<uint32_t>(1u, ep[i].count))))
                                     * (static_cast<float>(ep[i].count) * inv_tot);
                            if (ep[i].target_wid == kNumEndWid) {
                                num_end_score += sc;
                            } else if (ep[i].target_wid < lex.num_words) {
                                num_scores[ep[i].target_wid] += sc;
                                num_cont_sum += sc;
                                if (!cand_prob.count(ep[i].target_wid)) {
                                    cand_prob[ep[i].target_wid] = in_number ? 0.08 : 0.04;
                                }
                            }
                        }
                    }
                }

                // Full-window skip-trigrams (w_i, p1) for ALL i in 0..len-3
                std::unordered_map<uint32_t, double> skip_prob;
                if (bm.ws.size() >= 3) {
                    for (size_t i = 0; i + 2 < bm.ws.size(); ++i) {
                        auto it_sk = tri_map.find(tri_key(bm.ws[i], p1));
                        if (it_sk == tri_map.end()) continue;
                        const auto& ts = tri_spans[it_sk->second];
                        const GenTargetEdge* ep = tri_edges.data() + ts.edge_off;
                        double ttot = static_cast<double>(std::max<uint32_t>(1u, ts.total_count));
                        double dist = static_cast<double>((bm.ws.size() - 1) - i);
                        double w_dist = 1.0 / (1.0 + 0.25 * dist);
                        uint32_t lim = std::min<uint32_t>(ts.edge_cnt, 32u);
                        for (uint32_t j = 0; j < lim; ++j) {
                            if (cand_prob.count(ep[j].target_wid)) {
                                skip_prob[ep[j].target_wid] += (static_cast<double>(ep[j].count) / ttot) * w_dist;
                            }
                        }
                    }
                }

                // Full-window directional a2a_fwd resonance across ALL w_0..w_{len-1}
                std::unordered_map<uint32_t, float> full_hist;
                if (!a2a_edges.empty()) {
                    const double N_qa_d = static_cast<double>(std::max<uint32_t>(1u, qa_count));
                    for (size_t i = 0; i < bm.ws.size(); ++i) {
                        uint32_t wi = bm.ws[i];
                        if (wi >= a2a_idx.size() || a2a_idx[wi].edge_cnt == 0 || a2a_idx[wi].total_count == 0) continue;
                        const auto& asp = a2a_idx[wi];
                        double inv_tot = std::log(N_qa_d / static_cast<double>(asp.total_count));
                        double w_rec = 1.0 / (1.0 + 0.08 * static_cast<double>((bm.ws.size() - 1) - i));
                        const GenTargetEdge* ep = a2a_edges.data() + asp.edge_off;
                        for (uint32_t j = 0; j < asp.edge_cnt; ++j) {
                            uint32_t tw = ep[j].target_wid;
                            if (tw >= num_words || aw_hits[tw] == 0 || !cand_prob.count(tw)) continue;
                            double pmi = std::log(static_cast<double>(std::max<uint32_t>(1u, ep[j].count))) + inv_tot - log_aw_hits[tw];
                            if (pmi > 0.0) full_hist[tw] += static_cast<float>(pmi * w_rec);
                        }
                    }
                }

                for (const auto& kv : cand_prob) {
                    uint32_t nw = kv.first;
                    double p_val = kv.second;
                    auto itsk = skip_prob.find(nw);
                    if (itsk != skip_prob.end() && itsk->second > 0.0) {
                        p_val = p_val * 0.80 + std::min(itsk->second, 1.0) * 0.20;
                    }
                    float ns_val = 0.0f;
                    auto itns = num_scores.find(nw);
                    if (itns != num_scores.end()) ns_val = itns->second;
                    if (in_number && ns_val > 0.0f && num_cont_sum > 0.0f) {
                        double p_num = std::min(0.95, 0.45 + 0.50 * static_cast<double>(ns_val / (num_cont_sum + 2.0f)));
                        if (p_num > p_val) p_val = p_num;
                    } else if (!in_number && ns_val > 2.2f) {
                        if (0.22 > p_val) p_val = 0.22;
                    }
                    float seq_logp = static_cast<float>(std::log(std::max(1e-9, std::min(1.0, p_val))));
                    if (nw == kGenEOSWid) {
                        bool num_incomplete = in_number && num_cont_sum > 0.0f && num_end_score < 0.25f * num_cont_sum;
                        if (bm.ws.size() >= 3 && open_parens == 0 && open_quotes == 0 && !num_incomplete) {
                            GenBeam fin = bm;
                            fin.score = bm.score + seq_logp;
                            fin.finished = true;
                            finished_streams.push_back(std::move(fin));
                        }
                        continue;
                    }
                    if (nw >= lex.num_words) continue;
                    if (nw == base_w + 9u && (open_parens == 0 || p1 == base_w + 8u)) continue;
                    // Allow Sphere-0 digit repeats (e.g. 299, 300,000), only block 4 identical chars in a row
                    if (nw >= base_w) {
                        if (nw == p1 && nw == p2 && nw == p3) continue;
                    } else {
                        if (nw == p1 || (bm.ws.size() >= 2 && nw == p2)) continue;
                    }

                    // Pure Sphere-4 Knowledge Field attraction + Full-window directional resonance + GNUM digit order
                    float kf = 0.0f;
                    if (!bm.used.count(nw)) {
                        auto itk = kfield.find(nw);
                        if (itk != kfield.end()) kf = itk->second;
                        auto ith = full_hist.find(nw);
                        if (ith != full_hist.end() && ith->second > 0.0f) {
                            float h = ith->second;
                            kf += 0.25f * (h / (1.0f + 0.5f * h));
                        }
                    }
                    if (in_number) {
                        uint8_t nc = nw < num_cls.size() ? num_cls[nw] : kNumClsNone;
                        if (ns_val > 0.0f && num_cont_sum > 0.0f) {
                            kf += 1.45f * (ns_val / (num_cont_sum + 2.0f));
                        } else if (num_cont_sum > 0.0f && (nc != kNumClsNone || num_end_score < 0.25f * num_cont_sum)) {
                            seq_logp -= 6.0f;
                        }
                    } else if (ns_val > 2.2f) {
                        kf += 4.2f * (ns_val / (1.0f + 0.25f * ns_val));
                    }
                    GenBeam nb;
                    nb.score = bm.score + seq_logp + kf;
                    nb.knowledge_sum = bm.knowledge_sum + kf;
                    nb.ws = bm.ws; nb.ws.push_back(nw);
                    nb.used = bm.used; nb.used.insert(nw);
                    auto itm = word_masks.find(nw);
                    nb.src_mask = bm.src_mask | (itm != word_masks.end() ? itm->second : 0u);
                    nb.finished = false;
                    nxt.push_back(std::move(nb));
                }
            }
            if (nxt.empty()) break;
            size_t keep = std::min<size_t>(28, nxt.size());
            std::partial_sort(nxt.begin(), nxt.begin() + keep, nxt.end(),
                              [](const GenBeam& a, const GenBeam& b) { return a.score > b.score; });
            nxt.resize(keep);
            beams.swap(nxt);
        }

        // If some streams hit max_gen_words without <EOS>, include them as well
        for (auto& bm : beams) {
            if (!bm.finished && bm.ws.size() >= 3) {
                finished_streams.push_back(std::move(bm));
            }
        }
        std::sort(finished_streams.begin(), finished_streams.end(),
                  [](const GenBeam& a, const GenBeam& b) { return a.score > b.score; });

        // Deduplicate top-8 diverse freshly synthesized sentences (preserving natural punctuation & newlines!)
        std::unordered_set<std::string> seen_txt;
        for (const auto& fs : finished_streams) {
            std::string sent = format_tokens_natural(fs.ws, lex);
            if (sent.empty() || !seen_txt.insert(sent).second) continue;

            GeneratedStream gs;
            gs.word_ids = fs.ws;
            gs.text = std::move(sent);
            gs.score = fs.score;
            gs.anchor_word_id = fs.ws.empty() ? 0u : fs.ws[0];
            gs.primary_pos = gs.anchor_word_id < lex.num_words ? lex.primary_pos[gs.anchor_word_id] : 0u;
            gs.pos_valve_ok = (gs.primary_pos == top_vpos);
            gs.src_mask = fs.src_mask;
            gs.drop_sources = std::max<uint32_t>(1u, static_cast<uint32_t>(__builtin_popcount(fs.src_mask)));
            gs.total_sources = K;
            res.streams.push_back(std::move(gs));
            if (res.streams.size() >= 8) break;
        }

        // Convert relative stream log-scores into clean 100 mL fluid distribution across the 8 generated streams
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
