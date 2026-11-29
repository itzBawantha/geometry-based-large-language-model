// =============================================================================
// gllm_pack_gen_sponge — Phase 4 Zero-Text-Blob Global Comprehension Packer
//                        (`GGEN` v3 — ZERO stored answer text strings!)
//
// Carves pure integer geometric channels across all 5 spheres:
//   1. Sphere 4 Core Knowledge (3-Phase Trajectory Q->A + Joint Q-Pair Shape):
//        - q2a_phase_edges : (q_wid -> a_wid, c_early, c_mid, c_late)
//        - qp2a_edges      : ((q_i, q_j) -> a_wid, count)  [Compound Q Shape!]
//                            e.g. (paper, airplane) != (paper) + (airplane)!
//        - q2start_edges   : (q_wid -> start_wid, count)
//        - a_word_hits     : document frequency of each answer token
//   2. Sphere 4 Directional Forward History Resonance (Global State S_t Driver):
//        - a2a_fwd_edges   : (w_earlier -> w_later, count) within real answers
//   3. Sphere 3 Multi-Scale Sequential Flow (Full Untruncated + Punctuation):
//        - w_bigram_edges  : (w1 -> w2, count) incl. <BOS> & <EOS>
//        - w_trigram_edges : ((w1,w2) -> w3, count)
//        - w_4gram_edges   : ((w1,w2,w3) -> w4, count) [3-word syntax memory!]
//        - pos_to_syn[12][8], syn_flow[8][8]
//   4. Sphere 2 POS Valve & Sphere 0 Character Flow Matrix:
//        - opener_to_ans_pos, char_bigram[96][96]
// =============================================================================

#include "../include/token_sponge.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr uint32_t kNumPos = 12u;
static constexpr uint32_t kNumSyn = 8u;
static constexpr uint32_t kBOSWid = 0xFFFFFFFEu;
static constexpr uint32_t kEOSWid = 0xFFFFFFFFu;

#pragma pack(push, 1)
struct GenHdrV3 {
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
    uint32_t num_a2a_words;
    uint64_t num_a2a_edges;
    uint32_t num_qp2a_keys;
    uint64_t num_qp2a_edges;
    uint32_t num_quad_keys;
    uint64_t num_quad_edges;
};
struct WordSpan {
    uint32_t wid;
    uint64_t total_count;
    uint32_t edge_off;
    uint32_t edge_cnt;
};
struct TriKeySpan {
    uint32_t w1, w2, total_count, edge_off, edge_cnt;
};
struct QuadKeySpan {
    uint32_t h1, h2, total_count, edge_off, edge_cnt;
};
struct TargetEdge {
    uint32_t target_wid, count;
};
struct PhaseTargetEdge {
    uint32_t target_wid;
    uint32_t c_early;
    uint32_t c_mid;
    uint32_t c_late;
};
struct WordHitRec {
    uint32_t wid, hits;
};
struct OpenerRec {
    uint32_t wid;
    uint32_t cnts[kNumPos];
};
#pragma pack(pop)

// Collision-free 64-bit fingerprint (h1, h2) for 4-gram context (w1, w2, w3)!
// Must match PTX kernel `gpu_beam_expand_global` bit-for-bit!
static inline void quad_fingerprint(uint32_t w1, uint32_t w2, uint32_t w3, uint32_t& h1, uint32_t& h2) {
    uint32_t a = (w1 * 2654435761u) ^ (w2 * 2246822519u) ^ (w3 * 3266489917u);
    a ^= (a >> 16);
    a *= 2246822519u;
    a ^= (a >> 13);
    if (a == 0xFFFFFFFDu) a = 0xFFFFFFFCu; // never collide with GPU empty sentinel!

    uint32_t b = (w1 * 374761393u) ^ (w2 * 668265263u) ^ (w3 * 1274126177u);
    b ^= (b >> 15);
    b *= 3266489917u;
    b ^= (b >> 16);
    h1 = a;
    h2 = b;
}

struct Lexicon {
    uint32_t num_words = 0;
    uint32_t base_word_count = 0;
    std::vector<uint8_t> primary_pos;
    std::vector<uint16_t> pos_mask;
    std::vector<std::string> id_to_word;
    std::unordered_map<std::string, uint32_t> word_to_id;

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        char magic[4] = {}; ifs.read(magic, 4);
        if (std::memcmp(magic, "GLXL", 4) != 0) return false;
        uint32_t ver = 0, n_pos = 0;
        ifs.read(reinterpret_cast<char*>(&ver), 4);
        ifs.read(reinterpret_cast<char*>(&num_words), 4);
        ifs.read(reinterpret_cast<char*>(&n_pos), 4);
        primary_pos.resize(num_words);
        id_to_word.resize(num_words);
        word_to_id.reserve(static_cast<size_t>(num_words) * 1.2);
        std::string w;
        for (uint32_t i = 0; i < num_words; ++i) {
            uint8_t pid = 0, wlen = 0; uint16_t mask = 0;
            ifs.read(reinterpret_cast<char*>(&pid), 1);
            ifs.read(reinterpret_cast<char*>(&wlen), 1);
            ifs.read(reinterpret_cast<char*>(&mask), 2);
            w.resize(wlen);
            ifs.read(w.data(), wlen);
            primary_pos[i] = pid;
            id_to_word[i] = w;
            word_to_id.emplace(w, i);
        }
        gllm::append_sphere0_punct_tokens(*this);
        return true;
    }

    struct Tok { uint32_t wid; uint8_t pos; };
    void tokenize(const std::string& text, std::vector<Tok>& out) const {
        out.clear();
        size_t i = 0, n = text.size();
        std::string low;
        while (i < n) {
            unsigned char ch = static_cast<unsigned char>(text[i]);
            if (std::isalnum(ch)) {
                size_t s = i;
                while (i < n && (std::isalnum(static_cast<unsigned char>(text[i])) ||
                                 (text[i] == '\'' && i + 1 < n && std::isalpha(static_cast<unsigned char>(text[i + 1]))))) {
                    ++i;
                }
                size_t len = i - s;
                low.resize(len);
                for (size_t k = 0; k < len; ++k) {
                    low[k] = static_cast<char>(std::tolower(static_cast<unsigned char>(text[s + k])));
                }
                auto it = word_to_id.find(low);
                if (it != word_to_id.end()) {
                    out.push_back({it->second, primary_pos[it->second]});
                } else {
                    bool all_dig = !low.empty();
                    for (unsigned char dc : low) if (!std::isdigit(dc)) { all_dig = false; break; }
                    if (all_dig) {
                        // OOV multi-digit number (e.g. 299, 792, 458, 186, 300) -> Sphere-0 digit tokens!
                        for (char d : low) {
                            out.push_back({base_word_count + gllm::char_to_node_id(d), 9u});
                        }
                    }
                }
            } else if (gllm::is_kept_punct(text[i])) {
                uint32_t cid = gllm::char_to_node_id(text[i]);
                out.push_back({base_word_count + cid, 11u});
                ++i;
            } else {
                ++i;
            }
        }
    }
};

static std::string unescape_newlines(const std::string& s) {
    std::string out; out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            if (s[i + 1] == 'n') { out.push_back('\n'); ++i; continue; }
            if (s[i + 1] == '\\') { out.push_back('\\'); ++i; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

static uint64_t update_syntax(const std::vector<Lexicon::Tok>& toks,
                              uint64_t pos_to_syn[kNumPos][kNumSyn],
                              uint64_t syn_flow[kNumSyn][kNumSyn]) {
    if (toks.empty()) return 0;
    bool seen_verb = false, in_prep = false;
    uint8_t prev_s = 255u;
    uint64_t tr = 0;
    for (size_t i = 0; i < toks.size(); ++i) {
        uint8_t p = toks[i].pos;
        uint8_t s = 1u;
        if (i == 0 && (p == 5u || p == 3u)) { s = 0u; in_prep = false; }
        else if (p == 8u) { s = 7u; in_prep = false; }
        else if (p == 1u) { s = seen_verb ? 3u : 2u; seen_verb = true; in_prep = false; }
        else if (p == 6u) { s = 5u; in_prep = true; }
        else if (in_prep) { s = 5u; }
        else { s = seen_verb ? 4u : 1u; }
        uint8_t pc = p < kNumPos ? p : 11u;
        pos_to_syn[pc][s]++;
        if (prev_s < kNumSyn && prev_s != s) { syn_flow[prev_s][s]++; tr++; }
        prev_s = s;
    }
    if (prev_s < kNumSyn) { syn_flow[prev_s][6u]++; tr++; }
    return tr;
}

static void collapse_pairs(std::vector<uint64_t>& raw,
                           uint32_t min_count,
                           uint32_t max_per_src,
                           bool sort_targets_by_wid,
                           std::vector<WordSpan>& out_spans,
                           std::vector<TargetEdge>& out_edges) {
    std::sort(raw.begin(), raw.end());
    out_spans.clear(); out_edges.clear();
    size_t i = 0, n = raw.size();
    std::vector<TargetEdge> tmp;
    while (i < n) {
        uint32_t src = static_cast<uint32_t>(raw[i] >> 32);
        tmp.clear();
        uint64_t tot = 0;
        while (i < n && static_cast<uint32_t>(raw[i] >> 32) == src) {
            uint64_t val = raw[i];
            uint32_t dst = static_cast<uint32_t>(val & 0xFFFFFFFFu);
            uint32_t cnt = 0;
            while (i < n && raw[i] == val) { ++cnt; ++i; }
            tot += cnt;
            if (cnt >= min_count) tmp.push_back({dst, cnt});
        }
        if (tmp.empty()) continue;
        if (max_per_src > 0 && tmp.size() > max_per_src) {
            std::partial_sort(tmp.begin(), tmp.begin() + max_per_src, tmp.end(),
                              [](const TargetEdge& a, const TargetEdge& b) { return a.count > b.count; });
            tmp.resize(max_per_src);
        }
        if (sort_targets_by_wid) {
            std::sort(tmp.begin(), tmp.end(),
                      [](const TargetEdge& a, const TargetEdge& b) { return a.target_wid < b.target_wid; });
        }
        uint32_t off = static_cast<uint32_t>(out_edges.size());
        out_edges.insert(out_edges.end(), tmp.begin(), tmp.end());
        out_spans.push_back({src, tot, off, static_cast<uint32_t>(tmp.size())});
    }
    raw.clear();
    raw.shrink_to_fit();
}

static void collapse_phase_pairs(std::vector<uint64_t>& raw,
                                 uint32_t min_count,
                                 uint32_t max_per_src,
                                 std::vector<WordSpan>& out_spans,
                                 std::vector<PhaseTargetEdge>& out_edges) {
    std::sort(raw.begin(), raw.end());
    out_spans.clear(); out_edges.clear();
    size_t i = 0, n = raw.size();
    std::vector<PhaseTargetEdge> tmp;
    while (i < n) {
        uint32_t src = static_cast<uint32_t>(raw[i] >> 32);
        tmp.clear();
        uint64_t tot = 0;
        while (i < n && static_cast<uint32_t>(raw[i] >> 32) == src) {
            uint32_t aw = static_cast<uint32_t>((raw[i] & 0xFFFFFFFFu) >> 2);
            uint32_t c0 = 0, c1 = 0, c2 = 0;
            while (i < n && static_cast<uint32_t>(raw[i] >> 32) == src &&
                   static_cast<uint32_t>((raw[i] & 0xFFFFFFFFu) >> 2) == aw) {
                uint32_t ph = static_cast<uint32_t>(raw[i] & 3u);
                if (ph == 0u) c0++; else if (ph == 1u) c1++; else c2++;
                ++i;
            }
            uint32_t csum = c0 + c1 + c2;
            tot += csum;
            if (csum >= min_count) tmp.push_back({aw, c0, c1, c2});
        }
        if (tmp.empty()) continue;
        if (max_per_src > 0 && tmp.size() > max_per_src) {
            std::partial_sort(tmp.begin(), tmp.begin() + max_per_src, tmp.end(),
                              [](const PhaseTargetEdge& a, const PhaseTargetEdge& b) {
                                  return (a.c_early + a.c_mid + a.c_late) > (b.c_early + b.c_mid + b.c_late);
                              });
            tmp.resize(max_per_src);
        }
        uint32_t off = static_cast<uint32_t>(out_edges.size());
        out_edges.insert(out_edges.end(), tmp.begin(), tmp.end());
        out_spans.push_back({src, tot, off, static_cast<uint32_t>(tmp.size())});
    }
    raw.clear();
    raw.shrink_to_fit();
}

struct TriRaw {
    uint32_t w1, w2, w3;
    bool operator<(const TriRaw& o) const {
        if (w1 != o.w1) return w1 < o.w1;
        if (w2 != o.w2) return w2 < o.w2;
        return w3 < o.w3;
    }
};

static void collapse_tri_like(std::vector<TriRaw>& raw,
                              uint32_t min_count,
                              uint32_t max_per_key,
                              std::vector<TriKeySpan>& out_spans,
                              std::vector<TargetEdge>& out_edges) {
    std::sort(raw.begin(), raw.end());
    out_spans.clear(); out_edges.clear();
    size_t i = 0, n = raw.size();
    std::vector<TargetEdge> tmp;
    while (i < n) {
        uint32_t w1 = raw[i].w1, w2 = raw[i].w2;
        tmp.clear();
        uint32_t tot = 0;
        while (i < n && raw[i].w1 == w1 && raw[i].w2 == w2) {
            uint32_t w3 = raw[i].w3, cnt = 0;
            while (i < n && raw[i].w1 == w1 && raw[i].w2 == w2 && raw[i].w3 == w3) { ++cnt; ++i; }
            tot += cnt;
            if (cnt >= min_count) tmp.push_back({w3, cnt});
        }
        if (tmp.empty()) continue;
        if (max_per_key > 0 && tmp.size() > max_per_key) {
            std::partial_sort(tmp.begin(), tmp.begin() + max_per_key, tmp.end(),
                              [](const TargetEdge& a, const TargetEdge& b) { return a.count > b.count; });
            tmp.resize(max_per_key);
        }
        uint32_t off = static_cast<uint32_t>(out_edges.size());
        out_edges.insert(out_edges.end(), tmp.begin(), tmp.end());
        out_spans.push_back({w1, w2, tot, off, static_cast<uint32_t>(tmp.size())});
    }
    raw.clear();
    raw.shrink_to_fit();
}

#pragma pack(push, 1)
struct NumBinHdr {
    uint32_t ver, num_words, qa_count, num_keys;
    uint64_t num_edges;
};
#pragma pack(pop)

// Pass 4: Carve Concept-Conditioned Sequential Digit-Order Pathways (`GNUM` v1)
//   Preserves ordered Sphere-0 digit/separator chains (e.g. 2->9->9->,->7->9->2->,->4->5->8-><END>)
//   conditioned on informative question words & Q-pairs — ZERO hardcoded whole-number static tokens!
static bool pack_digit_order_sidecar(const Lexicon& lex,
                                     const std::vector<std::string>& tsv_files,
                                     const std::string& num_out_path,
                                     std::vector<uint32_t>& qw_hits,
                                     uint32_t& qa_count) {
    auto tp0 = std::chrono::steady_clock::now();
    std::vector<Lexicon::Tok> q_toks, a_toks;
    std::vector<uint32_t> uq;

    if (qa_count == 0) {
        std::cout << "[NUM-PACK] Counting question-word document frequencies...\n" << std::flush;
        for (const auto& fpath : tsv_files) {
            std::ifstream ifs(fpath);
            if (!ifs) { std::cerr << "[WARN] Cannot open: " << fpath << "\n"; continue; }
            std::string line;
            while (std::getline(ifs, line)) {
                size_t tab = line.find('\t');
                if (tab == std::string::npos) continue;
                std::string q = line.substr(0, tab);
                if (q.empty()) continue;
                lex.tokenize(q, q_toks);
                if (q_toks.empty()) continue;
                uq.clear();
                for (const auto& t : q_toks) uq.push_back(t.wid);
                std::sort(uq.begin(), uq.end());
                uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
                for (uint32_t qw : uq) qw_hits[qw]++;
                qa_count++;
            }
        }
    }

    auto num_cls = gllm::build_num_class(lex);
    std::cout << "[PASS 4] Carving Concept-Conditioned Digit-Order Pathways (`GNUM` v1)...\n" << std::flush;
    std::vector<TriRaw> raw_num;
    raw_num.reserve(40000000);
    std::vector<uint32_t> q_content, keys;
    std::vector<uint32_t> seen_run_hashes;

    for (const auto& fpath : tsv_files) {
        auto tf0 = std::chrono::steady_clock::now();
        std::ifstream ifs(fpath);
        if (!ifs) continue;
        std::string line;
        uint64_t runs_kept = 0;
        while (std::getline(ifs, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string q = line.substr(0, tab);
            std::string a = unescape_newlines(line.substr(tab + 1));
            if (q.empty() || a.empty()) continue;

            lex.tokenize(a, a_toks);
            if (a_toks.empty()) continue;

            // Extract up to 4 distinct multi-digit numeric runs from the answer in exact order
            struct Run { size_t s, e; };
            std::vector<Run> runs;
            seen_run_hashes.clear();
            for (size_t i = 0; i < a_toks.size() && runs.size() < 4; ) {
                uint32_t w = a_toks[i].wid;
                if (w >= num_cls.size() || num_cls[w] != gllm::kNumClsDigit) { ++i; continue; }
                size_t s = i, e = i;
                while (e < a_toks.size() && a_toks[e].wid < num_cls.size() &&
                       num_cls[a_toks[e].wid] != gllm::kNumClsNone) {
                    ++e;
                }
                i = e;
                // Trim trailing ',' or '.' that terminate the clause/sentence rather than inside the number
                while (e > s && num_cls[a_toks[e - 1].wid] == gllm::kNumClsSep) --e;
                size_t rlen = e - s;
                if (rlen == 0 || rlen > 24) continue;
                bool multi_digit = (rlen >= 2) ||
                    (a_toks[s].wid < lex.id_to_word.size() && lex.id_to_word[a_toks[s].wid].size() >= 2);
                if (!multi_digit) continue;
                uint32_t fh = gllm::kNumSeedHash;
                for (size_t p = s; p < e; ++p) fh = gllm::num_hash_step(fh, a_toks[p].wid);
                bool dup = false;
                for (uint32_t sh : seen_run_hashes) if (sh == fh) { dup = true; break; }
                if (dup) continue;
                seen_run_hashes.push_back(fh);
                runs.push_back({s, e});
            }
            if (runs.empty()) continue;

            lex.tokenize(q, q_toks);
            if (q_toks.empty()) continue;
            q_content.clear();
            for (const auto& t : q_toks) {
                if (t.wid < lex.base_word_count && qw_hits[t.wid] <= qa_count / 20u) {
                    q_content.push_back(t.wid);
                }
            }
            std::sort(q_content.begin(), q_content.end());
            q_content.erase(std::unique(q_content.begin(), q_content.end()), q_content.end());
            if (q_content.empty()) continue;
            if (q_content.size() > 8) q_content.resize(8);

            keys.clear();
            for (uint32_t qw : q_content) keys.push_back(qw);
            for (size_t i = 0; i < q_content.size(); ++i) {
                for (size_t j = i + 1; j < q_content.size(); ++j) {
                    keys.push_back(gllm::qpair_num_key(q_content[i], q_content[j]));
                }
            }

            for (const auto& r : runs) {
                uint32_t h = gllm::kNumSeedHash;
                for (size_t p = r.s; p < r.e; ++p) {
                    uint32_t tw = a_toks[p].wid;
                    for (uint32_t k : keys) raw_num.push_back({k, h, tw});
                    h = gllm::num_hash_step(h, tw);
                }
                for (uint32_t k : keys) raw_num.push_back({k, h, gllm::kNumEndWid});
                runs_kept++;
            }
        }
        std::cout << "[PASS 4] " << fpath << " -> runs=" << runs_kept
                  << ", raw_num=" << raw_num.size() << " in "
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count() << "s\n" << std::flush;
    }

    std::cout << "[CSR 4] Collapsing Concept-Conditioned Digit-Order Table...\n" << std::flush;
    std::vector<TriKeySpan> num_spans;
    std::vector<TargetEdge> num_edges;
    collapse_tri_like(raw_num, 2u, 8u, num_spans, num_edges);

    std::ofstream ofs(num_out_path, std::ios::binary);
    if (!ofs) { std::cerr << "[ERROR] Cannot write: " << num_out_path << "\n"; return false; }
    ofs.write("GNUM", 4);
    NumBinHdr nh{};
    nh.ver       = 1u;
    nh.num_words = lex.num_words;
    nh.qa_count  = qa_count;
    nh.num_keys  = static_cast<uint32_t>(num_spans.size());
    nh.num_edges = static_cast<uint64_t>(num_edges.size());
    ofs.write(reinterpret_cast<const char*>(&nh), sizeof(nh));
    ofs.write(reinterpret_cast<const char*>(num_spans.data()), static_cast<std::streamsize>(num_spans.size() * sizeof(TriKeySpan)));
    ofs.write(reinterpret_cast<const char*>(num_edges.data()), static_cast<std::streamsize>(num_edges.size() * sizeof(TargetEdge)));
    ofs.close();

    std::ifstream sz_chk(num_out_path, std::ios::binary | std::ios::ate);
    double mb = static_cast<double>(sz_chk.tellg()) / (1024.0 * 1024.0);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    std::cout << "[DONE] Wrote GNUM v1 Digit-Order Sidecar -> " << num_out_path
              << " (" << std::fixed << std::setprecision(1) << mb << " MB, "
              << num_spans.size() << " keys, " << num_edges.size() << " edges) in " << secs << "s!\n";
    return true;
}

int main(int argc, char** argv) {
    std::string lex_path = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/kaikki_lexicon.bin";
    std::string out_bin  = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/gllm_gen_sponge.bin";
    std::vector<std::string> tsv_files;
    bool num_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--lexicon" && i + 1 < argc) lex_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_bin = argv[++i];
        else if (a == "--tsv" && i + 1 < argc) tsv_files.push_back(argv[++i]);
        else if (a == "--num-only") num_only = true;
    }
    if (tsv_files.empty()) {
        std::cerr << "Usage: gllm_pack_gen_sponge --lexicon <lex> --out <bin> [--num-only] --tsv <file1> [--tsv <file2>...]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    Lexicon lex;
    if (!lex.load(lex_path)) { std::cerr << "[ERROR] Cannot load lexicon\n"; return 1; }
    if (num_only) {
        std::vector<uint32_t> qw_hits(lex.num_words, 0u);
        uint32_t qa_count = 0;
        return pack_digit_order_sidecar(lex, tsv_files, out_bin + ".gnum", qw_hits, qa_count) ? 0 : 1;
    }
    std::cout << "[GEN-PACK v3] Loaded " << lex.num_words << " tokens. Carving Global Comprehension ZERO-TEXT sponge...\n" << std::flush;

    std::vector<uint32_t> aw_hits(lex.num_words, 0u);
    std::vector<uint32_t> qw_hits(lex.num_words, 0u);
    std::vector<uint64_t> raw_q2a; raw_q2a.reserve(520000000);
    std::vector<uint64_t> raw_q2s; raw_q2s.reserve(12000000);
    std::vector<uint64_t> raw_bi;  raw_bi.reserve(64000000);
    std::vector<TriRaw>   raw_tri; raw_tri.reserve(64000000);

    std::unordered_map<uint32_t, std::array<uint32_t, kNumPos>> opener_pos;
    uint64_t pos_to_syn[kNumPos][kNumSyn] = {};
    uint64_t syn_flow[kNumSyn][kNumSyn] = {};
    uint64_t char_bigram[gllm::kNumCharNodes][gllm::kNumCharNodes] = {};
    uint64_t total_transitions = 0, total_char_flows = 0;
    uint32_t qa_count = 0;

    std::vector<Lexicon::Tok> q_toks, a_toks;
    std::vector<uint32_t> uq, ua_all, ua_ph[3];

    auto carve_chars = [&](const std::string& s) {
        if (s.empty()) return;
        uint32_t prev = 0; bool hp = false;
        for (char c : s) {
            uint32_t cid = gllm::char_to_node_id(c);
            if (hp) { char_bigram[prev][cid]++; total_char_flows++; }
            prev = cid; hp = true;
        }
    };

    // PASS 1: Carve Sphere 0, Sphere 2, Sphere 3 (bigrams/trigrams), and 3-Phase Sphere 4 Q->A
    for (const auto& fpath : tsv_files) {
        auto tf0 = std::chrono::steady_clock::now();
        std::ifstream ifs(fpath);
        if (!ifs) { std::cerr << "[WARN] Cannot open: " << fpath << "\n"; continue; }
        std::string line;
        uint32_t fqa = 0;
        while (std::getline(ifs, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string q = line.substr(0, tab);
            std::string a = unescape_newlines(line.substr(tab + 1));
            if (q.empty() || a.empty()) continue;

            lex.tokenize(q, q_toks);
            lex.tokenize(a, a_toks);
            if (q_toks.empty() || a_toks.empty()) continue;

            carve_chars(q);
            carve_chars(a);

            uint8_t ap = a_toks[0].pos;
            for (size_t k = 0; k < std::min<size_t>(2, q_toks.size()); ++k) {
                opener_pos[q_toks[k].wid][ap] += (k == 0 ? 2u : 1u);
            }

            total_transitions += update_syntax(q_toks, pos_to_syn, syn_flow);
            total_transitions += update_syntax(a_toks, pos_to_syn, syn_flow);

            uint32_t p2 = kBOSWid, p1 = kBOSWid;
            const size_t alen = a_toks.size();
            for (size_t i = 0; i < alen; ++i) {
                uint32_t w = a_toks[i].wid;
                raw_bi.push_back((static_cast<uint64_t>(p1) << 32) | w);
                if (i >= 1) raw_tri.push_back({p2, p1, w});
                p2 = p1; p1 = w;
            }
            raw_bi.push_back((static_cast<uint64_t>(p1) << 32) | kEOSWid);
            if (alen >= 2) raw_tri.push_back({p2, p1, kEOSWid});

            uq.clear(); for (const auto& t : q_toks) uq.push_back(t.wid);
            std::sort(uq.begin(), uq.end()); uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
            for (uint32_t qw : uq) qw_hits[qw]++;

            ua_all.clear();
            for (int ph = 0; ph < 3; ++ph) ua_ph[ph].clear();
            for (size_t i = 0; i < alen; ++i) {
                uint32_t w = a_toks[i].wid;
                ua_all.push_back(w);
                uint32_t ph = (alen <= 3) ? 0u : static_cast<uint32_t>((i * 3u) / alen);
                if (ph > 2u) ph = 2u;
                ua_ph[ph].push_back(w);
            }
            std::sort(ua_all.begin(), ua_all.end());
            ua_all.erase(std::unique(ua_all.begin(), ua_all.end()), ua_all.end());
            for (uint32_t aw : ua_all) aw_hits[aw]++;

            for (int ph = 0; ph < 3; ++ph) {
                std::sort(ua_ph[ph].begin(), ua_ph[ph].end());
                ua_ph[ph].erase(std::unique(ua_ph[ph].begin(), ua_ph[ph].end()), ua_ph[ph].end());
            }

            uint32_t start_aw = a_toks[0].wid;
            for (uint32_t qw : uq) {
                raw_q2s.push_back((static_cast<uint64_t>(qw) << 32) | start_aw);
                for (uint32_t ph = 0; ph < 3; ++ph) {
                    for (uint32_t aw : ua_ph[ph]) {
                        raw_q2a.push_back((static_cast<uint64_t>(qw) << 32) | ((static_cast<uint64_t>(aw) << 2) | ph));
                    }
                }
            }
            qa_count++; fqa++;
        }
        std::cout << "[PASS 1] " << fpath << " -> +" << fqa << " Q&As in "
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count() << "s\n" << std::flush;
    }

    std::cout << "[CSR 1] Collapsing 3-Phase Q->A, Q->Start, Bigrams & Trigrams...\n" << std::flush;
    std::vector<WordSpan> q2a_spans, q2s_spans, bi_spans;
    std::vector<PhaseTargetEdge> q2a_edges;
    std::vector<TargetEdge> q2s_edges, bi_edges, tri_edges;
    std::vector<TriKeySpan> tri_spans;
    collapse_phase_pairs(raw_q2a, 2u, 4096u, q2a_spans, q2a_edges);
    collapse_pairs(raw_q2s, 1u, 1024u, false, q2s_spans, q2s_edges);
    collapse_pairs(raw_bi,  2u, 2048u, false, bi_spans,  bi_edges);
    collapse_tri_like(raw_tri, 2u, 64u, tri_spans, tri_edges);

    // PASS 2: Carve Directional Forward History Resonance (a2a_fwd) + Sphere-3 4-Grams!
    std::cout << "[PASS 2] Carving Forward History Resonance (a2a_fwd) + Sphere-3 4-Grams...\n" << std::flush;
    std::vector<uint64_t> raw_a2a;  raw_a2a.reserve(280000000);
    std::vector<TriRaw>   raw_quad; raw_quad.reserve(62000000);
    std::vector<uint32_t> content_seq;
    for (const auto& fpath : tsv_files) {
        auto tf0 = std::chrono::steady_clock::now();
        std::ifstream ifs(fpath);
        if (!ifs) continue;
        std::string line;
        while (std::getline(ifs, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string a = unescape_newlines(line.substr(tab + 1));
            if (a.empty()) continue;
            lex.tokenize(a, a_toks);
            const size_t alen = a_toks.size();

            // 4-grams: (w_{t-3}, w_{t-2}, w_{t-1}) -> w_t (using 64-bit collision-free fingerprint!)
            if (alen >= 3) {
                uint32_t p3 = kBOSWid, p2 = a_toks[0].wid, p1 = a_toks[1].wid;
                for (size_t i = 2; i < alen; ++i) {
                    uint32_t w = a_toks[i].wid;
                    uint32_t h1, h2;
                    quad_fingerprint(p3, p2, p1, h1, h2);
                    raw_quad.push_back({h1, h2, w});
                    p3 = p2; p2 = p1; p1 = w;
                }
                uint32_t h1, h2;
                quad_fingerprint(p3, p2, p1, h1, h2);
                raw_quad.push_back({h1, h2, kEOSWid});
            }

            content_seq.clear();
            for (const auto& t : a_toks) {
                if (t.wid < lex.base_word_count || gllm::is_sphere0_digit_wid(t.wid, lex.base_word_count)) {
                    content_seq.push_back(t.wid);
                }
            }
            const size_t cn = content_seq.size();
            for (size_t i = 0; i < cn; ++i) {
                uint32_t w1 = content_seq[i];
                if (aw_hits[w1] > qa_count / 4u) continue;
                size_t j_end = std::min(cn, i + 11u);
                for (size_t j = i + 1; j < j_end; ++j) {
                    uint32_t w2 = content_seq[j];
                    if (w2 == w1 || aw_hits[w2] > qa_count / 4u) continue;
                    raw_a2a.push_back((static_cast<uint64_t>(w1) << 32) | w2);
                }
            }
        }
        std::cout << "[PASS 2] " << fpath << " -> raw_a2a=" << raw_a2a.size() << ", raw_quad=" << raw_quad.size()
                  << " in " << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count() << "s\n" << std::flush;
    }

    std::cout << "[CSR 2] Collapsing a2a_fwd & 4-Grams...\n" << std::flush;
    std::vector<WordSpan> a2a_spans;
    std::vector<TargetEdge> a2a_edges, quad_edges;
    std::vector<TriKeySpan> quad_spans_tmp;
    collapse_pairs(raw_a2a, 3u, 256u, false, a2a_spans, a2a_edges);
    collapse_tri_like(raw_quad, 3u, 32u, quad_spans_tmp, quad_edges);
    std::vector<QuadKeySpan> quad_spans(quad_spans_tmp.size());
    for (size_t i = 0; i < quad_spans_tmp.size(); ++i) {
        quad_spans[i] = {quad_spans_tmp[i].w1, quad_spans_tmp[i].w2,
                         quad_spans_tmp[i].total_count, quad_spans_tmp[i].edge_off, quad_spans_tmp[i].edge_cnt};
    }
    quad_spans_tmp.clear(); quad_spans_tmp.shrink_to_fit();

    // PASS 3: Carve Joint Compound Question-Pair Channels (qp2a: (q_i, q_j) -> a_wid)!
    //   Preserves exact compound question geometry: (paper, airplane) != paper + airplane!
    std::cout << "[PASS 3] Carving Joint Compound Question-Pair Channels (qp2a)...\n" << std::flush;
    std::vector<TriRaw> raw_qp2a;
    raw_qp2a.reserve(180000000);
    std::vector<uint32_t> q_content;
    for (const auto& fpath : tsv_files) {
        auto tf0 = std::chrono::steady_clock::now();
        std::ifstream ifs(fpath);
        if (!ifs) continue;
        std::string line;
        while (std::getline(ifs, line)) {
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string q = line.substr(0, tab);
            std::string a = unescape_newlines(line.substr(tab + 1));
            if (q.empty() || a.empty()) continue;
            lex.tokenize(q, q_toks);
            lex.tokenize(a, a_toks);
            if (q_toks.size() < 2 || a_toks.empty()) continue;

            // Keep informative content words from Q (freq < 5% of all Qs, pure natural entropy filter!)
            q_content.clear();
            for (const auto& t : q_toks) {
                if (t.wid < lex.base_word_count && qw_hits[t.wid] <= qa_count / 20u) {
                    q_content.push_back(t.wid);
                }
            }
            if (q_content.size() < 2) continue;
            if (q_content.size() > 8) q_content.resize(8);

            ua_all.clear();
            for (const auto& t : a_toks) {
                if ((t.wid < lex.base_word_count || gllm::is_sphere0_digit_wid(t.wid, lex.base_word_count)) &&
                    aw_hits[t.wid] <= qa_count / 5u) {
                    ua_all.push_back(t.wid);
                }
            }
            std::sort(ua_all.begin(), ua_all.end());
            ua_all.erase(std::unique(ua_all.begin(), ua_all.end()), ua_all.end());
            if (ua_all.empty()) continue;

            for (size_t i = 0; i < q_content.size(); ++i) {
                for (size_t j = i + 1; j < q_content.size(); ++j) {
                    uint32_t a1 = std::min(q_content[i], q_content[j]);
                    uint32_t a2 = std::max(q_content[i], q_content[j]);
                    if (a1 == a2) continue;
                    for (uint32_t aw : ua_all) {
                        raw_qp2a.push_back({a1, a2, aw});
                    }
                }
            }
        }
        std::cout << "[PASS 3] " << fpath << " -> raw_qp2a=" << raw_qp2a.size() << " in "
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count() << "s\n" << std::flush;
    }

    std::cout << "[CSR 3] Collapsing Joint Question-Pair Channels (qp2a)...\n" << std::flush;
    std::vector<TriKeySpan> qp2a_spans;
    std::vector<TargetEdge> qp2a_edges;
    collapse_tri_like(raw_qp2a, 2u, 256u, qp2a_spans, qp2a_edges);

    std::vector<OpenerRec> ops;
    ops.reserve(opener_pos.size());
    for (const auto& kv : opener_pos) {
        OpenerRec r{}; r.wid = kv.first;
        for (uint32_t p = 0; p < kNumPos; ++p) r.cnts[p] = kv.second[p];
        ops.push_back(r);
    }
    std::vector<WordHitRec> hit_recs;
    for (uint32_t w = 0; w < lex.num_words; ++w) {
        if (aw_hits[w] > 0) hit_recs.push_back({w, aw_hits[w]});
    }

    std::ofstream ofs(out_bin, std::ios::binary);
    if (!ofs) { std::cerr << "[ERROR] Cannot write: " << out_bin << "\n"; return 1; }
    ofs.write("GGEN", 4);
    GenHdrV3 hdr{};
    hdr.ver               = 3u;
    hdr.num_words         = lex.num_words;
    hdr.qa_count          = qa_count;
    hdr.num_q2a_words     = static_cast<uint32_t>(q2a_spans.size());
    hdr.num_q2a_edges     = static_cast<uint64_t>(q2a_edges.size());
    hdr.num_q2s_words     = static_cast<uint32_t>(q2s_spans.size());
    hdr.num_q2s_edges     = static_cast<uint64_t>(q2s_edges.size());
    hdr.num_bi_words      = static_cast<uint32_t>(bi_spans.size());
    hdr.num_bi_edges      = static_cast<uint64_t>(bi_edges.size());
    hdr.num_tri_keys      = static_cast<uint32_t>(tri_spans.size());
    hdr.num_tri_edges     = static_cast<uint64_t>(tri_edges.size());
    hdr.num_openers       = static_cast<uint32_t>(ops.size());
    hdr.num_aw_hits       = static_cast<uint32_t>(hit_recs.size());
    hdr.total_transitions = total_transitions;
    hdr.total_char_flows  = total_char_flows;
    hdr.num_a2a_words     = static_cast<uint32_t>(a2a_spans.size());
    hdr.num_a2a_edges     = static_cast<uint64_t>(a2a_edges.size());
    hdr.num_qp2a_keys     = static_cast<uint32_t>(qp2a_spans.size());
    hdr.num_qp2a_edges    = static_cast<uint64_t>(qp2a_edges.size());
    hdr.num_quad_keys     = static_cast<uint32_t>(quad_spans.size());
    hdr.num_quad_edges    = static_cast<uint64_t>(quad_edges.size());

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(pos_to_syn), sizeof(pos_to_syn));
    ofs.write(reinterpret_cast<const char*>(syn_flow), sizeof(syn_flow));
    ofs.write(reinterpret_cast<const char*>(char_bigram), sizeof(char_bigram));
    ofs.write(reinterpret_cast<const char*>(q2a_spans.data()),  static_cast<std::streamsize>(q2a_spans.size()  * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(q2a_edges.data()),  static_cast<std::streamsize>(q2a_edges.size()  * sizeof(PhaseTargetEdge)));
    ofs.write(reinterpret_cast<const char*>(q2s_spans.data()),  static_cast<std::streamsize>(q2s_spans.size()  * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(q2s_edges.data()),  static_cast<std::streamsize>(q2s_edges.size()  * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(bi_spans.data()),   static_cast<std::streamsize>(bi_spans.size()   * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(bi_edges.data()),   static_cast<std::streamsize>(bi_edges.size()   * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(tri_spans.data()),  static_cast<std::streamsize>(tri_spans.size()  * sizeof(TriKeySpan)));
    ofs.write(reinterpret_cast<const char*>(tri_edges.data()),  static_cast<std::streamsize>(tri_edges.size()  * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(ops.data()),        static_cast<std::streamsize>(ops.size()        * sizeof(OpenerRec)));
    ofs.write(reinterpret_cast<const char*>(hit_recs.data()),   static_cast<std::streamsize>(hit_recs.size()   * sizeof(WordHitRec)));
    ofs.write(reinterpret_cast<const char*>(a2a_spans.data()),  static_cast<std::streamsize>(a2a_spans.size()  * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(a2a_edges.data()),  static_cast<std::streamsize>(a2a_edges.size()  * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(qp2a_spans.data()), static_cast<std::streamsize>(qp2a_spans.size() * sizeof(TriKeySpan)));
    ofs.write(reinterpret_cast<const char*>(qp2a_edges.data()), static_cast<std::streamsize>(qp2a_edges.size() * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(quad_spans.data()), static_cast<std::streamsize>(quad_spans.size() * sizeof(QuadKeySpan)));
    ofs.write(reinterpret_cast<const char*>(quad_edges.data()), static_cast<std::streamsize>(quad_edges.size() * sizeof(TargetEdge)));
    ofs.close();

    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ifstream sz_chk(out_bin, std::ios::binary | std::ios::ate);
    double mb = static_cast<double>(sz_chk.tellg()) / (1024.0 * 1024.0);
    std::cout << "[DONE] Wrote GGEN v3 (Global Comprehension ZERO-TEXT) -> " << out_bin
              << " (" << std::fixed << std::setprecision(1) << mb << " MB) in " << tot_s << "s!\n";
    std::cout << "       Q&As: " << qa_count << " | Stored Answer Strings: 0 (0 bytes!)\n";
    std::cout << "       Sphere 4 3-Phase Q->A  : " << q2a_edges.size() << "\n";
    std::cout << "       Sphere 4 Joint Q-Pairs : " << qp2a_edges.size() << " (" << qp2a_spans.size() << " pairs)\n";
    std::cout << "       Sphere 4 Forward A->A  : " << a2a_edges.size() << " (" << a2a_spans.size() << " words)\n";
    std::cout << "       Sphere 3 Bi/Tri/4-Gram : " << bi_edges.size() << " / " << tri_edges.size() << " / " << quad_edges.size() << "\n";
    pack_digit_order_sidecar(lex, tsv_files, out_bin + ".gnum", qw_hits, qa_count);
    return 0;
}
