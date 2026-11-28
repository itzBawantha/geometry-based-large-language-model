// =============================================================================
// gllm_pack_gen_sponge — Phase 2 Zero-Text-Blob Pure Generative Sponge Packer
//
// Stores ZERO answer text strings anywhere in the binary file!
// Carves ONLY pure integer geometric channels across the 5 spheres:
//   1. Core Knowledge Channels (Sphere 4):
//        - q2a_edges     : (q_wid -> a_wid, count)  [Concept association cloud]
//        - q2start_edges : (q_wid -> start_wid, count) [Answer entry pores]
//        - a_word_hits   : total occurrences of each answer word (for exact Bayes)
//   2. Syntactic / Sequential Flow Channels (Sphere 3):
//        - w_bigram_edges  : (w1 -> w2, count)      [includes <BOS> & <EOS>]
//        - w_trigram_edges : ((w1,w2) -> w3, count) [multi-hit English flow tunnels]
//        - pos_to_syn[12][8], syn_flow[8][8]
//   3. POS Valve Channels (Sphere 2):
//        - opener_to_ans_pos : (opener_wid -> pos_counts[12])
//   4. Character Flow Matrix (Sphere 0 <-> Token Sponge Shell):
//        - char_bigram[96][96]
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

static inline uint32_t fnv1a_32(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    return h;
}

#pragma pack(push, 1)
struct GenHdr {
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
struct WordSpan {
    uint32_t wid;
    uint64_t total_count;
    uint32_t edge_off;
    uint32_t edge_cnt;
};
struct TriKeySpan {
    uint32_t w1;
    uint32_t w2;
    uint32_t total_count;
    uint32_t edge_off;
    uint32_t edge_cnt;
};
struct TargetEdge {
    uint32_t target_wid;
    uint32_t count;
};
struct WordHitRec {
    uint32_t wid;
    uint32_t hits;
};
struct OpenerRec {
    uint32_t wid;
    uint32_t cnts[kNumPos];
};
#pragma pack(pop)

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
            word_to_id.emplace(w, i);
        }
        // Append 96 Sphere-0 punctuation & newline token slots right above Kaikki words!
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

int main(int argc, char** argv) {
    std::string lex_path = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/kaikki_lexicon.bin";
    std::string out_bin  = "/run/media/liveuser/GLLM_DATA/gllm_datasets/extracted/talk_index/gllm_gen_sponge.bin";
    std::vector<std::string> tsv_files;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--lexicon" && i + 1 < argc) lex_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_bin = argv[++i];
        else if (a == "--tsv" && i + 1 < argc) tsv_files.push_back(argv[++i]);
    }
    if (tsv_files.empty()) {
        std::cerr << "Usage: gllm_pack_gen_sponge --lexicon <lex> --out <bin> --tsv <file1> [--tsv <file2>...]\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    Lexicon lex;
    if (!lex.load(lex_path)) { std::cerr << "[ERROR] Cannot load lexicon\n"; return 1; }
    std::cout << "[GEN-PACK] Loaded " << lex.num_words << " Kaikki words. Carving ZERO-TEXT-BLOB generative sponge...\n" << std::flush;

    std::vector<uint32_t> aw_hits(lex.num_words, 0u);
    std::vector<uint64_t> raw_q2a;   raw_q2a.reserve(385000000);
    std::vector<uint64_t> raw_q2s;   raw_q2s.reserve(12000000);
    std::vector<uint64_t> raw_bi;    raw_bi.reserve(64000000);
    std::vector<TriRaw>   raw_tri;   raw_tri.reserve(64000000);

    std::unordered_map<uint32_t, std::array<uint32_t, kNumPos>> opener_pos;
    uint64_t pos_to_syn[kNumPos][kNumSyn] = {};
    uint64_t syn_flow[kNumSyn][kNumSyn] = {};
    uint64_t char_bigram[gllm::kNumCharNodes][gllm::kNumCharNodes] = {};
    uint64_t total_transitions = 0, total_char_flows = 0;
    uint32_t qa_count = 0;

    std::vector<Lexicon::Tok> q_toks, a_toks;
    std::vector<uint32_t> uq, ua;

    auto carve_chars = [&](const std::string& s) {
        if (s.empty()) return;
        uint32_t prev = 0; bool hp = false;
        for (char c : s) {
            uint32_t cid = gllm::char_to_node_id(c);
            if (hp) { char_bigram[prev][cid]++; total_char_flows++; }
            prev = cid; hp = true;
        }
    };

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

            // FULL UNTRUNCATED Q&A CARVING WITH ALL PUNCTUATION & NEWLINES PRESERVED!
            lex.tokenize(q, q_toks);
            lex.tokenize(a, a_toks);
            if (q_toks.empty() || a_toks.empty()) continue;

            // Sphere 0: Character flows (every full Q&A!)
            carve_chars(q);
            carve_chars(a);

            // Sphere 2: Pure opener -> answer start POS
            uint8_t ap = a_toks[0].pos;
            for (size_t k = 0; k < std::min<size_t>(2, q_toks.size()); ++k) {
                opener_pos[q_toks[k].wid][ap] += (k == 0 ? 2u : 1u);
            }

            // Sphere 3: Syntax & Word-to-Word Bigram/Trigram flow tunnels (<BOS> -> a0 -> a1 -> ... -> <EOS>)
            total_transitions += update_syntax(q_toks, pos_to_syn, syn_flow);
            total_transitions += update_syntax(a_toks, pos_to_syn, syn_flow);

            uint32_t p2 = kBOSWid, p1 = kBOSWid;
            for (size_t i = 0; i < a_toks.size(); ++i) {
                uint32_t w = a_toks[i].wid;
                raw_bi.push_back((static_cast<uint64_t>(p1) << 32) | w);
                if (i >= 1) raw_tri.push_back({p2, p1, w});
                p2 = p1; p1 = w;
            }
            raw_bi.push_back((static_cast<uint64_t>(p1) << 32) | kEOSWid);
            if (a_toks.size() >= 2) raw_tri.push_back({p2, p1, kEOSWid});

            // Sphere 4: Unique Q-word -> Unique Answer-word knowledge channels (ZERO stored answer text!)
            uq.clear(); for (const auto& t : q_toks) uq.push_back(t.wid);
            std::sort(uq.begin(), uq.end()); uq.erase(std::unique(uq.begin(), uq.end()), uq.end());

            ua.clear(); for (const auto& t : a_toks) ua.push_back(t.wid);
            std::sort(ua.begin(), ua.end()); ua.erase(std::unique(ua.begin(), ua.end()), ua.end());

            for (uint32_t aw : ua) aw_hits[aw]++;
            uint32_t start_aw = a_toks[0].wid;
            for (uint32_t qw : uq) {
                raw_q2s.push_back((static_cast<uint64_t>(qw) << 32) | start_aw);
                for (uint32_t aw : ua) {
                    raw_q2a.push_back((static_cast<uint64_t>(qw) << 32) | aw);
                }
            }

            qa_count++; fqa++;
        }
        std::cout << "[FILE] " << fpath << " -> +" << fqa << " Q&As (q2a_raw=" << raw_q2a.size()
                  << ", bi_raw=" << raw_bi.size() << ", tri_raw=" << raw_tri.size() << ") in "
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count() << "s\n" << std::flush;
    }

    std::cout << "[CSR] Collapsing Sphere 4 Knowledge channels (q2a & q2start)...\n" << std::flush;
    std::vector<WordSpan> q2a_spans, q2s_spans, bi_spans;
    std::vector<TargetEdge> q2a_edges, q2s_edges, bi_edges;
    collapse_pairs(raw_q2a, 2u, 4096u, q2a_spans, q2a_edges); // min_count=2 keeps real carved channels & filters 1-off noise
    collapse_pairs(raw_q2s, 1u, 1024u, q2s_spans, q2s_edges);

    std::cout << "[CSR] Collapsing Sphere 3 Word-to-Word Bigram & Trigram flow tunnels...\n" << std::flush;
    collapse_pairs(raw_bi, 2u, 2048u, bi_spans, bi_edges);

    std::sort(raw_tri.begin(), raw_tri.end());
    std::vector<TriKeySpan> tri_spans;
    std::vector<TargetEdge> tri_edges;
    {
        size_t i = 0, n = raw_tri.size();
        std::vector<TargetEdge> tmp;
        while (i < n) {
            uint32_t w1 = raw_tri[i].w1, w2 = raw_tri[i].w2;
            tmp.clear();
            uint32_t tot = 0;
            while (i < n && raw_tri[i].w1 == w1 && raw_tri[i].w2 == w2) {
                uint32_t w3 = raw_tri[i].w3, cnt = 0;
                while (i < n && raw_tri[i].w1 == w1 && raw_tri[i].w2 == w2 && raw_tri[i].w3 == w3) { ++cnt; ++i; }
                tot += cnt;
                if (cnt >= 2u) tmp.push_back({w3, cnt});
            }
            if (tmp.empty()) continue;
            if (tmp.size() > 64u) {
                std::partial_sort(tmp.begin(), tmp.begin() + 64u, tmp.end(),
                                  [](const TargetEdge& a, const TargetEdge& b) { return a.count > b.count; });
                tmp.resize(64u);
            }
            uint32_t off = static_cast<uint32_t>(tri_edges.size());
            tri_edges.insert(tri_edges.end(), tmp.begin(), tmp.end());
            tri_spans.push_back({w1, w2, tot, off, static_cast<uint32_t>(tmp.size())});
        }
        raw_tri.clear(); raw_tri.shrink_to_fit();
    }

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
    GenHdr hdr{};
    hdr.ver               = 1u;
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

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(pos_to_syn), sizeof(pos_to_syn));
    ofs.write(reinterpret_cast<const char*>(syn_flow), sizeof(syn_flow));
    ofs.write(reinterpret_cast<const char*>(char_bigram), sizeof(char_bigram));
    ofs.write(reinterpret_cast<const char*>(q2a_spans.data()), static_cast<std::streamsize>(q2a_spans.size() * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(q2a_edges.data()), static_cast<std::streamsize>(q2a_edges.size() * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(q2s_spans.data()), static_cast<std::streamsize>(q2s_spans.size() * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(q2s_edges.data()), static_cast<std::streamsize>(q2s_edges.size() * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(bi_spans.data()),  static_cast<std::streamsize>(bi_spans.size()  * sizeof(WordSpan)));
    ofs.write(reinterpret_cast<const char*>(bi_edges.data()),  static_cast<std::streamsize>(bi_edges.size()  * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(tri_spans.data()), static_cast<std::streamsize>(tri_spans.size() * sizeof(TriKeySpan)));
    ofs.write(reinterpret_cast<const char*>(tri_edges.data()), static_cast<std::streamsize>(tri_edges.size() * sizeof(TargetEdge)));
    ofs.write(reinterpret_cast<const char*>(ops.data()),       static_cast<std::streamsize>(ops.size()       * sizeof(OpenerRec)));
    ofs.write(reinterpret_cast<const char*>(hit_recs.data()),  static_cast<std::streamsize>(hit_recs.size()  * sizeof(WordHitRec)));
    ofs.close();

    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ifstream sz_chk(out_bin, std::ios::binary | std::ios::ate);
    double mb = static_cast<double>(sz_chk.tellg()) / (1024.0 * 1024.0);
    std::cout << "[DONE] Wrote ZERO-TEXT-BLOB generative sponge -> " << out_bin
              << " (" << std::fixed << std::setprecision(1) << mb << " MB) in " << tot_s << "s!\n";
    std::cout << "       Q&As: " << qa_count << " | Stored Answer Strings: 0 (0 bytes!)\n";
    std::cout << "       Sphere 4 Q->A Channels : " << q2a_edges.size() << " (" << q2a_spans.size() << " words)\n";
    std::cout << "       Sphere 3 Word Bigrams  : " << bi_edges.size()  << " | Trigrams: " << tri_edges.size() << "\n";
    std::cout << "       Sphere 0 Char Flows    : " << total_char_flows << "\n";
    return 0;
}
