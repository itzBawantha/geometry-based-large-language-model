#pragma once

// =============================================================================
// Sphere 0: Character Sphere (R = 1.24, 96 Standard US Keyboard Characters)
// & Carved Token Sponge Shell (R = 1.00 <-> 1.24)
//
// Outer Token Engine wrapping the 4-Sphere Inner Knowledge Engine:
//   - All 96 US-keyboard characters: a-z (26), A-Z (26), 0-9 (10),
//     US symbols + space (33), and newline (1).
//   - Carves bidirectional Char <-> Word pathways directly from Q&A data.
//   - Inward : Characters pour through the Token Sponge Shell into Word nodes
//              (with automatic character-bigram typo resolution for unseen spellings!).
//   - Outward: Activated words pour back through the Token Sponge Shell to emit
//              every answer character-by-character from Sphere 0!
// =============================================================================

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace gllm {

static constexpr uint32_t kNumCharNodes = 96u; // ASCII 32..126 (95) + '\n' (95)
static constexpr float    kCharSphereR  = 1.24f;
static constexpr float    kTokSpongeR   = 1.12f;

enum CharGroup : uint8_t {
    kCharLower  = 0, // a-z
    kCharUpper  = 1, // A-Z
    kCharDigit  = 2, // 0-9
    kCharSymbol = 3  // space, newline, US keyboard symbols (@#?.,!+-...)
};

struct CharNodeMeta {
    char      ch;
    CharGroup group;
    float     r, g, b;
};

inline uint32_t char_to_node_id(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc >= 32u && uc <= 126u) return static_cast<uint32_t>(uc - 32u);
    if (c == '\n') return 95u;
    return 0u; // fallback to space node for control/non-ASCII bytes
}

inline char node_id_to_char(uint32_t id) {
    if (id < 95u) return static_cast<char>(32u + id);
    return '\n';
}

// Punctuation & formatting characters kept as first-class geometric tokens
// directly mapped to Sphere-0 character slots right above the Kaikki word table!
inline bool is_kept_punct(char c) {
    switch (c) {
        case '.': case ',': case '?': case '!': case ':': case ';':
        case '(': case ')': case '"': case '-': case '/': case '%':
        case '$': case '+': case '=': case '*': case '\n':
            return true;
        default:
            return false;
    }
}

inline bool is_sphere0_digit_wid(uint32_t wid, uint32_t base_words) {
    return wid >= base_words + 16u && wid <= base_words + 25u;
}

// -----------------------------------------------------------------------------
// Concept-Conditioned Digit-Order Channels (`GNUM` sidecar)
//   A number such as 299,792,458 is still emitted as ordered Sphere-0 tokens,
//   but the packer now carves (question_word, digits_so_far) -> next_token so the
//   ORDER of the digits is preserved per concept (light, speed, ...).
//   Must match PTX `gpu_beam_expand_global` bit-for-bit!
// -----------------------------------------------------------------------------
static constexpr uint32_t kNumEndWid   = 0xFFFFFFFCu; // "number ends here" target
static constexpr uint32_t kNumSeedHash = 0x811C9DC5u; // prefix hash of an empty number
static constexpr uint8_t  kNumClsNone  = 0u;
static constexpr uint8_t  kNumClsDigit = 1u;          // Sphere-0 digit or all-digit lexicon word ("000", "10")
static constexpr uint8_t  kNumClsSep   = 2u;          // Sphere-0 ',' or '.' (only inside a number)

inline uint32_t num_hash_step(uint32_t h, uint32_t wid) {
    h ^= wid;
    h *= 16777619u;
    h ^= (h >> 15);
    return h;
}

// 31-bit tagged key for unordered question word pair (q1 < q2) in `GNUM` hash table.
// Bit 31 = 1 guarantees zero collision with single word_ids (< 2^31) and never hits 0xFFFFFFFD.
inline uint32_t qpair_num_key(uint32_t q1, uint32_t q2) {
    uint32_t a = q1 < q2 ? q1 : q2;
    uint32_t b = q1 < q2 ? q2 : q1;
    uint32_t h = (a * 2654435761u) ^ (b * 2246822519u);
    h ^= (h >> 16);
    h *= 2246822519u;
    h ^= (h >> 13);
    h |= 0x80000000u;
    if (h == 0xFFFFFFFDu) h = 0xFFFFFFFCu;
    return h;
}

// Builds the per-token number class table from any lexicon with id_to_word filled.
template <typename LexT>
inline std::vector<uint8_t> build_num_class(const LexT& lex) {
    std::vector<uint8_t> cls(lex.num_words, kNumClsNone);
    const uint32_t base = lex.base_word_count ? lex.base_word_count : lex.num_words;
    for (uint32_t w = 0; w < base && w < lex.id_to_word.size(); ++w) {
        const std::string& s = lex.id_to_word[w];
        if (s.empty()) continue;
        bool all_dig = true;
        for (unsigned char c : s) if (!std::isdigit(c)) { all_dig = false; break; }
        if (all_dig) cls[w] = kNumClsDigit;
    }
    if (lex.base_word_count && lex.num_words >= lex.base_word_count + kNumCharNodes) {
        for (uint32_t d = 16u; d <= 25u; ++d) cls[lex.base_word_count + d] = kNumClsDigit;
        cls[lex.base_word_count + char_to_node_id(',')] = kNumClsSep;
        cls[lex.base_word_count + char_to_node_id('.')] = kNumClsSep;
    }
    return cls;
}

// Finds whether a token sequence currently ends inside a number and returns the
// prefix hash of that number (digits + inner separators) so far.
inline bool num_context_of(const std::vector<uint32_t>& ws, const std::vector<uint8_t>& cls, uint32_t& h_out) {
    h_out = kNumSeedHash;
    if (ws.empty()) return false;
    size_t end = ws.size();
    size_t s = end;
    while (s > 0) {
        uint32_t w = ws[s - 1];
        uint8_t c = (w < cls.size()) ? cls[w] : kNumClsNone;
        if (c == kNumClsNone) break;
        --s;
    }
    while (s < end && cls[ws[s]] == kNumClsSep) ++s; // a number never starts with a separator
    if (s >= end) return false;
    uint32_t h = kNumSeedHash;
    for (size_t i = s; i < end; ++i) h = num_hash_step(h, ws[i]);
    h_out = h;
    return true;
}

// Appends the 96 Sphere-0 character token slots onto a loaded Lexicon so every
// punctuation mark, newline, and OOV numeric digit has a canonical in-bounds token ID (`base + cid`)!
template <typename LexT>
inline void append_sphere0_punct_tokens(LexT& lex) {
    lex.base_word_count = lex.num_words;
    lex.primary_pos.resize(lex.base_word_count + kNumCharNodes, 11u);
    for (uint32_t d = 16u; d <= 25u; ++d) {
        lex.primary_pos[lex.base_word_count + d] = 9u; // POS 9 = num ('0'..'9')
    }
    if (!lex.pos_mask.empty()) lex.pos_mask.resize(lex.base_word_count + kNumCharNodes, 0u);
    if (!lex.id_to_word.empty()) {
        lex.id_to_word.resize(lex.base_word_count + kNumCharNodes);
        for (uint32_t cid = 0; cid < kNumCharNodes; ++cid) {
            lex.id_to_word[lex.base_word_count + cid] = std::string(1, node_id_to_char(cid));
        }
    }
    lex.num_words = lex.base_word_count + kNumCharNodes;
}

// Formats a raw sequence of generated word + Sphere-0 digit/punctuation token IDs
// into clean natural typography (gluing multi-digit numbers like 299,792,458 and 3.14,
// attaching periods/commas/closing parens, honoring newlines).
template <typename LexT>
inline std::string format_tokens_natural(const std::vector<uint32_t>& wids, const LexT& lex) {
    std::string out;
    bool cap_next = true;
    bool no_space_before_next = true;
    bool prev_was_digit = false;

    auto starts_with_digit = [&](size_t idx) -> bool {
        if (idx >= wids.size()) return false;
        uint32_t nw = wids[idx];
        if (nw >= lex.num_words) return false;
        const std::string& nt = lex.id_to_word[nw];
        return !nt.empty() && std::isdigit(static_cast<unsigned char>(nt[0]));
    };

    for (size_t i = 0; i < wids.size(); ++i) {
        uint32_t w = wids[i];
        if (w >= lex.num_words) continue;
        const std::string& tok = lex.id_to_word[w];
        if (tok.empty()) continue;

        bool is_s0 = (w >= lex.base_word_count);
        char c0 = tok[0];
        if (is_s0 && std::isdigit(static_cast<unsigned char>(c0))) {
            // Sphere-0 digit: glue directly to previous digit or decimal/comma inside a number!
            if (!prev_was_digit && !no_space_before_next && !out.empty()) out.push_back(' ');
            out.push_back(c0);
            cap_next = false;
            no_space_before_next = false;
            prev_was_digit = true;
        } else if (is_s0) {
            bool num_sep = prev_was_digit && (c0 == ',' || c0 == '.') && starts_with_digit(i + 1);
            if (c0 == '\n') {
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
                cap_next = true;
                no_space_before_next = true;
                prev_was_digit = false;
            } else if (num_sep) {
                out.push_back(c0);
                no_space_before_next = true;
                // Keep prev_was_digit = true so next digit glues with zero space (e.g. 299,792,458 or 3.14)!
            } else if (c0 == '.' || c0 == ',' || c0 == '?' || c0 == '!' ||
                       c0 == ':' || c0 == ';' || c0 == ')' || c0 == '%') {
                out.push_back(c0);
                if (c0 == '.' || c0 == '?' || c0 == '!') cap_next = true;
                no_space_before_next = false;
                prev_was_digit = false;
            } else if (c0 == '(' || c0 == '$') {
                if (!no_space_before_next && !out.empty()) out.push_back(' ');
                out.push_back(c0);
                no_space_before_next = true;
                prev_was_digit = false;
            } else if (c0 == '-' || c0 == '/') {
                out.push_back(c0);
                no_space_before_next = true;
                prev_was_digit = false;
            } else {
                if (!no_space_before_next && !out.empty()) out.push_back(' ');
                out.push_back(c0);
                no_space_before_next = false;
                prev_was_digit = false;
            }
        } else {
            bool all_dig = true;
            for (unsigned char ch : tok) if (!std::isdigit(ch)) { all_dig = false; break; }
            if (!(all_dig && prev_was_digit) && !no_space_before_next && !out.empty()) out.push_back(' ');
            std::string s = tok;
            if (cap_next && !s.empty()) {
                s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
                cap_next = false;
            }
            out += s;
            no_space_before_next = false;
            prev_was_digit = !s.empty() && std::isdigit(static_cast<unsigned char>(s.back()));
        }
    }
    return out;
}

inline const std::array<CharNodeMeta, kNumCharNodes>& char_node_meta() {
    static const auto kMeta = []() {
        std::array<CharNodeMeta, kNumCharNodes> arr{};
        for (uint32_t i = 0; i < kNumCharNodes; ++i) {
            char c = node_id_to_char(i);
            unsigned char uc = static_cast<unsigned char>(c);
            if (uc >= 'a' && uc <= 'z') {
                arr[i] = {c, kCharLower, 0.24f, 0.90f, 1.00f}; // sky cyan
            } else if (uc >= 'A' && uc <= 'Z') {
                arr[i] = {c, kCharUpper, 1.00f, 0.86f, 0.30f}; // royal gold
            } else if (uc >= '0' && uc <= '9') {
                arr[i] = {c, kCharDigit, 1.00f, 0.48f, 0.20f}; // bright orange
            } else {
                arr[i] = {c, kCharSymbol, 0.86f, 0.44f, 1.00f}; // neon violet
            }
        }
        return arr;
    }();
    return kMeta;
}

struct TokenInStep {
    std::string raw_chars;     // Exact characters entered on Sphere 0
    std::string resolved_word; // Word activated on Sphere 1 (may resolve typos!)
    uint32_t    word_id   = 0;
    uint8_t     pos_id    = 0;
    bool        typo_fixed = false;
    std::vector<uint32_t> char_ids;
};

struct CharEmitStep {
    uint32_t char_id = 0;
    char     ch      = ' ';
    uint32_t word_id = 0; // Parent word node on Sphere 1 (0xFFFFFFFF for pure punctuation/space)
    uint8_t  pos_id  = 11u;
    uint8_t  syn_id  = 6u;
};

class TokenSponge {
public:
    // Purely learned Character-to-Character transition matrix inside the Token Sponge Shell
    uint64_t char_bigram[kNumCharNodes][kNumCharNodes] = {};
    uint64_t total_char_flows = 0;

    // Carved Character-Bigram -> Word channels for pure geometric typo/spelling collision!
    // key = (c1 << 7) | c2 -> list of word_ids carved through that character-pair pore
    std::unordered_map<uint32_t, std::vector<uint32_t>> cpair_to_words;
    std::unordered_set<uint32_t> carved_words;
    uint64_t total_token_tunnels = 0;

    // Track per-character carved channel density for 3D Token Sponge Shell visualization
    std::array<uint64_t, kNumCharNodes> char_carve_hits{};

    void clear() {
        for (uint32_t a = 0; a < kNumCharNodes; ++a) {
            char_carve_hits[a] = 0;
            for (uint32_t b = 0; b < kNumCharNodes; ++b) char_bigram[a][b] = 0;
        }
        cpair_to_words.clear();
        carved_words.clear();
        total_char_flows = 0;
        total_token_tunnels = 0;
    }

    static inline uint32_t cpair_key(uint32_t a, uint32_t b) {
        return (a << 7) | b;
    }

    // Carve raw text character-by-character through Sphere 0 & Token Sponge Shell
    void carve_text_chars(const std::string& text) {
        if (text.empty()) return;
        uint32_t prev = 0u;
        bool has_prev = false;
        for (char c : text) {
            uint32_t cid = char_to_node_id(c);
            char_carve_hits[cid]++;
            if (has_prev) {
                char_bigram[prev][cid]++;
                total_char_flows++;
            }
            prev = cid;
            has_prev = true;
        }
    }

    // Carve a word's character-pair pores into the Token Sponge Shell (Sphere 0 <-> Sphere 1)
    void carve_word_spelling(uint32_t wid, const std::string& lower_word) {
        if (lower_word.size() < 2) return;
        if (!carved_words.insert(wid).second) return;
        // Boundary markers (space=0) + internal character bigrams
        uint32_t prev = 0u;
        for (char c : lower_word) {
            uint32_t cid = char_to_node_id(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            cpair_to_words[cpair_key(prev, cid)].push_back(wid);
            total_token_tunnels++;
            prev = cid;
        }
        cpair_to_words[cpair_key(prev, 0u)].push_back(wid);
        total_token_tunnels++;
    }

    // Pure character-bigram fluid collision in the Token Sponge Shell for unseen/misspelled tokens!
    // Returns matching word_id (or UINT32_MAX if no strong carved spelling tunnel exists).
    template <typename LexT>
    uint32_t resolve_spelling_collision(const std::string& low, const LexT& lex) const {
        if (low.size() < 4 || cpair_to_words.empty()) return 0xFFFFFFFFu;
        // Don't rewrite pure numeric tokens — digits 0-9 stand on their own!
        bool has_digit = false;
        for (unsigned char c : low) if (std::isdigit(c)) has_digit = true;
        if (has_digit) return 0xFFFFFFFFu;

        std::unordered_map<uint32_t, float> scores;
        uint32_t prev = 0u;
        uint32_t n_pairs = 0;
        auto pour_pair = [&](uint32_t a, uint32_t b) {
            n_pairs++;
            auto it = cpair_to_words.find(cpair_key(a, b));
            if (it == cpair_to_words.end() || it->second.empty()) return;
            float w = 1.0f / std::sqrt(static_cast<float>(it->second.size()));
            for (uint32_t wid : it->second) scores[wid] += w;
        };
        for (char c : low) {
            uint32_t cid = char_to_node_id(c);
            pour_pair(prev, cid);
            prev = cid;
        }
        pour_pair(prev, 0u);
        if (scores.empty()) return 0xFFFFFFFFu;

        uint32_t best_wid = 0xFFFFFFFFu;
        float best_sc = 0.0f;
        for (const auto& kv : scores) {
            if (kv.first >= lex.num_words) continue;
            const std::string& cand = lex.id_to_word[kv.first];
            int ldiff = std::abs(static_cast<int>(cand.size()) - static_cast<int>(low.size()));
            if (ldiff > 2) continue;
            // Pure character-length normalized overlap (Dice-like overlap of shared carved pores)
            float norm_sc = kv.second / static_cast<float>(std::max<size_t>(cand.size(), low.size()));
            if (norm_sc > best_sc) {
                best_sc = norm_sc;
                best_wid = kv.first;
            }
        }
        // Pick highest-collision carved spelling tunnel within edit distance <= 2 (zero magic thresholds!)
        if (best_wid == 0xFFFFFFFFu) return 0xFFFFFFFFu;
        const std::string& bw = lex.id_to_word[best_wid];
        if (edit_distance_small(low, bw) <= 2) return best_wid;
        return 0xFFFFFFFFu;
    }

    static int edit_distance_small(const std::string& a, const std::string& b) {
        const size_t n = a.size(), m = b.size();
        if (n > 32 || m > 32) return 99;
        int dp[33][33];
        for (size_t i = 0; i <= n; ++i) dp[i][0] = static_cast<int>(i);
        for (size_t j = 0; j <= m; ++j) dp[0][j] = static_cast<int>(j);
        for (size_t i = 1; i <= n; ++i) {
            for (size_t j = 1; j <= m; ++j) {
                int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
                dp[i][j] = std::min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost});
            }
        }
        return dp[n][m];
    }

    // Inward Token Engine pass: raw US-keyboard characters (Sphere 0) -> Token Sponge -> Words + Punctuation (Sphere 1)
    template <typename LexT>
    std::vector<TokenInStep> encode_input_from_chars(const std::string& raw_text, const LexT& lex) const {
        std::vector<TokenInStep> out;
        size_t i = 0, n = raw_text.size();
        while (i < n) {
            unsigned char ch = static_cast<unsigned char>(raw_text[i]);
            if (std::isalnum(ch)) {
                size_t s = i;
                while (i < n && (std::isalnum(static_cast<unsigned char>(raw_text[i])) ||
                                 (raw_text[i] == '\'' && i + 1 < n && std::isalpha(static_cast<unsigned char>(raw_text[i + 1]))))) {
                    ++i;
                }
                TokenInStep step;
                step.raw_chars = raw_text.substr(s, i - s);
                std::string low = step.raw_chars;
                for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                for (char c : step.raw_chars) step.char_ids.push_back(char_to_node_id(c));

                auto it = lex.word_to_id.find(low);
                if (it != lex.word_to_id.end()) {
                    step.word_id = it->second;
                    step.pos_id  = lex.primary_pos[it->second];
                    step.resolved_word = low;
                    step.typo_fixed = false;
                    out.push_back(std::move(step));
                } else {
                    bool all_dig = !low.empty();
                    for (unsigned char c : low) if (!std::isdigit(c)) { all_dig = false; break; }
                    if (all_dig && lex.base_word_count > 0 && lex.num_words >= lex.base_word_count + kNumCharNodes) {
                        for (char d : low) {
                            uint32_t cid = char_to_node_id(d);
                            TokenInStep ds;
                            ds.raw_chars.assign(1, d);
                            ds.resolved_word = ds.raw_chars;
                            ds.word_id = lex.base_word_count + cid;
                            ds.pos_id  = 9u;
                            ds.typo_fixed = false;
                            ds.char_ids.push_back(cid);
                            out.push_back(std::move(ds));
                        }
                    } else {
                        uint32_t resolved = resolve_spelling_collision(low, lex);
                        if (resolved != 0xFFFFFFFFu) {
                            step.word_id = resolved;
                            step.pos_id  = lex.primary_pos[resolved];
                            step.resolved_word = lex.id_to_word[resolved];
                            step.typo_fixed = true;
                        } else {
                            uint32_t h = 2166136261u;
                            for (unsigned char c : low) { h ^= c; h *= 16777619u; }
                            uint32_t base_n = lex.base_word_count ? lex.base_word_count : std::max(1u, lex.num_words);
                            step.word_id = h % base_n;
                            bool has_dig = false;
                            for (unsigned char c : step.raw_chars) if (std::isdigit(c)) has_dig = true;
                            step.pos_id = has_dig ? 9u : (std::isupper(static_cast<unsigned char>(step.raw_chars[0])) ? 4u : 0u);
                            step.resolved_word = low;
                            step.typo_fixed = false;
                        }
                        out.push_back(std::move(step));
                    }
                }
            } else if (is_kept_punct(raw_text[i]) && lex.base_word_count > 0 && lex.num_words >= lex.base_word_count + kNumCharNodes) {
                char pc = raw_text[i++];
                uint32_t cid = char_to_node_id(pc);
                TokenInStep step;
                step.raw_chars.assign(1, pc);
                step.resolved_word = step.raw_chars;
                step.word_id = lex.base_word_count + cid;
                step.pos_id  = 11u;
                step.typo_fixed = false;
                step.char_ids.push_back(cid);
                out.push_back(std::move(step));
            } else {
                ++i;
            }
        }
        return out;
    }

    // Outward Token Engine pass: Word sequence (Sphere 1) -> Token Sponge -> Characters (Sphere 0)!
    template <typename LexT>
    std::vector<CharEmitStep> decode_output_to_chars(const std::string& raw_answer,
                                                     const LexT& lex,
                                                     const std::vector<uint8_t>& word_syn_tags) const {
        std::vector<CharEmitStep> steps;
        steps.reserve(raw_answer.size());
        size_t i = 0, n = raw_answer.size();
        size_t word_idx = 0;
        while (i < n) {
            if (std::isalnum(static_cast<unsigned char>(raw_answer[i]))) {
                size_t s = i;
                while (i < n && (std::isalnum(static_cast<unsigned char>(raw_answer[i])) ||
                                 (raw_answer[i] == '\'' && i + 1 < n && std::isalpha(static_cast<unsigned char>(raw_answer[i + 1]))))) {
                    ++i;
                }
                std::string raw_w = raw_answer.substr(s, i - s);
                std::string low = raw_w;
                for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                uint32_t wid = 0;
                uint8_t  pid = 0;
                auto it = lex.word_to_id.find(low);
                if (it != lex.word_to_id.end()) {
                    wid = it->second;
                    pid = lex.primary_pos[wid];
                } else {
                    uint32_t h = 2166136261u;
                    for (unsigned char c : low) { h ^= c; h *= 16777619u; }
                    wid = h % std::max(1u, lex.num_words);
                    bool has_dig = false;
                    for (unsigned char c : raw_w) if (std::isdigit(c)) has_dig = true;
                    pid = has_dig ? 9u : (std::isupper(static_cast<unsigned char>(raw_w[0])) ? 4u : 0u);
                }
                uint8_t sid = word_idx < word_syn_tags.size() ? word_syn_tags[word_idx] : 4u;
                word_idx++;
                for (char c : raw_w) {
                    steps.push_back({char_to_node_id(c), c, wid, pid, sid});
                }
            } else {
                char c = raw_answer[i++];
                steps.push_back({char_to_node_id(c), c, 0xFFFFFFFFu, 11u, 6u});
            }
        }
        return steps;
    }
};

} // namespace gllm
