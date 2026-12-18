#include "mk_text.hpp"

#include "unicode.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace mk {

namespace {

inline bool is_ascii_alpha(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_ascii_upper(uint32_t c) {
    return c >= 'A' && c <= 'Z';
}

inline bool is_ascii_lower(uint32_t c) {
    return c >= 'a' && c <= 'z';
}

inline bool is_ascii_digit(uint32_t c) {
    return c >= '0' && c <= '9';
}

inline bool is_ascii_alnum_u(uint32_t c) {
    return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
}

inline bool is_unicode_word_char(uint32_t cp) {
    if (cp == '_' || is_ascii_alnum_u(cp)) {
        return true;
    }
    if (cp < 128) {
        return false;
    }
    if (cp >= 0x4E00u && cp <= 0x9FFFu) {
        return true;
    }
    const auto fl = unicode_cpt_flags_from_cpt(cp);
    return fl.is_letter || fl.is_number;
}

inline bool is_unicode_ws(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    if (cp < 128) {
        return false;
    }
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return unicode_cpt_flags_from_cpt(cp).is_whitespace;
}

inline bool is_ctrl_strip(uint32_t cp) {
    return (cp <= 0x08u) || cp == 0x0Bu || cp == 0x0Cu || (cp >= 0x0Eu && cp <= 0x1Fu) || cp == 0x7Fu;
}

// Compatibility decomposition (NFKC subset covering fullwidth ASCII, compatibility spaces,
// superscripts/ligatures/ellipsis) followed by canonical NFC composition via llama.cpp unicode tables.
std::vector<uint32_t> normalize_nfkc_cpts(const std::string & text) {
    auto raw = unicode_cpts_from_utf8(text);
    std::vector<uint32_t> compat;
    compat.reserve(raw.size());
    for (uint32_t cp : raw) {
        if (cp >= 0xFF01u && cp <= 0xFF5Eu) {
            compat.push_back(cp - 0xFEE0u);
        } else if (cp == 0x3000u || cp == 0x00A0u || (cp >= 0x2000u && cp <= 0x200Au) ||
                   cp == 0x202Fu || cp == 0x205Fu) {
            compat.push_back(' ');
        } else if (cp == 0x2026u) {
            compat.push_back('.');
            compat.push_back('.');
            compat.push_back('.');
        } else if (cp == 0x00B2u) {
            compat.push_back('2');
        } else if (cp == 0x00B3u) {
            compat.push_back('3');
        } else if (cp == 0x00B9u) {
            compat.push_back('1');
        } else if (cp == 0xFB00u) {
            compat.push_back('f'); compat.push_back('f');
        } else if (cp == 0xFB01u) {
            compat.push_back('f'); compat.push_back('i');
        } else if (cp == 0xFB02u) {
            compat.push_back('f'); compat.push_back('l');
        } else if (cp == 0xFB03u) {
            compat.push_back('f'); compat.push_back('f'); compat.push_back('i');
        } else if (cp == 0xFB04u) {
            compat.push_back('f'); compat.push_back('f'); compat.push_back('l');
        } else {
            compat.push_back(cp);
        }
    }
    return unicode_cpts_normalize_nfc(compat);
}

std::string cpts_to_utf8(const std::vector<uint32_t> & cpts) {
    std::string out;
    out.reserve(cpts.size());
    for (uint32_t cp : cpts) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else {
            out += unicode_cpt_to_utf8(cp);
        }
    }
    return out;
}

inline char ascii_lower_ch(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

}  // namespace

std::string clean_text(const std::string & text) {
    if (text.empty()) return "";
    auto cpts = normalize_nfkc_cpts(text);
    std::string out;
    out.reserve(text.size());
    bool in_ws = true;  // trims leading whitespace
    for (uint32_t cp : cpts) {
        if (is_ctrl_strip(cp) || is_unicode_ws(cp)) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            if (cp < 0x80u) {
                out.push_back(static_cast<char>(cp));
            } else {
                out += unicode_cpt_to_utf8(cp);
            }
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

std::string norm_key(const std::string & text) {
    if (text.empty()) return "";
    auto cpts = normalize_nfkc_cpts(text);
    std::string out;
    out.reserve(text.size());
    bool in_ws = true;
    for (uint32_t cp : cpts) {
        uint32_t low = (cp < 128u)
            ? static_cast<uint32_t>(ascii_lower_ch(static_cast<char>(cp)))
            : unicode_tolower(cp);
        if (is_unicode_word_char(low)) {
            in_ws = false;
            if (low < 0x80u) {
                out.push_back(static_cast<char>(low));
            } else {
                out += unicode_cpt_to_utf8(low);
            }
        } else {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

std::string neutralize_xml(const std::string & text) {
    if (text.empty()) return "";
    static const char * const kTags[] = {
        "recalled_memory",
        "tool_response",
        "assistant",
        "profile",
        "memory",
        "system",
        "user",
    };
    std::string out;
    out.reserve(text.size());
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        if (text[i] == '<') {
            size_t j = i + 1;
            if (j < n && text[j] == '/') {
                ++j;
            }
            bool matched = false;
            for (const char * tag : kTags) {
                size_t tlen = 0;
                while (tag[tlen] != '\0') ++tlen;
                if (j + tlen <= n) {
                    bool eq = true;
                    for (size_t k = 0; k < tlen; ++k) {
                        if (ascii_lower_ch(text[j + k]) != tag[k]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        size_t after = j + tlen;
                        // \b check: next char must not be a word char
                        bool boundary_ok = (after == n);
                        if (!boundary_ok) {
                            size_t off = after;
                            uint32_t next_cp = unicode_cpt_from_utf8(text, off);
                            boundary_ok = !is_unicode_word_char(next_cp);
                        }
                        if (boundary_ok) {
                            // Find closing '>'
                            size_t close = text.find('>', after);
                            if (close != std::string::npos) {
                                // Match Python: "[" + m.group(0).strip("<>") + "]"
                                size_t s = i;
                                size_t e = close + 1;
                                while (s < e && (text[s] == '<' || text[s] == '>')) ++s;
                                while (e > s && (text[e - 1] == '<' || text[e - 1] == '>')) --e;
                                out.push_back('[');
                                out.append(text, s, e - s);
                                out.push_back(']');
                                i = close + 1;
                                matched = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (matched) continue;
        }
        out.push_back(text[i]);
        ++i;
    }
    return out;
}

std::vector<std::string> extract_hard_literals(const std::string & text) {
    std::vector<std::string> out;
    if (text.empty()) return out;

    auto cpts = unicode_cpts_from_utf8(text);
    const size_t n = cpts.size();
    std::unordered_set<std::string> seen;

    auto is_delim1 = [](uint32_t c) {
        return c == '.' || c == '/' || c == ':' || c == '_' || c == '\\' || c == '-';
    };
    auto is_delim4 = [](uint32_t c) {
        return c == '-' || c == '/' || c == '.' || c == ':';
    };

    size_t i = 0;
    while (i < n) {
        // All 5 alternatives begin with \b followed by an ASCII word char [A-Za-z0-9_].
        if (!is_ascii_alnum_u(cpts[i])) {
            ++i;
            continue;
        }
        if (i > 0 && is_unicode_word_char(cpts[i - 1])) {
            ++i;
            continue;
        }

        size_t match_end = 0;

        // Branch 1: \b[A-Za-z_][A-Za-z0-9_]*(?:[./:_\\-][A-Za-z0-9_]+)+\b
        if (is_ascii_alpha(cpts[i]) || cpts[i] == '_') {
            size_t j = i + 1;
            bool has_internal_delim_seg = false;
            while (j < n) {
                if (is_ascii_alnum_u(cpts[j])) {
                    if (cpts[j] == '_' && j + 1 < n && is_ascii_alnum_u(cpts[j + 1])) {
                        has_internal_delim_seg = true;
                    }
                    ++j;
                } else if (is_delim1(cpts[j]) && j + 1 < n && is_ascii_alnum_u(cpts[j + 1])) {
                    has_internal_delim_seg = true;
                    ++j;
                } else {
                    break;
                }
            }
            if (has_internal_delim_seg && (j == n || !is_unicode_word_char(cpts[j]))) {
                match_end = j;
            }
        }

        // Branch 2: \b[A-Z]{2,}[0-9A-Z_]*\b
        if (match_end == 0 && i + 1 < n && is_ascii_upper(cpts[i]) && is_ascii_upper(cpts[i + 1])) {
            size_t j = i + 2;
            while (j < n && (is_ascii_upper(cpts[j]) || is_ascii_digit(cpts[j]) || cpts[j] == '_')) {
                ++j;
            }
            if (j == n || !is_unicode_word_char(cpts[j])) {
                match_end = j;
            }
        }

        // Branch 3: \b[a-z]+[A-Z][A-Za-z0-9]*\b
        if (match_end == 0 && is_ascii_lower(cpts[i])) {
            size_t j = i;
            while (j < n && is_ascii_lower(cpts[j])) ++j;
            if (j > i && j < n && is_ascii_upper(cpts[j])) {
                ++j;
                while (j < n && (is_ascii_alpha(cpts[j]) || is_ascii_digit(cpts[j]))) ++j;
                if (j == n || !is_unicode_word_char(cpts[j])) {
                    match_end = j;
                }
            }
        }

        // Branch 4: \b\d+(?:[-/.:]\d+)+\b
        if (match_end == 0 && is_ascii_digit(cpts[i])) {
            size_t j = i;
            while (j < n && is_ascii_digit(cpts[j])) ++j;
            bool has_group = false;
            while (j + 1 < n && is_delim4(cpts[j]) && is_ascii_digit(cpts[j + 1])) {
                has_group = true;
                ++j;
                while (j < n && is_ascii_digit(cpts[j])) ++j;
            }
            if (has_group && (j == n || !is_unicode_word_char(cpts[j]))) {
                match_end = j;
            }
        }

        // Branch 5: \b\d{3,}\b
        if (match_end == 0 && is_ascii_digit(cpts[i])) {
            size_t j = i;
            while (j < n && is_ascii_digit(cpts[j])) ++j;
            if (j - i >= 3 && (j == n || !is_unicode_word_char(cpts[j]))) {
                match_end = j;
            }
        }

        if (match_end > i) {
            std::string tok;
            std::string low;
            tok.reserve(match_end - i);
            low.reserve(match_end - i);
            for (size_t k = i; k < match_end; ++k) {
                char c = static_cast<char>(cpts[k]);
                tok.push_back(c);
                low.push_back(ascii_lower_ch(c));
            }
            if (seen.insert(low).second) {
                out.push_back(std::move(tok));
            }
            i = match_end;
        } else {
            ++i;
        }
    }
    return out;
}

std::string truncate_bytes_utf8(const std::string & text, size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    if (max_bytes == 0) return "";
    // Match Python: b[:max_bytes].decode("utf-8", errors="ignore")
    // Strip any incomplete trailing multi-byte UTF-8 sequence starting before max_bytes.
    size_t end = max_bytes;
    // Walk back over continuation bytes (10xxxxxx)
    size_t lead = end;
    while (lead > 0 && (static_cast<uint8_t>(text[lead - 1]) & 0xC0u) == 0x80u) {
        --lead;
    }
    if (lead > 0) {
        uint8_t b = static_cast<uint8_t>(text[lead - 1]);
        size_t expected = 1;
        if ((b & 0x80u) == 0x00u) expected = 1;
        else if ((b & 0xE0u) == 0xC0u) expected = 2;
        else if ((b & 0xF0u) == 0xE0u) expected = 3;
        else if ((b & 0xF8u) == 0xF0u) expected = 4;
        if (lead - 1 + expected > max_bytes) {
            end = lead - 1;
        }
    }
    return text.substr(0, end);
}

std::string to_lower_utf8(const std::string & text) {
    if (text.empty()) return "";
    auto cpts = unicode_cpts_from_utf8(text);
    for (uint32_t & cp : cpts) {
        cp = (cp < 128u) ? static_cast<uint32_t>(ascii_lower_ch(static_cast<char>(cp))) : unicode_tolower(cp);
    }
    return cpts_to_utf8(cpts);
}

size_t utf8_codepoint_len(const std::string & text) {
    size_t count = 0;
    for (unsigned char c : text) {
        if ((c & 0xC0u) != 0x80u) ++count;
    }
    return count;
}

std::string utf8_slice_codepoints(const std::string & text, size_t max_cp) {
    if (text.empty() || max_cp == 0) return "";
    size_t cp = 0;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n && cp < max_cp) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        size_t step = (c < 0x80u) ? 1 : ((c & 0xE0u) == 0xC0u ? 2 : ((c & 0xF0u) == 0xE0u ? 3 : 4));
        if (i + step > n) break;
        i += step;
        ++cp;
    }
    return text.substr(0, i);
}

std::string sha256_hex(const std::vector<std::pair<const uint8_t *, size_t>> & chunks) {
    sha256_t ctx;
    sha256_init(&ctx);
    for (const auto & ch : chunks) {
        if (ch.first && ch.second > 0) {
            sha256_update(&ctx, ch.first, ch.second);
        }
    }
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&ctx, digest);
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i]     = kHex[(digest[i] >> 4) & 0xF];
        out[2 * i + 1] = kHex[digest[i] & 0xF];
    }
    return out;
}

std::string sha256_text(const std::string & text) {
    return sha256_hex({{reinterpret_cast<const uint8_t *>(text.data()), text.size()}});
}

}  // namespace mk
