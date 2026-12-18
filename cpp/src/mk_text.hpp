#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mk {

// Strip control chars, apply NFKC compatibility normalization, collapse whitespace & trim.
std::string clean_text(const std::string & text);

// Case- and delimiter-insensitive normalization key for sparse matching and canonical lookup.
std::string norm_key(const std::string & text);

// Neutralize structural XML tags (<profile>, <recalled_memory>, <tool_response>, <memory>, <system>, <user>, <assistant>).
std::string neutralize_xml(const std::string & text);

// Extract structural hard literals (exact parity with memkernel/common.py:_RE_HARD_LIT).
std::vector<std::string> extract_hard_literals(const std::string & text);

// Truncate UTF-8 string to at most max_bytes without splitting a multi-byte sequence.
std::string truncate_bytes_utf8(const std::string & text, size_t max_bytes);

// Unicode-aware lowercase matching Python str.lower() on BMP/general Unicode.
std::string to_lower_utf8(const std::string & text);

// Number of Unicode codepoints in a UTF-8 string (matches Python len(str)).
size_t utf8_codepoint_len(const std::string & text);

// Prefix slice by Unicode codepoint count (matches Python str[:max_cp]).
std::string utf8_slice_codepoints(const std::string & text, size_t max_cp);

// Compute lowercase hex SHA-256 over arbitrary byte chunks.
std::string sha256_hex(const std::vector<std::pair<const uint8_t *, size_t>> & chunks);
std::string sha256_text(const std::string & text);

}  // namespace mk
