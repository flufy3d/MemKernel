#include "mk_npz.hpp"

#ifndef MINIZ_NO_STDIO
#  define MINIZ_NO_STDIO
#endif
#ifndef MINIZ_NO_ARCHIVE_APIS
#  define MINIZ_NO_ARCHIVE_APIS
#endif
#ifndef MINIZ_NO_TIME
#  define MINIZ_NO_TIME
#endif
#ifndef MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#  define MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#endif
#include "miniz.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace mk {

namespace {

inline uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void wr_u16(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void wr_u32(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

std::vector<uint8_t> raw_deflate(const uint8_t * src, size_t len) {
    mz_stream zs{};
    if (mz_deflateInit2(&zs, MZ_DEFAULT_COMPRESSION, MZ_DEFLATED, -MZ_DEFAULT_WINDOW_BITS, 8, MZ_DEFAULT_STRATEGY) != MZ_OK) {
        throw std::runtime_error("miniz deflateInit2 failed");
    }
    zs.next_in = src;
    zs.avail_in = static_cast<unsigned int>(len);

    std::vector<uint8_t> out;
    out.resize(static_cast<size_t>(mz_deflateBound(&zs, static_cast<mz_ulong>(len))) + 64);
    zs.next_out = out.data();
    zs.avail_out = static_cast<unsigned int>(out.size());

    int rc = mz_deflate(&zs, MZ_FINISH);
    size_t produced = static_cast<size_t>(zs.total_out);
    mz_deflateEnd(&zs);
    if (rc != MZ_STREAM_END) {
        throw std::runtime_error("miniz deflate failed");
    }
    out.resize(produced);
    return out;
}

std::vector<uint8_t> raw_inflate(const uint8_t * src, size_t comp_len, size_t uncomp_len) {
    mz_stream zs{};
    if (mz_inflateInit2(&zs, -MZ_DEFAULT_WINDOW_BITS) != MZ_OK) {
        throw std::runtime_error("miniz inflateInit2 failed");
    }
    zs.next_in = src;
    zs.avail_in = static_cast<unsigned int>(comp_len);

    std::vector<uint8_t> out(uncomp_len);
    zs.next_out = out.data();
    zs.avail_out = static_cast<unsigned int>(out.size());

    int rc = mz_inflate(&zs, MZ_FINISH);
    size_t produced = static_cast<size_t>(zs.total_out);
    mz_inflateEnd(&zs);
    if (rc != MZ_STREAM_END || produced != uncomp_len) {
        throw std::runtime_error("miniz inflate failed (size mismatch or corrupt stream)");
    }
    return out;
}

}  // namespace

std::vector<uint8_t> encode_npy(const NpyArray & arr) {
    std::ostringstream oss;
    oss << "{'descr': " << arr.descr << ", 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < arr.shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << arr.shape[i];
    }
    if (arr.shape.size() == 1) oss << ",";
    oss << "), }";
    std::string hdr = oss.str();

    // .npy v1.0: 6 magic + 2 version + 2 header_len + header (padded to 64-byte boundary ending with '\n')
    size_t preamble = 10;
    size_t total_hdr = preamble + hdr.size() + 1;
    size_t pad = (64 - (total_hdr % 64)) % 64;
    hdr.append(pad, ' ');
    hdr.push_back('\n');

    bool use_v2 = hdr.size() > 65535;
    std::vector<uint8_t> out;
    out.reserve((use_v2 ? 12 : 10) + hdr.size() + arr.data.size());
    out.push_back(0x93);
    out.push_back('N'); out.push_back('U'); out.push_back('M'); out.push_back('P'); out.push_back('Y');
    if (use_v2) {
        out.push_back(2);
        out.push_back(0);
        wr_u32(out, static_cast<uint32_t>(hdr.size()));
    } else {
        out.push_back(1);
        out.push_back(0);
        wr_u16(out, static_cast<uint16_t>(hdr.size()));
    }
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), arr.data.begin(), arr.data.end());
    return out;
}

NpyArray decode_npy(const uint8_t * buf, size_t len) {
    if (len < 10 || buf[0] != 0x93 || std::memcmp(buf + 1, "NUMPY", 5) != 0) {
        throw std::runtime_error("invalid .npy magic header");
    }
    uint8_t major = buf[6];
    size_t hdr_len = 0;
    size_t data_off = 0;
    if (major == 1) {
        hdr_len = rd_u16(buf + 8);
        data_off = 10 + hdr_len;
    } else if (major == 2 || major == 3) {
        if (len < 12) throw std::runtime_error("truncated .npy v2/v3 header");
        hdr_len = rd_u32(buf + 8);
        data_off = 12 + hdr_len;
    } else {
        throw std::runtime_error("unsupported .npy major version");
    }
    if (data_off > len) {
        throw std::runtime_error("truncated .npy payload");
    }

    std::string hdr(reinterpret_cast<const char *>(buf + (data_off - hdr_len)), hdr_len);
    NpyArray out;

    // Parse 'shape': (...)
    size_t sp = hdr.find("'shape'");
    if (sp != std::string::npos) {
        size_t lp = hdr.find('(', sp);
        size_t rp = (lp != std::string::npos) ? hdr.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos) {
            std::string inner = hdr.substr(lp + 1, rp - lp - 1);
            size_t pos = 0;
            while (pos < inner.size()) {
                while (pos < inner.size() && (inner[pos] == ' ' || inner[pos] == ',')) ++pos;
                if (pos >= inner.size()) break;
                size_t end = pos;
                while (end < inner.size() && inner[end] >= '0' && inner[end] <= '9') ++end;
                if (end > pos) {
                    out.shape.push_back(static_cast<size_t>(std::stoull(inner.substr(pos, end - pos))));
                }
                pos = end;
            }
        }
    }

    // Parse 'descr' substring (best-effort informational)
    size_t dp = hdr.find("'descr'");
    if (dp != std::string::npos) {
        size_t colon = hdr.find(':', dp);
        size_t fo = hdr.find("'fortran_order'", dp);
        if (colon != std::string::npos && fo != std::string::npos && fo > colon) {
            std::string sub = hdr.substr(colon + 1, fo - colon - 1);
            while (!sub.empty() && (sub.front() == ' ' || sub.front() == '\t')) sub.erase(sub.begin());
            while (!sub.empty() && (sub.back() == ' ' || sub.back() == ',' || sub.back() == '\t')) sub.pop_back();
            out.descr = std::move(sub);
        }
    }

    out.data.assign(buf + data_off, buf + len);
    return out;
}

std::filesystem::path path_from_utf8(const std::string & path) {
    try {
        return std::filesystem::u8path(path);
    } catch (const std::exception &) {
        return std::filesystem::path(path);
    }
}

void write_npz(const std::string & path, const std::map<std::string, NpyArray> & arrays) {
    struct EntryMeta {
        std::string fname;
        uint32_t crc;
        uint32_t comp_size;
        uint32_t uncomp_size;
        uint32_t local_offset;
        uint16_t method;
    };

    std::vector<uint8_t> zip;
    std::vector<EntryMeta> entries;
    entries.reserve(arrays.size());

    for (const auto & kv : arrays) {
        std::string fname = kv.first;
        if (fname.size() < 4 || fname.substr(fname.size() - 4) != ".npy") {
            fname += ".npy";
        }
        std::vector<uint8_t> raw = encode_npy(kv.second);
        uint32_t crc = static_cast<uint32_t>(mz_crc32(MZ_CRC32_INIT, nullptr, 0));
        if (!raw.empty()) {
            crc = static_cast<uint32_t>(mz_crc32(crc, raw.data(), raw.size()));
        }
        std::vector<uint8_t> comp = raw_deflate(raw.data(), raw.size());
        const uint16_t method = 8;  // DEFLATE

        EntryMeta em;
        em.fname = fname;
        em.crc = crc;
        em.comp_size = static_cast<uint32_t>(comp.size());
        em.uncomp_size = static_cast<uint32_t>(raw.size());
        em.local_offset = static_cast<uint32_t>(zip.size());
        em.method = method;
        entries.push_back(em);

        // Local file header (30 bytes + fname)
        wr_u32(zip, 0x04034B50u);
        wr_u16(zip, 20);  // version needed
        wr_u16(zip, 0);   // flags
        wr_u16(zip, em.method);
        wr_u16(zip, 0);   // mod time
        wr_u16(zip, 0);   // mod date
        wr_u32(zip, em.crc);
        wr_u32(zip, em.comp_size);
        wr_u32(zip, em.uncomp_size);
        wr_u16(zip, static_cast<uint16_t>(fname.size()));
        wr_u16(zip, 0);   // extra len
        zip.insert(zip.end(), fname.begin(), fname.end());
        zip.insert(zip.end(), comp.begin(), comp.end());
    }

    uint32_t cd_offset = static_cast<uint32_t>(zip.size());
    for (const auto & em : entries) {
        // Central directory file header (46 bytes + fname)
        wr_u32(zip, 0x02014B50u);
        wr_u16(zip, 20);  // version made by
        wr_u16(zip, 20);  // version needed
        wr_u16(zip, 0);   // flags
        wr_u16(zip, em.method);
        wr_u16(zip, 0);
        wr_u16(zip, 0);
        wr_u32(zip, em.crc);
        wr_u32(zip, em.comp_size);
        wr_u32(zip, em.uncomp_size);
        wr_u16(zip, static_cast<uint16_t>(em.fname.size()));
        wr_u16(zip, 0);   // extra len
        wr_u16(zip, 0);   // comment len
        wr_u16(zip, 0);   // disk start
        wr_u16(zip, 0);   // internal attr
        wr_u32(zip, 0);   // external attr
        wr_u32(zip, em.local_offset);
        zip.insert(zip.end(), em.fname.begin(), em.fname.end());
    }
    uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_offset;

    // End of central directory record (22 bytes)
    wr_u32(zip, 0x06054B50u);
    wr_u16(zip, 0);
    wr_u16(zip, 0);
    wr_u16(zip, static_cast<uint16_t>(entries.size()));
    wr_u16(zip, static_cast<uint16_t>(entries.size()));
    wr_u32(zip, cd_size);
    wr_u32(zip, cd_offset);
    wr_u16(zip, 0);

    // Atomic replace: write to a sibling temp file, flush/fsync, then replace the target so a
    // crash or concurrent reader never observes a half-written npz.
    static std::atomic<uint64_t> tmp_seq{0};
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<unsigned long>(::GetCurrentProcessId()))
                               + "." + std::to_string(seq);
    const std::wstring wtmp = path_from_utf8(tmp_path).wstring();
    const std::wstring wdst = path_from_utf8(path).wstring();
    HANDLE fh = ::CreateFileW(
        wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("failed creating temp npz file: " + tmp_path + " (winerr=" + std::to_string(::GetLastError()) + ")");
    }
    const uint8_t * ptr = zip.data();
    size_t rem = zip.size();
    while (rem > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(rem, 64u * 1024u * 1024u));
        DWORD written = 0;
        if (!::WriteFile(fh, ptr, chunk, &written, nullptr) || written == 0) {
            const DWORD err = ::GetLastError();
            ::CloseHandle(fh);
            ::DeleteFileW(wtmp.c_str());
            throw std::runtime_error("failed writing npz file: " + path + " (winerr=" + std::to_string(err) + ")");
        }
        ptr += static_cast<size_t>(written);
        rem -= static_cast<size_t>(written);
    }
    if (!::FlushFileBuffers(fh)) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(fh);
        ::DeleteFileW(wtmp.c_str());
        throw std::runtime_error("failed syncing npz file: " + path + " (winerr=" + std::to_string(err) + ")");
    }
    if (!::CloseHandle(fh)) {
        const DWORD err = ::GetLastError();
        ::DeleteFileW(wtmp.c_str());
        throw std::runtime_error("failed closing npz file: " + path + " (winerr=" + std::to_string(err) + ")");
    }
    if (!::MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = ::GetLastError();
        ::DeleteFileW(wtmp.c_str());
        throw std::runtime_error("failed atomically replacing npz file: " + path + " (winerr=" + std::to_string(err) + ")");
    }
#else
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()))
                               + "." + std::to_string(seq);
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        throw std::runtime_error("failed creating temp npz file: " + tmp_path + " (" + std::strerror(errno) + ")");
    }
    const uint8_t * ptr = zip.data();
    size_t rem = zip.size();
    while (rem > 0) {
        ssize_t n = ::write(fd, ptr, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            int err = errno;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            throw std::runtime_error("failed writing npz file: " + path + " (" + std::strerror(err) + ")");
        }
        ptr += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        int err = errno;
        ::close(fd);
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("failed syncing npz file: " + path + " (" + std::strerror(err) + ")");
    }
    if (::close(fd) != 0) {
        int err = errno;
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("failed closing npz file: " + path + " (" + std::strerror(err) + ")");
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        int err = errno;
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("failed atomically replacing npz file: " + path + " (" + std::strerror(err) + ")");
    }
#endif
}

std::map<std::string, NpyArray> read_npz(const std::string & path) {
    std::ifstream ifs(path_from_utf8(path), std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("cannot open npz file: " + path);
    }
    const auto sz = ifs.tellg();
    if (sz < 22) {
        throw std::runtime_error("npz file too small: " + path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char *>(buf.data()), sz);
    if (!ifs) {
        throw std::runtime_error("failed reading npz file: " + path);
    }

    // Locate End of Central Directory (EOCD) scanning backwards from end (handles ZIP comments & data descriptors!)
    size_t eocd = std::string::npos;
    size_t min_pos = (buf.size() > 65557) ? (buf.size() - 65557) : 0;
    for (size_t pos = buf.size() - 22; ; --pos) {
        if (rd_u32(buf.data() + pos) == 0x06054B50u) {
            eocd = pos;
            break;
        }
        if (pos == min_pos) break;
    }
    if (eocd == std::string::npos) {
        throw std::runtime_error("invalid ZIP/npz: EOCD not found");
    }

    uint16_t n_entries = rd_u16(buf.data() + eocd + 10);
    uint32_t cd_size   = rd_u32(buf.data() + eocd + 12);
    uint32_t cd_offset = rd_u32(buf.data() + eocd + 16);
    if (static_cast<size_t>(cd_offset) + cd_size > buf.size()) {
        throw std::runtime_error("corrupt ZIP central directory");
    }

    std::map<std::string, NpyArray> out;
    size_t cur = cd_offset;
    for (uint16_t idx = 0; idx < n_entries; ++idx) {
        if (cur + 46 > buf.size() || rd_u32(buf.data() + cur) != 0x02014B50u) {
            throw std::runtime_error("corrupt ZIP central directory entry");
        }
        uint16_t method      = rd_u16(buf.data() + cur + 10);
        uint32_t comp_size   = rd_u32(buf.data() + cur + 20);
        uint32_t uncomp_size = rd_u32(buf.data() + cur + 24);
        uint16_t name_len    = rd_u16(buf.data() + cur + 28);
        uint16_t extra_len   = rd_u16(buf.data() + cur + 30);
        uint16_t comment_len = rd_u16(buf.data() + cur + 32);
        uint32_t local_off   = rd_u32(buf.data() + cur + 42);
        if (cur + 46 + name_len + extra_len + comment_len > buf.size()) {
            throw std::runtime_error("truncated ZIP central directory entry");
        }
        std::string fname(reinterpret_cast<const char *>(buf.data() + cur + 46), name_len);
        cur += 46 + name_len + extra_len + comment_len;

        // Read local header to find exact payload offset
        if (static_cast<size_t>(local_off) + 30 > buf.size() || rd_u32(buf.data() + local_off) != 0x04034B50u) {
            throw std::runtime_error("corrupt ZIP local header for " + fname);
        }
        uint16_t l_name_len  = rd_u16(buf.data() + local_off + 26);
        uint16_t l_extra_len = rd_u16(buf.data() + local_off + 28);
        size_t payload_off = static_cast<size_t>(local_off) + 30 + l_name_len + l_extra_len;
        if (payload_off + comp_size > buf.size()) {
            throw std::runtime_error("truncated ZIP payload for " + fname);
        }

        std::vector<uint8_t> raw;
        if (method == 0) {
            raw.assign(buf.data() + payload_off, buf.data() + payload_off + uncomp_size);
        } else if (method == 8) {
            raw = raw_inflate(buf.data() + payload_off, comp_size, uncomp_size);
        } else {
            throw std::runtime_error("unsupported ZIP compression method for " + fname);
        }

        std::string key = fname;
        if (key.size() >= 4 && key.substr(key.size() - 4) == ".npy") {
            key.resize(key.size() - 4);
        }
        out.emplace(std::move(key), decode_npy(raw.data(), raw.size()));
    }
    return out;
}

}  // namespace mk
