#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace mk {

struct NpyArray {
    std::string descr;           // Python literal descr, e.g. "'|u1'" or "[('item_id', '<u2'), ...]"
    std::vector<size_t> shape;
    std::vector<uint8_t> data;
};

// Serialize a single NpyArray into standard NumPy .npy v1.0 format.
std::vector<uint8_t> encode_npy(const NpyArray & arr);

// Parse a standard NumPy .npy v1.0/v2.0/v3.0 byte buffer into NpyArray.
NpyArray decode_npy(const uint8_t * buf, size_t len);

// Write a compressed .npz (ZIP + DEFLATE) file fully compatible with numpy.load().
void write_npz(const std::string & path, const std::map<std::string, NpyArray> & arrays);

// Read a .npz (ZIP STORED or DEFLATE) file created by numpy.savez/savez_compressed or write_npz().
std::map<std::string, NpyArray> read_npz(const std::string & path);

}  // namespace mk
