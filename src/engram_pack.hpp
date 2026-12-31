#pragma once
#include "model.hpp"
#include <algorithm>
#include <bit>
#include <cstring>

namespace cordite::engram_pack {
static_assert(std::endian::native == std::endian::little);
constexpr int words = 128;
constexpr int width = 12;
constexpr int mask = (1 << width) - 1;
constexpr int exponent_bytes = 48;
using Packed = std::array<uint8_t, exponent_bytes + words>;

// Low-bit-first prefix codes. Three frequent exponents use two bits,
// the following ten use 3..12 bits. Twelve ones escape to a literal.
constexpr uint8_t frequent[] = {124, 125, 123, 122, 121, 126, 120, 119, 118, 117, 116, 115, 114};
struct Code {
    uint32_t bits, length;
};
struct Entry {
    uint8_t values[6], count, length;
};
struct Codec {
    std::array<Code, 256> codes{};
    std::array<Entry, mask + 1> table{};
    Codec() {
        for (unsigned i = 0; i < codes.size(); ++i)
            codes[i] = {mask | (i << width), width + 8};
        for (unsigned i = 0; i < std::size(frequent); ++i)
            codes[frequent[i]] = i < 3 ? Code{i, 2} : Code{(1u << (i - 1)) - 1, i};
        for (unsigned key = 0; key < table.size(); ++key) {
            auto &entry = table[key];
            while (entry.length + 2 <= width) {
                unsigned bits = key >> entry.length;
                unsigned index = bits & 3;
                if (index == 3)
                    index = std::countr_one(bits) + 1;
                unsigned n = std::max(2u, index);
                if (entry.length + n > width)
                    break;
                entry.values[entry.count++] = frequent[index];
                entry.length += n;
            }
        }
    }
    bool encode(const Row &row, Packed &out) const {
        unsigned used = 0, pos = 0;
        uint32_t bits = 0;
        for (auto x : row) {
            auto c = codes[(x >> 7) & 255];
            bits |= c.bits << used;
            used += c.length;
            if (pos * 8 + used > exponent_bytes * 8)
                return false;
            while (used >= 8) {
                out[pos++] = uint8_t(bits);
                used -= 8;
                bits >>= 8;
            }
        }
        if (used)
            out[pos++] = uint8_t(bits);
        std::fill(out.begin() + pos, out.begin() + exponent_bytes, 0);
        for (int i = 0; i < words; ++i)
            out[exponent_bytes + i] = (row[i] & 127) | ((row[i] >> 8) & 128);
        // Reserved prefix for raw rows in a bounded side array.
        return out[0] != 255 || out[1] != 255;
    }
    void decode(const Packed &in, Row &row) const {
        // Input is trusted, generated in memory by encode. Lookahead into
        // the sign/fraction bytes is safe since symbols end within 48 bytes.
        uint8_t exp[words + 8];
        unsigned bit = 0, n = 0;
        while (n < words) {
            uint32_t bits;
            std::memcpy(&bits, in.data() + bit / 8, sizeof(bits));
            bits >>= bit % 8;
            const auto &e = table[bits & mask];
            if (e.count) {
                std::memcpy(exp + n, &e, sizeof(e));
                n += e.count;
                bit += e.length;
            } else {
                exp[n++] = uint8_t(bits >> width);
                bit += width + 8;
            }
        }
        for (int i = 0; i < words; ++i) {
            unsigned x = in[exponent_bytes + i];
            row[i] = ((x & 128) << 8) | (exp[i] << 7) | (x & 127);
        }
    }
};

struct Store {
    Codec codec;
    size_t count, limit, overflow = 0;
    std::unique_ptr<Packed[]> packed;
    std::unique_ptr<Row[]> raw;
    Store(size_t count, size_t limit)
        : count(count), limit(limit), packed(new Packed[count]), raw(new Row[limit]) {}
    size_t bytes() const { return count * sizeof(Packed) + overflow * sizeof(Row); }
    void insert(size_t i, const Row &r) {
        if (i >= count)
            throw std::out_of_range("Invalid compressed row");
        auto &p = packed[i];
        if (!codec.encode(r, p)) {
            if (overflow == limit)
                throw std::runtime_error("Compressed engrams exceed cache budget");
            uint32_t index = overflow++;
            raw[index] = r;
            p[0] = p[1] = 255;
            std::memcpy(p.data() + 2, &index, sizeof(index));
        }
    }
    void get(size_t i, Row &out) const {
        if (i >= count)
            throw std::out_of_range("Invalid compressed row");
        const auto &p = packed[i];
        if (p[0] == 255 && p[1] == 255) {
            uint32_t index;
            std::memcpy(&index, p.data() + 2, sizeof(index));
            if (index >= overflow)
                throw std::out_of_range("Invalid compressed row reference");
            out = raw[index];
        } else {
            codec.decode(p, out);
        }
    }
};

} // namespace cordite::engram_pack
