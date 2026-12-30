#pragma once
// Exact CPU FP8 (E4M3FN) and IEEE FP16 conversion helpers matching wronggpu/clean/reference/fp8.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace bpm {

inline uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return uint16_t(sign | 0x7E00u | (mant >> 13) | 1u); // NaN
        return uint16_t(sign | 0x7C00u); // Inf
    }
    int unbiased = int(exp) - 127;
    if (unbiased > 15) return uint16_t(sign | 0x7C00u); // Overflow -> Inf
    if (unbiased < -24) return uint16_t(sign);          // Underflow -> 0
    if (unbiased < -14) {
        // Subnormal FP16
        int shift = -14 - unbiased; // 1..10
        uint32_t m = mant | 0x800000u;
        uint32_t shifted = m >> (13 + shift);
        uint32_t rem_mask = (1u << (13 + shift)) - 1u;
        uint32_t rem = m & rem_mask;
        uint32_t half = 1u << (12 + shift);
        if (rem > half || (rem == half && (shifted & 1u))) shifted++;
        return uint16_t(sign | shifted);
    }
    uint32_t he = uint32_t(unbiased + 15);
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) {
            hm = 0;
            he++;
            if (he >= 31u) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (he << 10) | hm);
}

inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= 0x3FFu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline double f16_round(double v) {
    return double(f16_bits_to_f32(f32_to_f16_bits(float(v))));
}

inline float f16_round_f32(float v) {
    return f16_bits_to_f32(f32_to_f16_bits(v));
}

// E4M3FN decode table (exact, matches fp8.py)
inline const std::array<double, 256>& e4m3_decode_table() {
    static const std::array<double, 256> tbl = [] {
        std::array<double, 256> t{};
        for (int c = 0; c < 256; ++c) {
            double s = (c & 0x80) ? -1.0 : 1.0;
            int e = (c >> 3) & 0xF;
            int m = c & 0x7;
            if (e == 0xF && m == 0x7) {
                t[c] = std::nan("");
            } else if (e == 0) {
                t[c] = s * double(m) * std::ldexp(1.0, -9);
            } else {
                t[c] = s * (1.0 + double(m) / 8.0) * std::ldexp(1.0, e - 7);
            }
        }
        return t;
    }();
    return tbl;
}

inline double e4m3_decode(uint8_t c) { return e4m3_decode_table()[c]; }

// Round double -> E4M3FN code (nearest-even, saturating at +-448, matches fp8.py)
inline uint8_t e4m3_encode(double x) {
    uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    if (std::isnan(x)) return uint8_t(sign | 0x7Fu);
    double a = std::fabs(x);
    if (a >= 448.0) return uint8_t(sign | 0x7Eu);
    if (a == 0.0) return sign;
    int e = 0;
    std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1) -> floor(log2 a) = e - 1
    int exp = std::max(e - 1, -6);
    double spacing = std::ldexp(1.0, exp - 3);
    // IEEE round-half-to-even of a / spacing
    double q = a / spacing;
    double rq = std::nearbyint(q); // relies on default FE_TONEAREST; fallback explicitly below
    // Explicit round-to-nearest-even to be independent of FP env:
    double fl = std::floor(q);
    double frac = q - fl;
    if (frac > 0.5) rq = fl + 1.0;
    else if (frac < 0.5) rq = fl;
    else rq = (std::fmod(fl, 2.0) == 0.0) ? fl : fl + 1.0;
    double r = std::min(rq * spacing, 448.0);
    // Binary search in positive codes [0..0x7E]
    const auto& tbl = e4m3_decode_table();
    int lo = 0, hi = 0x7E;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tbl[mid] < r) lo = mid + 1;
        else hi = mid;
    }
    return uint8_t(sign | uint8_t(lo));
}

inline double q8_round(double x) {
    return e4m3_decode(e4m3_encode(x));
}

} // namespace bpm
