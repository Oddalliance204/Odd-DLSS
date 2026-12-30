// Standalone zero-dependency Preset K Weight Extractor for Blackwell Preset K.
// Extracts DLSS 4 Preset K weights from an NVIDIA nvngx_dlss.dll (DLSS 310.1+)
// into our native BPKMODEL v1 binary format (preset_k.bpk) with 12/12 SHA-256 verification.
//
// Usage:
//   bpk_extract.exe <path\to\nvngx_dlss.dll> [output.bpk] [--verify <ref.wgcm|ref.bpk>]

#include "k_extract_map.h"
#include "k_model_loader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Digest = std::array<uint8_t, 32>;

constexpr uint64_t kFnvOffsetBasis = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime       = 0x100000001b3ULL;

inline float bits_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

inline Digest hex_to_digest(const char* hex) {
    Digest d{};
    auto nyb = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        if (c >= 'a' && c <= 'f') return uint8_t(c - 'a' + 10);
        return uint8_t(c - 'A' + 10);
    };
    for (size_t i = 0; i < 32; ++i) {
        d[i] = uint8_t((nyb(hex[i * 2]) << 4) | nyb(hex[i * 2 + 1]));
    }
    return d;
}

inline Digest sha256_bytes(const uint8_t* p, size_t n) {
    return bpk::Sha256::hash(p, n);
}

inline Digest keyed_sha256_bytes(const Digest& key, const uint8_t* p, size_t n) {
    bpk::Sha256 s;
    s.update(key.data(), key.size());
    s.update(p, n);
    return s.finish();
}

// =============================================================================
// Exact IEEE-754 binary16 / binary32 / double-double exp / capped_softmax64
// =============================================================================
double round_half_even(double v) {
    const double f = std::floor(v);
    const double d = v - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    return (std::fmod(f, 2.0) == 0.0) ? f : f + 1.0;
}

int binade(double a) {
    int e;
    std::frexp(a, &e);
    return e - 1;
}

void round_to_format(double a, int frac_bits, int emin, double& k, int& unit_exp) {
    int e = (a < std::ldexp(1.0, emin)) ? emin : binade(a);
    unit_exp = e - frac_bits;
    k = round_half_even(std::ldexp(a, -unit_exp));
}

double half_value(uint16_t h) {
    const int sign = h >> 15;
    const int exp  = (h >> 10) & 0x1F;
    const int man  = h & 0x3FF;
    double v;
    if (exp == 0x1F) {
        v = man ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    } else if (exp == 0) {
        v = std::ldexp(static_cast<double>(man), -24);
    } else {
        v = std::ldexp(static_cast<double>(man + 1024), exp - 25);
    }
    return sign ? -v : v;
}

bool half_is_finite(uint16_t h) { return ((h >> 10) & 0x1F) != 0x1F; }

uint16_t rn16(double x) {
    if (std::isnan(x)) return 0x7E00;
    const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    const double a = std::fabs(x);
    if (a >= 65520.0) return sign | 0x7C00;
    if (a == 0.0) return sign;
    double k;
    int unit;
    round_to_format(a, 10, -14, k, unit);
    int biased = unit + 10 + 15;
    if (a < std::ldexp(1.0, -14)) {
        return sign | static_cast<uint16_t>(k);
    }
    if (k == 2048.0) {
        k = 1024.0;
        ++biased;
    }
    return sign | static_cast<uint16_t>((biased << 10) | (static_cast<int>(k) - 1024));
}

float rn32(double x) {
    if (std::isnan(x)) return std::numeric_limits<float>::quiet_NaN();
    const uint32_t sign = std::signbit(x) ? 0x80000000u : 0u;
    const double a = std::fabs(x);
    if (a >= std::ldexp(1.0, 128) - std::ldexp(1.0, 103)) return bits_to_f32(sign | 0x7F800000u);
    if (a == 0.0) return bits_to_f32(sign);
    double k;
    int unit;
    round_to_format(a, 23, -126, k, unit);
    if (a < std::ldexp(1.0, -126)) return bits_to_f32(sign | static_cast<uint32_t>(k));
    int biased = unit + 23 + 127;
    if (k == 16777216.0) {
        k = 8388608.0;
        ++biased;
    }
    return bits_to_f32(sign | (static_cast<uint32_t>(biased) << 23) | (static_cast<uint32_t>(k) - 8388608u));
}

float f16_scaled(double x, float mul, float div) {
    const float p = rn32(x * static_cast<double>(mul));
    const double h = half_value(rn16(p));
    return rn32(h / static_cast<double>(div));
}

struct DD { double hi, lo; };

inline DD two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

inline DD quick_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}

inline void dd_split(double a, double& hi, double& lo) {
    const double t = 134217729.0 * a;
    hi = t - (t - a);
    lo = a - hi;
}

inline DD two_prod(double a, double b) {
    const double p = a * b;
    double ah, al, bh, bl;
    dd_split(a, ah, al);
    dd_split(b, bh, bl);
    const double err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    return {p, err};
}

inline DD dd_add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    DD t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}

inline DD dd_mul(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}

inline DD dd_neg(DD a) { return {-a.hi, -a.lo}; }

inline DD dd_div_small_int(DD a, double n) {
    const double q1 = a.hi / n;
    DD r = dd_add(a, dd_neg(two_prod(q1, n)));
    const double q2 = r.hi / n;
    r = dd_add(r, dd_neg(two_prod(q2, n)));
    const double q3 = r.hi / n;
    return dd_add(quick_two_sum(q1, q2), DD{q3, 0.0});
}

float exp_rn32(double x) {
    static constexpr double LN2_HI = 0x1.62e42fefa39efp-1;
    static constexpr double LN2_LO = 0x1.abc9e3b39803fp-56;
    if (std::isnan(x)) return std::numeric_limits<float>::quiet_NaN();
    if (x > 100.0) return std::numeric_limits<float>::infinity();
    if (x < -110.0) return 0.0f;
    const double k = std::nearbyint(x / LN2_HI);
    DD kl = dd_add(two_prod(k, LN2_HI), two_prod(k, LN2_LO));
    DD r = dd_add(DD{x, 0.0}, dd_neg(kl));
    DD sum{1.0, 0.0}, term{1.0, 0.0};
    for (int n = 1; n <= 30; ++n) {
        term = dd_div_small_int(dd_mul(term, r), static_cast<double>(n));
        sum = dd_add(sum, term);
    }
    const int ki = static_cast<int>(k);
    const double hi = std::ldexp(sum.hi, ki);
    const double lo = std::ldexp(sum.lo, ki);
    const float f = rn32(hi);
    const double fd = static_cast<double>(f);
    if (fd != hi && lo != 0.0) {
        const float g = std::nextafter(f, hi > fd ? std::numeric_limits<float>::infinity() : 0.0f);
        const double mid = (fd + static_cast<double>(g)) * 0.5;
        if (mid == hi) {
            return (lo > 0.0) == (static_cast<double>(g) > fd) ? g : f;
        }
    }
    return f;
}

void capped_softmax64(const double* x, float cap, float div, float sub, float* y) {
    const double c = cap, dv = div, sb = sub;
    double e[64];
    double sum = 0.0;
    for (int s = 0; s < 64; ++s) {
        const double u = std::min(std::max(x[s], -c), c);
        double a = rn32(u * u);
        a = rn32(a / dv);
        a = rn32(1.0 - a);
        a = rn32(a * u);
        const double g = rn32(a - sb);
        e[s] = exp_rn32(g);
    }
    for (int s = 0; s < 64; ++s) sum = rn32(sum + e[s]);
    for (int s = 0; s < 64; ++s) {
        const double q = rn32(half_value(rn16(e[s])) / sum);
        y[s] = static_cast<float>(half_value(rn16(q)));
    }
}

// =============================================================================
// Base64 Decoder (RFC 4648 section 4)
// =============================================================================
inline int b64_value(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool decode_base64(const uint8_t* text, size_t n, std::vector<uint8_t>& out) {
    if (n % 4 != 0) return false;
    for (size_t i = 0; i < n; i += 4) {
        const bool last = (i + 4 == n);
        int pad = 0;
        if (last && text[i + 3] == '=') pad = (text[i + 2] == '=') ? 2 : 1;
        int v[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4 - pad; ++k) {
            v[k] = b64_value(text[i + k]);
            if (v[k] < 0) return false;
        }
        const uint32_t q = (uint32_t(v[0]) << 18) | (uint32_t(v[1]) << 12) |
                           (uint32_t(v[2]) << 6) | uint32_t(v[3]);
        out.push_back(uint8_t(q >> 16));
        if (pad < 2) out.push_back(uint8_t(q >> 8));
        if (pad < 1) out.push_back(uint8_t(q));
    }
    return true;
}

// =============================================================================
// Multi-threaded FNV-1a64 + SHA-256 Block Locator
// =============================================================================
inline uint64_t fnv1a64(const uint8_t* p, size_t n, uint64_t s0) {
    uint64_t h = s0;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
    return h;
}

inline void fnv8(const uint8_t* file, const uint64_t* offs, size_t len, uint64_t s0, uint64_t* out) {
    uint64_t h0 = s0, h1 = s0, h2 = s0, h3 = s0, h4 = s0, h5 = s0, h6 = s0, h7 = s0;
    const uint8_t *p0 = file + offs[0], *p1 = file + offs[1], *p2 = file + offs[2], *p3 = file + offs[3];
    const uint8_t *p4 = file + offs[4], *p5 = file + offs[5], *p6 = file + offs[6], *p7 = file + offs[7];
    for (size_t i = 0; i < len; ++i) {
        h0 = (h0 ^ p0[i]) * kFnvPrime; h1 = (h1 ^ p1[i]) * kFnvPrime;
        h2 = (h2 ^ p2[i]) * kFnvPrime; h3 = (h3 ^ p3[i]) * kFnvPrime;
        h4 = (h4 ^ p4[i]) * kFnvPrime; h5 = (h5 ^ p5[i]) * kFnvPrime;
        h6 = (h6 ^ p6[i]) * kFnvPrime; h7 = (h7 ^ p7[i]) * kFnvPrime;
    }
    out[0] = h0; out[1] = h1; out[2] = h2; out[3] = h3;
    out[4] = h4; out[5] = h5; out[6] = h6; out[7] = h7;
}

inline void fnv_low16(const uint8_t* file, uint64_t begin, size_t n, size_t len, uint16_t s0, uint16_t* out) {
    const uint16_t prime16 = uint16_t(kFnvPrime & 0xFFFFu);
    for (size_t j = 0; j < n; ++j) out[j] = s0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t* p = file + begin + i;
        for (size_t j = 0; j < n; ++j) {
            out[j] = uint16_t(unsigned(out[j] ^ p[j]) * prime16);
        }
    }
}

template <typename Fn>
std::vector<uint64_t> parallel_scan(uint64_t n, Fn fn) {
    const uint64_t chunk = uint64_t(1) << 20;
    const uint64_t chunks = (n + chunk - 1) / chunk;
    std::atomic<uint64_t> next{0};
    std::mutex mu;
    std::vector<uint64_t> all;
    unsigned threads = std::thread::hardware_concurrency();
    if (threads == 0) threads = 4;
    threads = std::min(threads, 64u);
    unsigned t = static_cast<unsigned>(std::min<uint64_t>(threads, std::max<uint64_t>(chunks, 1)));
    auto worker = [&]() {
        std::vector<uint64_t> local;
        for (;;) {
            uint64_t c = next.fetch_add(1);
            if (c >= chunks) break;
            fn(c * chunk, std::min(n, (c + 1) * chunk), local);
        }
        std::lock_guard<std::mutex> lk(mu);
        all.insert(all.end(), local.begin(), local.end());
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < t; ++i) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    std::sort(all.begin(), all.end());
    return all;
}

bool locate_block(const uint8_t* file, uint64_t size, size_t len, uint64_t fnv,
                  const Digest& sha, bool keyed, const Digest* key, std::vector<uint8_t>& out,
                  uint64_t* out_off = nullptr) {
    if (len > size) return false;
    uint64_t last = size - len;
    size_t hlen = std::min<size_t>(64, len);
    uint64_t s0 = kFnvOffsetBasis;
    if (keyed && key) s0 ^= read_u64_le(key->data());

    auto verify = [&](const std::vector<uint64_t>& hits) -> bool {
        for (uint64_t o : hits) {
            Digest d = (keyed && key) ? keyed_sha256_bytes(*key, file + o, len)
                                      : sha256_bytes(file + o, len);
            if (d == sha) {
                out.assign(file + o, file + o + len);
                if (out_off) *out_off = o;
                return true;
            }
        }
        return false;
    };

    auto scan16 = [&](uint64_t begin, uint64_t end, std::vector<uint64_t>& hits) {
        uint64_t offs[8], h[8];
        int n = 0;
        for (uint64_t o = (begin + 15) & ~uint64_t(15); o < end; o += 16) {
            offs[n++] = o;
            if (n == 8) {
                fnv8(file, offs, hlen, s0, h);
                for (int i = 0; i < 8; ++i) if (h[i] == fnv) hits.push_back(offs[i]);
                n = 0;
            }
        }
        for (int i = 0; i < n; ++i) if (fnv1a64(file + offs[i], hlen, s0) == fnv) hits.push_back(offs[i]);
    };
    if (verify(parallel_scan(last + 1, scan16))) return true;

    auto scan_rest = [&](uint64_t begin, uint64_t end, std::vector<uint64_t>& hits) {
        constexpr size_t blk = 4096;
        uint16_t low[blk];
        uint16_t s0_16 = uint16_t(s0), t16 = uint16_t(fnv);
        for (uint64_t b = begin; b < end; b += blk) {
            size_t n = size_t(std::min<uint64_t>(blk, end - b));
            fnv_low16(file, b, n, hlen, s0_16, low);
            for (size_t j = 0; j < n; ++j) {
                uint64_t o = b + j;
                if (low[j] == t16 && (o & 15) != 0 && fnv1a64(file + o, hlen, s0) == fnv) hits.push_back(o);
            }
        }
    };
    auto hits = parallel_scan(last + 1, scan_rest);
    std::vector<uint64_t> even, odd;
    for (uint64_t o : hits) ((o & 1) ? odd : even).push_back(o);
    if (verify(even)) return true;
    return verify(odd);
}

// =============================================================================
// BPKMODEL v1 Writer & Reference Verifier
// =============================================================================
struct StageOut {
    std::string name;
    struct TensorOut {
        std::string name;
        uint8_t dtype; // 0 = f32, 2 = i32
        std::vector<int> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<TensorOut> tensors;
};

static void append_u16(std::vector<uint8_t>& b, uint16_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 2);
}
static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}

bool write_bpk_file(const std::string& path, const std::vector<StageOut>& stages) {
    size_t idx_sz = 0;
    for (const auto& s : stages) {
        idx_sz += 2 + s.name.size() + 4;
        for (const auto& t : s.tensors) {
            idx_sz += 2 + t.name.size() + 2 + 4 * t.shape.size() + 16;
        }
    }
    auto align16 = [](size_t v) { return (v + 15u) & ~size_t(15u); };
    size_t data_cur = align16(24 + idx_sz);

    std::vector<uint8_t> out;
    out.reserve(data_cur + 7200000);
    out.insert(out.end(), {'B', 'P', 'K', 'M', 'O', 'D', 'E', 'L'});
    append_u32(out, 1);
    append_u32(out, uint32_t(stages.size()));
    append_u64(out, uint64_t(idx_sz));

    std::vector<uint64_t> offsets;
    for (const auto& s : stages) {
        append_u16(out, uint16_t(s.name.size()));
        out.insert(out.end(), s.name.begin(), s.name.end());
        append_u32(out, uint32_t(s.tensors.size()));
        for (const auto& t : s.tensors) {
            size_t payload_sz = t.bytes.size();
            uint64_t off = uint64_t(data_cur);
            offsets.push_back(off);
            data_cur = align16(data_cur + payload_sz);

            append_u16(out, uint16_t(t.name.size()));
            out.insert(out.end(), t.name.begin(), t.name.end());
            out.push_back(t.dtype);
            out.push_back(uint8_t(t.shape.size()));
            for (int d : t.shape) append_u32(out, uint32_t(d));
            append_u64(out, off);
            append_u64(out, uint64_t(payload_sz));
        }
    }

    size_t oi = 0;
    for (const auto& s : stages) {
        for (const auto& t : s.tensors) {
            while (out.size() < offsets[oi]) out.push_back(0);
            out.insert(out.end(), t.bytes.begin(), t.bytes.end());
            ++oi;
        }
    }
    while (out.size() < data_cur) out.push_back(0);
    Digest foot = sha256_bytes(out.data(), out.size());
    out.insert(out.end(), foot.begin(), foot.end());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    return bool(f);
}

bool verify_against_ref(const std::string& bpk_path, const std::string& ref_path) {
    bpk::ModelK a, b;
    std::string err;
    if (!bpk::load_model_k(bpk_path, a, &err)) {
        printf("ERROR loading generated %s: %s\n", bpk_path.c_str(), err.c_str());
        return false;
    }
    if (!bpk::load_model_k(ref_path, b, &err)) {
        printf("ERROR loading reference %s: %s\n", ref_path.c_str(), err.c_str());
        return false;
    }
    if (a.stages.size() != b.stages.size()) {
        printf("MISMATCH stage count: got %zu vs ref %zu\n", a.stages.size(), b.stages.size());
        return false;
    }
    size_t n_tensors = 0, byte_diffs = 0;
    for (const auto& [sname, smap] : a.stages) {
        if (!b.stages.count(sname)) {
            printf("MISMATCH missing stage in ref: %s\n", sname.c_str());
            return false;
        }
        const auto& rmap = b.stages.at(sname);
        if (smap.size() != rmap.size()) {
            printf("MISMATCH tensor count in %s: got %zu vs ref %zu\n", sname.c_str(), smap.size(), rmap.size());
            return false;
        }
        for (const auto& [tname, ten] : smap) {
            if (!rmap.count(tname)) {
                printf("MISMATCH missing tensor: %s/%s\n", sname.c_str(), tname.c_str());
                return false;
            }
            const auto& rten = rmap.at(tname);
            if (ten.dtype != rten.dtype || ten.shape != rten.shape) {
                printf("MISMATCH dtype/shape: %s/%s\n", sname.c_str(), tname.c_str());
                return false;
            }
            size_t tdiffs = 0;
            if (ten.dtype == 2) {
                for (size_t i = 0; i < ten.i32.size(); ++i) if (ten.i32[i] != rten.i32[i]) tdiffs += 4;
            } else {
                for (size_t i = 0; i < ten.f.size(); ++i) {
                    if (f32_to_bits(ten.f[i]) != f32_to_bits(rten.f[i])) tdiffs += 4;
                }
            }
            if (tdiffs > 0) {
                printf("MISMATCH bytes in %s/%s: %zu bytes differ\n", sname.c_str(), tname.c_str(), tdiffs);
                byte_diffs += tdiffs;
            }
            ++n_tensors;
        }
    }
    printf("Verify vs %s: %zu stages, %zu tensors, %zu byte diffs (%s)\n",
           ref_path.c_str(), a.stages.size(), n_tensors, byte_diffs,
           byte_diffs == 0 ? "BIT-EXACT MATCH" : "FAILED");
    return byte_diffs == 0;
}

} // namespace

namespace bpk {

bool extract_preset_k_from_dll(const std::string& dll_path, const std::string& out_path, std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
#ifndef BPK_EXTRACT_LIB
        printf("ERROR: %s\n", msg.c_str());
#endif
        return false;
    };

    std::ifstream f(dll_path, std::ios::binary | std::ios::ate);
    if (!f) return fail("Cannot open " + dll_path);
    uint64_t fsize = uint64_t(f.tellg());
    if (fsize < bpk_map::kSourceTLength) return fail("File too small: " + dll_path);
    std::vector<uint8_t> dll(static_cast<size_t>(fsize));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(dll.data()), std::streamsize(fsize));
    if (!f) return fail("Failed reading " + dll_path);

#ifndef BPK_EXTRACT_LIB
    printf("Scanning %s (%.2f MB) for DLSS 4 Preset K parameters...\n",
           dll_path.c_str(), double(fsize) / (1024.0 * 1024.0));
#endif

    // 1. Locate Source T (Base64 parameter text block)
    std::vector<uint8_t> srcT, srcO;
    uint64_t offT = 0, offO = 0;
    if (!locate_block(dll.data(), fsize, bpk_map::kSourceTLength, bpk_map::kSourceTFnv,
                      hex_to_digest(bpk_map::kSourceTSha), false, nullptr, srcT, &offT)) {
        return fail("Preset K parameter block (T) not found (requires DLSS 310.1+)");
    }
#ifndef BPK_EXTRACT_LIB
    printf("  [OK] T block found at 0x%llX (%u bytes)\n", (unsigned long long)offT, bpk_map::kSourceTLength);
#endif

    // 2. Derive keyed-hash verification key from T
    Digest key{};
    {
        bpk::Sha256 s;
        s.update(bpk_map::kKeyLabel, std::strlen(bpk_map::kKeyLabel));
        s.update(srcT.data(), srcT.size());
        key = s.finish();
    }

    // 3. Locate keyed Source O (64-byte window offset table)
    if (!locate_block(dll.data(), fsize, bpk_map::kSourceOLength, bpk_map::kSourceOFnv,
                      hex_to_digest(bpk_map::kSourceOSha), true, &key, srcO, &offO)) {
        return fail("Preset K window offset table (O) not found");
    }
#ifndef BPK_EXTRACT_LIB
    printf("  [OK] O table found at 0x%llX (%u bytes)\n", (unsigned long long)offO, bpk_map::kSourceOLength);
#endif

    // 4. Decode Base64 segments of T into flat f16le array W
    std::vector<uint8_t> srcW;
    srcW.reserve(3250000);
    for (int i = 0; i < bpk_map::kNumSegments; ++i) {
        const auto& seg = bpk_map::kSegments[i];
        if (size_t(seg.offset) + size_t(seg.length) > srcT.size() ||
            !decode_base64(srcT.data() + seg.offset, seg.length, srcW)) {
            return fail("Invalid Base64 in segment");
        }
    }
    if (srcW.size() % 2 != 0) return fail("Decoded W byte count is odd");
    const int64_t nW = int64_t(srcW.size() / 2);
    const int64_t nO = int64_t(srcO.size() / 4);
#ifndef BPK_EXTRACT_LIB
    printf("  [OK] Decoded %d Base64 segments -> %lld FP16 weights\n", bpk_map::kNumSegments, (long long)nW);
#endif

    // 5. Decode all 12 stages and verify every stage's keyed SHA-256 digest
    std::vector<StageOut> stages;
    stages.reserve(bpk_map::kNumStages);
    int verified_stages = 0;

    for (int si = 0; si < bpk_map::kNumStages; ++si) {
        const auto& sd = bpk_map::kStages[si];
        StageOut so;
        so.name = sd.name;
        bpk::Sha256 st_hash;
        st_hash.update(key.data(), key.size());

        for (int ti = 0; ti < sd.tensor_count; ++ti) {
            const auto& td = bpk_map::kTensors[sd.tensor_offset + ti];
            StageOut::TensorOut to;
            to.name = td.name;
            to.dtype = td.dtype;
            uint64_t count = 1;
            for (int r = 0; r < td.rank; ++r) {
                to.shape.push_back(td.shape[r]);
                count *= uint64_t(td.shape[r]);
            }
            to.bytes.reserve(size_t(count * 4));

            int64_t idx[5] = {0, 0, 0, 0, 0};
            double group[64];
            const float p0f = bits_to_f32(td.p0);
            const float p1f = bits_to_f32(td.p1);
            const float p2f = bits_to_f32(td.p2);

            for (uint64_t k = 0; k < count; ++k) {
                int64_t e = td.base;
                for (int r = 0; r < td.rank; ++r) e += idx[r] * td.stride[r];

                if (td.src == 1) {
                    if (e < 0 || e >= nO) return fail("O index out of range");
                    uint32_t v = read_u32_le(srcO.data() + size_t(e) * 4);
                    append_u32(to.bytes, v);
                } else {
                    if (e < 0 || e >= nW) return fail("W index out of range");
                    uint16_t h = read_u16_le(srcW.data() + size_t(e) * 2);
                    if (!half_is_finite(h)) return fail("Non-finite FP16 in Preset K weights");
                    double xv = half_value(h);
                    if (td.op == 0) {
                        append_u32(to.bytes, f32_to_bits(static_cast<float>(xv)));
                    } else if (td.op == 1) {
                        float y = f16_scaled(xv, p0f, p1f);
                        if (!std::isfinite(y)) return fail("Non-finite f16_scaled");
                        append_u32(to.bytes, f32_to_bits(y));
                    } else if (td.op == 3) {
                        group[k % 64] = xv;
                        if (k % 64 == 63) {
                            float y[64];
                            capped_softmax64(group, p0f, p1f, p2f, y);
                            for (int g = 0; g < 64; ++g) {
                                if (!std::isfinite(y[g])) return fail("Non-finite capped_softmax");
                                append_u32(to.bytes, f32_to_bits(y[g]));
                            }
                        }
                    } else {
                        return fail("Unsupported op in Preset K map");
                    }
                }

                for (int r = td.rank; r-- > 0;) {
                    if (++idx[r] < td.shape[r]) break;
                    idx[r] = 0;
                }
            }

            st_hash.update(to.bytes.data(), to.bytes.size());
            so.tensors.push_back(std::move(to));
        }

        Digest got = st_hash.finish();
        Digest want = hex_to_digest(sd.digest);
        if (got != want) return fail(std::string("Stage ") + sd.name + " SHA-256 mismatch");
        ++verified_stages;
        stages.push_back(std::move(so));
    }
#ifndef BPK_EXTRACT_LIB
    printf("  [OK] Verified %d/%d stage SHA-256 digests (%d tensors)\n",
           verified_stages, bpk_map::kNumStages, bpk_map::kNumTensors);
#endif

    // 6. Atomic write of BPKMODEL v1 file
    std::error_code ec;
    auto parent = std::filesystem::path(out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::string tmp_path = out_path + ".tmp";
    if (!write_bpk_file(tmp_path, stages)) {
        std::filesystem::remove(tmp_path, ec);
        return fail("Failed writing " + tmp_path);
    }
    std::filesystem::remove(out_path, ec);
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return fail("Failed renaming temp file to " + out_path);
    }
#ifndef BPK_EXTRACT_LIB
    printf("Wrote %s (%zu stages)\n", out_path.c_str(), stages.size());
#endif
    return true;
}

} // namespace bpk

#ifndef BPK_EXTRACT_LIB
int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: bpk_extract.exe <nvngx_dlss.dll> [output.bpk] [--verify <ref.wgcm|ref.bpk>]\n");
        return 1;
    }

    std::string dll_path = argv[1];
    std::string out_path;
    std::string verify_path;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            verify_path = argv[++i];
        } else if (out_path.empty()) {
            out_path = argv[i];
        }
    }
    if (out_path.empty()) {
        std::filesystem::path ep(argv[0]);
        out_path = (ep.has_parent_path() ? (ep.parent_path() / "preset_k.bpk") : std::filesystem::path("preset_k.bpk")).string();
    } else {
        std::error_code ec;
        if (std::filesystem::is_directory(out_path, ec)) {
            out_path = (std::filesystem::path(out_path) / "preset_k.bpk").string();
        }
    }

    std::string err;
    if (!bpk::extract_preset_k_from_dll(dll_path, out_path, &err)) return 1;
    if (!verify_path.empty()) {
        if (!verify_against_ref(out_path, verify_path)) return 2;
    }
    return 0;
}
#endif
