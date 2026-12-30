#pragma once
// Blackwell SM 12.0 Preset K: Model K container loader (WGCMODEL v1 / BPKMODEL v1),
// SHA-256 verification, stage metadata, window offset schedule, and spec 43 filter-shape table.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace bpk {

// =============================================================================
// 1. Self-contained FIPS 180-4 SHA-256
// =============================================================================
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        len_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        len_ += uint64_t(n);
        if (buf_len_ > 0) {
            size_t take = std::min(64 - buf_len_, n);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) { compress(buf_); buf_len_ = 0; }
        }
        while (n >= 64) { compress(p); p += 64; n -= 64; }
        if (n > 0) { std::memcpy(buf_, p, n); buf_len_ = n; }
    }

    std::array<uint8_t, 32> finish() {
        uint8_t pad[72] = {};
        pad[0] = 0x80;
        size_t pad_len = (buf_len_ < 56) ? (56 - buf_len_) : (120 - buf_len_);
        uint64_t bit_len = len_ * 8;
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = uint8_t(bit_len >> (56 - 8 * i));
        update_raw(pad, pad_len);
        update_raw(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = uint8_t(h_[i] >> 24);
            out[i * 4 + 1] = uint8_t(h_[i] >> 16);
            out[i * 4 + 2] = uint8_t(h_[i] >> 8);
            out[i * 4 + 3] = uint8_t(h_[i]);
        }
        return out;
    }

    static std::array<uint8_t, 32> hash(const void* data, size_t n) {
        Sha256 s; s.update(data, n); return s.finish();
    }

private:
    uint32_t h_[8]{};
    uint64_t len_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;

    void update_raw(const uint8_t* p, size_t n) {
        while (n > 0) {
            size_t take = std::min(64 - buf_len_, n);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take; p += take; n -= take;
            if (buf_len_ == 64) { compress(buf_); buf_len_ = 0; }
        }
    }

    static uint32_t rotr(uint32_t x, uint32_t k) { return (x >> k) | (x << (32 - k)); }

    void compress(const uint8_t* blk) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4 + 0]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
};

// =============================================================================
// 2. Model K Stage Table & Geometry Helpers
// =============================================================================
struct KStageDesc {
    const char* name;
    char kind;     // 'e' encoder, 'm' middle, 'd' decoder
    int level;     // 0..5
    int C;         // channels
    int heads;     // attention heads (each width 32)
    bool fixed;    // true: fixed M[H,64,64], false: dynamic Q,K,B softmax
    int C_next;    // encoder merge out channels
    int C_prev;    // decoder expand in channels
    bool embed;    // e0: 16 -> 32 + ReLU
    bool head;     // d0: 32 -> 40
};

inline const std::array<KStageDesc, 11>& k_stage_descs() {
    static const std::array<KStageDesc, 11> d = {{
        {"e0", 'e', 0,  32, 2, true,   64,   0, true,  false},
        {"e1", 'e', 1,  64, 2, true,   64,   0, false, false},
        {"e2", 'e', 2,  64, 2, false,  96,   0, false, false},
        {"e3", 'e', 3,  96, 4, false, 128,   0, false, false},
        {"e4", 'e', 4, 128, 4, false, 160,   0, false, false},
        {"m",  'm', 5, 160, 8, false,   0,   0, false, false},
        {"d4", 'd', 4, 128, 4, false,   0, 160, false, false},
        {"d3", 'd', 3,  96, 4, false,   0, 128, false, false},
        {"d2", 'd', 2,  64, 2, false,   0,  96, false, false},
        {"d1", 'd', 1,  64, 2, false,   0,  64, false, false},
        {"d0", 'd', 0,  32, 2, true,    0,  64, false, true },
    }};
    return d;
}

inline int cdiv(int a, int b) { return (a + b - 1) / b; }
inline int ceil16(int n) { return ((n + 15) / 16) * 16; }

inline void k_base_size(int ow, int oh, int& wb, int& hb, float s = 0.5f) {
    auto one = [s](int n) {
        int scaled = int(std::ceil(double(s) * double(n) - 1e-9));
        return std::max(64 * cdiv(scaled, 64), 512) / 2;
    };
    wb = one(ow);
    hb = one(oh);
}

inline void k_level_size(int wb, int hb, int level, int& w, int& h) {
    w = cdiv(wb, 1 << level);
    h = cdiv(hb, 1 << level);
}

inline void k_stage_offsets(int frame_idx, const int table[8][2], int off[11][2]) {
    int m = ((frame_idx % 8) + 8) % 8;
    int oxm = table[m][0], oym = table[m][1];
    int o45x = ((2 * oxm - 4) % 8 + 8) % 8;
    int o45y = ((2 * oym - 4) % 8 + 8) % 8;
    const auto& descs = k_stage_descs();
    for (int i = 0; i < 11; ++i) {
        if (i == 5) { // m
            off[i][0] = oxm; off[i][1] = oym;
        } else if (i == 4 || i == 6) { // e4, d4
            off[i][0] = o45x; off[i][1] = o45y;
        } else {
            off[i][0] = 4; off[i][1] = 4;
        }
    }
}

// =============================================================================
// 3. Tensor & ModelK Container Loader (WGCMODEL v1 & BPKMODEL v1)
// =============================================================================
struct Tensor {
    std::vector<int> shape;
    std::vector<float> f;
    std::vector<int32_t> i32;
    uint8_t dtype = 0; // 0=f32, 1=u8, 2=i32

    size_t numel() const {
        size_t n = 1;
        for (int d : shape) n *= size_t(d);
        return n;
    }
};

struct ModelK {
    std::map<std::string, std::map<std::string, Tensor>> stages;
    int window_offsets[8][2] = {};

    const Tensor& at(const std::string& stage, const std::string& name) const {
        return stages.at(stage).at(name);
    }
};

inline bool parse_k_table(const std::vector<uint8_t>& buf, size_t fsize, size_t pos, size_t index_end,
                          uint32_t nstages, bool has_stage_digest, ModelK& out, std::string* err)
{
    auto rd_u16 = [&](size_t& p, uint16_t& v) -> bool {
        if (p + 2 > index_end) return false;
        std::memcpy(&v, buf.data() + p, 2); p += 2; return true;
    };
    auto rd_u32 = [&](size_t& p, uint32_t& v) -> bool {
        if (p + 4 > index_end) return false;
        std::memcpy(&v, buf.data() + p, 4); p += 4; return true;
    };
    auto rd_u64 = [&](size_t& p, uint64_t& v) -> bool {
        if (p + 8 > index_end) return false;
        std::memcpy(&v, buf.data() + p, 8); p += 8; return true;
    };

    out = ModelK{};
    for (uint32_t s = 0; s < nstages; ++s) {
        uint16_t snlen = 0;
        if (!rd_u16(pos, snlen) || pos + snlen > index_end) {
            if (err) *err = "Corrupt stage header in Model K index";
            return false;
        }
        std::string sname(reinterpret_cast<const char*>(buf.data() + pos), snlen);
        pos += snlen;
        if (has_stage_digest) {
            if (pos + 32 > index_end) { if (err) *err = "Corrupt stage digest"; return false; }
            pos += 32;
        }
        uint32_t ntensors = 0;
        if (!rd_u32(pos, ntensors)) { if (err) *err = "Corrupt tensor count"; return false; }
        auto& smap = out.stages[sname];
        for (uint32_t t = 0; t < ntensors; ++t) {
            uint16_t tnlen = 0;
            if (!rd_u16(pos, tnlen) || pos + tnlen + 2 > index_end) {
                if (err) *err = "Corrupt tensor header";
                return false;
            }
            std::string tname(reinterpret_cast<const char*>(buf.data() + pos), tnlen);
            pos += tnlen;
            uint8_t dtype = buf[pos++];
            uint8_t rank = buf[pos++];
            Tensor ten;
            ten.dtype = dtype;
            ten.shape.resize(rank);
            for (int r = 0; r < rank; ++r) {
                uint32_t dim = 0;
                if (!rd_u32(pos, dim)) { if (err) *err = "Corrupt tensor shape"; return false; }
                ten.shape[r] = int(dim);
            }
            uint64_t data_off = 0, data_sz = 0;
            if (!rd_u64(pos, data_off) || !rd_u64(pos, data_sz)) {
                if (err) *err = "Corrupt tensor payload range";
                return false;
            }
            if (data_off > fsize - 32 || data_sz > (fsize - 32) - data_off) {
                if (err) *err = "Tensor out of bounds: " + sname + "/" + tname;
                return false;
            }
            if (dtype == 0) {
                ten.f.resize(size_t(data_sz / 4));
                std::memcpy(ten.f.data(), buf.data() + data_off, size_t(data_sz));
            } else if (dtype == 2) {
                ten.i32.resize(size_t(data_sz / 4));
                std::memcpy(ten.i32.data(), buf.data() + data_off, size_t(data_sz));
            } else {
                if (err) *err = "Unexpected dtype in Model K: " + std::to_string(dtype);
                return false;
            }
            smap[tname] = std::move(ten);
        }
    }

    if (!out.stages.count("net") || !out.stages["net"].count("window_offsets")) {
        if (err) *err = "Missing net/window_offsets in Model K";
        return false;
    }
    const auto& wo = out.stages["net"]["window_offsets"];
    if (wo.i32.size() != 16) {
        if (err) *err = "net/window_offsets must have 16 int32 entries";
        return false;
    }
    for (int i = 0; i < 16; ++i) {
        int v = wo.i32[i];
        if (v < 0 || v > 7) { if (err) *err = "Invalid window_offsets value"; return false; }
        out.window_offsets[i / 2][i % 2] = v;
    }
    for (const auto& d : k_stage_descs()) {
        if (!out.stages.count(d.name)) {
            if (err) *err = std::string("Missing stage: ") + d.name;
            return false;
        }
    }
    return true;
}

inline bool load_model_k_buf(const std::vector<uint8_t>& buf, ModelK& out, std::string* err = nullptr) {
    size_t fsize = buf.size();
    if (fsize < 56) { if (err) *err = "Model K buffer too small"; return false; }

    auto digest = Sha256::hash(buf.data(), fsize - 32);
    if (std::memcmp(digest.data(), buf.data() + fsize - 32, 32) != 0) {
        if (err) *err = "Model K SHA-256 checksum mismatch";
        return false;
    }

    auto rd_u32 = [&](size_t p) { uint32_t v; std::memcpy(&v, buf.data() + p, 4); return v; };
    auto rd_u64 = [&](size_t p) { uint64_t v; std::memcpy(&v, buf.data() + p, 8); return v; };

    if (std::memcmp(buf.data(), "BPKMODEL", 8) == 0) {
        uint32_t ver = rd_u32(8), nstages = rd_u32(12);
        uint64_t isz = rd_u64(16);
        if (ver != 1 || isz > fsize - 32 - 24) { if (err) *err = "Bad BPKMODEL header"; return false; }
        return parse_k_table(buf, fsize, 24, 24 + size_t(isz), nstages, false, out, err);
    }
    if (std::memcmp(buf.data(), "WGCMODEL", 8) == 0) {
        if (fsize < 88 + 32) { if (err) *err = "WGCMODEL too small"; return false; }
        uint32_t ver = rd_u32(8), nstages = rd_u32(12);
        uint64_t isz = rd_u64(80);
        if (ver != 1 || isz > fsize - 32 - 88) { if (err) *err = "Bad WGCMODEL header"; return false; }
        return parse_k_table(buf, fsize, 88, 88 + size_t(isz), nstages, true, out, err);
    }
    if (err) *err = "Unknown magic in Model K buffer";
    return false;
}

inline bool load_model_k(const std::string& path, ModelK& out, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { if (err) *err = "Cannot open Model K file: " + path; return false; }
    size_t fsize = size_t(f.tellg());
    if (fsize < 56) { if (err) *err = "Model K file too small"; return false; }
    std::vector<uint8_t> buf(fsize);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(fsize));
    if (!f) { if (err) *err = "Failed reading Model K file"; return false; }
    return load_model_k_buf(buf, out, err);
}

inline bool save_model_k(const std::string& path, const ModelK& m, std::string* err = nullptr) {
    std::vector<uint8_t> table;
    std::vector<uint8_t> payload;
    auto push_u16 = [](std::vector<uint8_t>& v, uint16_t x) {
        size_t p = v.size(); v.resize(p + 2); std::memcpy(v.data() + p, &x, 2);
    };
    auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        size_t p = v.size(); v.resize(p + 4); std::memcpy(v.data() + p, &x, 4);
    };
    auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        size_t p = v.size(); v.resize(p + 8); std::memcpy(v.data() + p, &x, 8);
    };

    // Pass 1: measure table size to compute absolute payload offsets
    size_t table_sz = 0;
    for (const auto& [sname, tmap] : m.stages) {
        table_sz += 2 + sname.size() + 4;
        for (const auto& [tname, ten] : tmap) {
            table_sz += 2 + tname.size() + 1 + 1 + 4 * ten.shape.size() + 16;
        }
    }
    const size_t payload_base = 24 + table_sz;
    table.reserve(table_sz);
    for (const auto& [sname, tmap] : m.stages) {
        push_u16(table, uint16_t(sname.size()));
        table.insert(table.end(), sname.begin(), sname.end());
        push_u32(table, uint32_t(tmap.size()));
        for (const auto& [tname, ten] : tmap) {
            push_u16(table, uint16_t(tname.size()));
            table.insert(table.end(), tname.begin(), tname.end());
            table.push_back(ten.dtype);
            table.push_back(uint8_t(ten.shape.size()));
            for (int d : ten.shape) push_u32(table, uint32_t(d));
            uint64_t off = uint64_t(payload_base + payload.size());
            uint64_t sz = (ten.dtype == 0) ? uint64_t(ten.f.size() * 4) : uint64_t(ten.i32.size() * 4);
            push_u64(table, off);
            push_u64(table, sz);
            const uint8_t* src = (ten.dtype == 0) ? reinterpret_cast<const uint8_t*>(ten.f.data())
                                                  : reinterpret_cast<const uint8_t*>(ten.i32.data());
            payload.insert(payload.end(), src, src + sz);
        }
    }

    std::vector<uint8_t> file;
    file.reserve(24 + table.size() + payload.size() + 32);
    const char magic[8] = {'B','P','K','M','O','D','E','L'};
    file.insert(file.end(), magic, magic + 8);
    push_u32(file, 1u);
    push_u32(file, uint32_t(m.stages.size()));
    push_u64(file, uint64_t(table.size()));
    file.insert(file.end(), table.begin(), table.end());
    file.insert(file.end(), payload.begin(), payload.end());
    auto digest = Sha256::hash(file.data(), file.size());
    file.insert(file.end(), digest.begin(), digest.end());

    std::ofstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "Cannot write Model K file: " + path; return false; }
    f.write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
    return bool(f);
}

// =============================================================================
// 4. Spec 43 Section 7 Filter-Shape Table Generator ([8 levels][2048][8] FP16)
// =============================================================================
inline uint16_t f32_to_f16_trunc(float x) {
    uint32_t b; std::memcpy(&b, &x, 4);
    uint16_t sign = uint16_t((b >> 16) & 0x8000u);
    float a = std::fabs(x);
    if (std::isnan(x)) return uint16_t(sign | 0x7E00u);
    if (a > 65504.0f) return uint16_t(sign | 0x7C00u);
    if (a < 0x1p-14f) return uint16_t(sign | uint16_t(std::floor(a * 0x1p24f)));
    uint32_t e = (b >> 23) & 0xFFu;
    uint32_t m = b & 0x7FFFFFu;
    return uint16_t(sign | ((e - 112u) << 10) | (m >> 13));
}

inline uint16_t f32_to_f16_rn(float x) {
    if (std::isnan(x)) return 0x7E00u;
    uint32_t b; std::memcpy(&b, &x, 4);
    uint16_t sign = uint16_t((b >> 16) & 0x8000u);
    uint32_t absb = b & 0x7FFFFFFFu;
    if (absb >= 0x47800000u) return uint16_t(sign | 0x7C00u); // >= 65536
    if (absb >= 0x477FF000u) return uint16_t(sign | 0x7C00u); // >= 65520 ties to inf
    if (absb < 0x38800000u) {
        // subnormal
        float a = std::fabs(x);
        double scaled = double(a) * 16777216.0; // 2^24
        double fl = std::floor(scaled);
        double d = scaled - fl;
        uint32_t k = uint32_t(fl);
        if (d > 0.5 || (d == 0.5 && (k & 1u))) k++;
        return uint16_t(sign | uint16_t(k));
    }
    uint32_t exp = ((absb >> 23) - 112u);
    uint32_t man = absb & 0x7FFFFFu;
    uint32_t low = man & 0x1FFFu;
    uint32_t hi  = man >> 13;
    if (low > 0x1000u || (low == 0x1000u && (hi & 1u))) {
        hi++;
        if (hi == 0x400u) { hi = 0; exp++; }
    }
    return uint16_t(sign | (exp << 10) | hi);
}

inline int k_filter_level(int rw, int rh, int W, int H) {
    float rh_ = float(rh) * (1.0f / float(H));
    float rw_ = float(rw) * (1.0f / float(W));
    float prod = (0.5f * rh_) * (0.5f * rw_);
    float v = (7.0f * (std::sqrt(1.0f / prod) - 1.0f)) / 3.0f;
    if (std::isnan(v)) return 0;
    double t = double(v);
    double r = std::copysign(std::trunc(std::fabs(t) + 0.5), t);
    return r < 0.0 ? 0 : (r > 7.0 ? 7 : int(r));
}

inline void k_build_filter_table(int level, uint16_t* out, int theta = 1) {
    auto bits_f32 = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    auto vmax = [](float x, float y) { return x > y ? x : y; };
    const float Q = 8.0f * (1.0f + bits_f32(0x38D1B717u));
    const float phi = (3.0f * float(level)) / 8.0f + 1.0f;
    const float sqrt_half = std::sqrt(0.5f);
    const float kappa = -(1.0f / float(std::log(2.0)));
    auto value = [Q](int k) {
        float z = (float(k) - 8.0f) / Q;
        return z / (1.0f - std::fabs(z));
    };
    for (int idx = 0; idx < 2048; ++idx) {
        int flags = idx / 256;
        bool F0 = (flags & 1) != 0, F1 = (flags & 2) != 0, F2 = (flags & 4) != 0;
        float a = value((idx / 16) % 16), b = value(idx % 16);
        bool narrow = !F2 && F1;
        float hi = narrow ? 0.5f : 2.1f;
        float lo = narrow ? 0.1f : 0.17f;
        float s = std::fabs(b) + std::fabs(a);
        float omega = (s < 0.25f) ? (1.0f - 4.0f * std::fabs(b)) : (std::fabs(a) / s);
        float sigma_b = (b > 0.0f) ? 1.0f : -1.0f;
        float tau = (sqrt_half * sigma_b) * (1.0f - omega);
        if (!(a >= 0.0f)) tau = -tau;
        float gamma = std::sqrt(1.0f - tau * tau);
        float r2 = a * a + b * b;
        float M = (hi - lo) * (r2 / (r2 + 1.0f)) + lo;
        if (narrow && M > 0.4f) lo = 0.08f;
        if (theta == 0) { lo = vmax(0.2f, lo); M = vmax(lo, M); }
        if (F2) { lo = vmax(0.5f, lo); M = vmax(lo, M); }
        bool pos = a >= 0.0f;
        float P = pos ? (gamma / lo) : (gamma / M);
        float Qp = pos ? (tau / lo) : (tau / M);
        float Rr = pos ? (tau / M) : (tau / lo);
        float Mp = pos ? M : lo;
        float Sp = (-gamma) / Mp;
        float Bxy = (((Sp * Rr) + (Qp * P)) * 2.0f) * kappa;
        float u = pos ? gamma : -tau;
        float v = -(pos ? tau : gamma);
        bool O = std::fabs(u) > std::fabs(v);
        float shear, A, Cxx;
        if (O) {
            shear = v / u;
            A = kappa * (Sp * Sp + Qp * Qp);
            Cxx = (Rr * Rr + P * P) * kappa;
        } else {
            shear = u / v;
            A = kappa * (Rr * Rr + P * P);
            Cxx = (Sp * Sp + Qp * Qp) * kappa;
        }
        float w = r2 / (r2 + 1.0f);
        if (!F2 && F0) w = 0.0f;
        float k6 = w * phi;
        float K = (((phi - phi * phi) * w) + phi * phi) - k6;
        uint16_t* e = out + size_t(idx) * 8;
        e[0] = f32_to_f16_trunc(A);
        e[1] = f32_to_f16_trunc(Cxx);
        e[2] = f32_to_f16_trunc(Bxy);
        e[3] = f32_to_f16_trunc(shear);
        e[4] = O ? 1 : 0;
        e[5] = f32_to_f16_trunc(K);
        e[6] = f32_to_f16_trunc(k6);
        e[7] = 0;
    }
}

} // namespace bpk
