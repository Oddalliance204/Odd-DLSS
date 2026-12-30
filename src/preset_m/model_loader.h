#pragma once
// Model M tensor container + BPMMODEL v1 / WGCMODEL v1 loader + SHA-256 verification.
#include "fp8_cpu.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bpm {

// Self-contained FIPS 180-4 SHA-256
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
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (n >= 64) {
            compress(p);
            p += 64;
            n -= 64;
        }
        if (n > 0) {
            std::memcpy(buf_, p, n);
            buf_len_ = n;
        }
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
        Sha256 s;
        s.update(data, n);
        return s.finish();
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
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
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

struct Tensor {
    std::vector<int> shape;
    std::vector<float> f;
    std::vector<uint8_t> u;
    bool is_u8 = false;

    size_t numel() const {
        size_t n = 1;
        for (int d : shape) n *= size_t(d);
        return n;
    }
};

struct SwinStageDesc {
    const char* name;
    char kind; // 'e', 'b', 'd'
    int C;
    int heads;
    int mlp;
    int C_out; // valid if kind == 'e'
    int C_low; // valid if kind == 'd'
};

inline const std::vector<SwinStageDesc>& swin_stage_descs() {
    static const std::vector<SwinStageDesc> d = {
        {"enc1", 'e',  64, 2, 256,  96,   0},
        {"enc2", 'e',  96, 4, 384, 128,   0},
        {"b0",   'b', 128, 4, 512,   0,   0},
        {"b1",   'b', 128, 4, 512,   0,   0},
        {"b2",   'b', 128, 4, 512,   0,   0},
        {"b3",   'b', 128, 4, 512,   0,   0},
        {"b4",   'b', 128, 4, 512,   0,   0},
        {"b5",   'b', 128, 4, 512,   0,   0},
        {"dec2", 'd',  96, 4, 384,   0, 128},
        {"dec1", 'd',  64, 2, 256,   0,  96},
    };
    return d;
}

inline std::pair<int, int> window_offset_m(const std::string& stage, int parity) {
    bool shifted = (stage == "b1" || stage == "b3" || stage == "b5" || stage == "dec2" || stage == "dec1");
    if (shifted) return parity == 0 ? std::make_pair(0, 0) : std::make_pair(2, 0);
    return parity == 0 ? std::make_pair(2, 2) : std::make_pair(0, 2);
}

struct ModelM {
    std::map<std::string, std::map<std::string, Tensor>> stages;
    bool has_filter_taps = false;
    float filter_taps[5] = {};

    const Tensor& at(const std::string& stage, const std::string& name) const {
        return stages.at(stage).at(name);
    }
};

// Parse common stage/tensor index + payloads into ModelM.
inline bool parse_model_table(const std::vector<uint8_t>& buf, size_t fsize, size_t pos, size_t index_end,
                              uint32_t nstages, bool has_stage_digest, ModelM& out, std::string* err) {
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

    out = ModelM{};
    for (uint32_t s = 0; s < nstages; ++s) {
        uint16_t snlen = 0;
        if (!rd_u16(pos, snlen) || pos + snlen > index_end) {
            if (err) *err = "Corrupt stage header in model index";
            return false;
        }
        std::string sname(reinterpret_cast<const char*>(buf.data() + pos), snlen);
        pos += snlen;
        if (has_stage_digest) {
            if (pos + 32 > index_end) {
                if (err) *err = "Corrupt stage digest in model index";
                return false;
            }
            pos += 32;
        }
        uint32_t ntensors = 0;
        if (!rd_u32(pos, ntensors)) {
            if (err) *err = "Corrupt tensor count in model index";
            return false;
        }
        auto& smap = out.stages[sname];
        for (uint32_t t = 0; t < ntensors; ++t) {
            uint16_t tnlen = 0;
            if (!rd_u16(pos, tnlen) || pos + tnlen + 2 > index_end) {
                if (err) *err = "Corrupt tensor header in model index";
                return false;
            }
            std::string tname(reinterpret_cast<const char*>(buf.data() + pos), tnlen);
            pos += tnlen;
            uint8_t dtype = buf[pos++];
            uint8_t rank = buf[pos++];
            Tensor ten;
            ten.shape.resize(rank);
            for (int r = 0; r < rank; ++r) {
                uint32_t dim = 0;
                if (!rd_u32(pos, dim)) {
                    if (err) *err = "Corrupt tensor shape in model index";
                    return false;
                }
                ten.shape[r] = int(dim);
            }
            uint64_t data_off = 0, data_sz = 0;
            if (!rd_u64(pos, data_off) || !rd_u64(pos, data_sz)) {
                if (err) *err = "Corrupt tensor payload range in model index";
                return false;
            }
            if (data_off > fsize - 32 || data_sz > (fsize - 32) - data_off) {
                if (err) *err = "Tensor out of bounds: " + sname + "/" + tname;
                return false;
            }
            if (dtype == 0) {
                if (data_sz % 4 != 0) {
                    if (err) *err = "Invalid f32 byte size: " + sname + "/" + tname;
                    return false;
                }
                ten.is_u8 = false;
                ten.f.resize(size_t(data_sz / 4));
                std::memcpy(ten.f.data(), buf.data() + data_off, size_t(data_sz));
            } else if (dtype == 1) {
                ten.is_u8 = true;
                ten.u.resize(size_t(data_sz));
                std::memcpy(ten.u.data(), buf.data() + data_off, size_t(data_sz));
            } else {
                if (err) *err = "Unexpected dtype in preset M model: " + std::to_string(dtype);
                return false;
            }
            smap[tname] = std::move(ten);
        }
    }
    if (out.stages.count("filter") && out.stages["filter"].count("output_taps")) {
        const auto& taps = out.stages["filter"]["output_taps"].f;
        if (taps.size() == 5) {
            out.has_filter_taps = true;
            for (int i = 0; i < 5; ++i) out.filter_taps[i] = taps[i];
        }
    }
    return true;
}

// Load our native BPMMODEL v1 weight container (preset_m.bpm) with SHA-256 verification.
inline bool load_bpm_buf(const std::vector<uint8_t>& buf, ModelM& out, std::string* err = nullptr) {
    size_t fsize = buf.size();
    if (fsize < 24 + 32) {
        if (err) *err = "bpm file too small";
        return false;
    }
    if (std::memcmp(buf.data(), "BPMMODEL", 8) != 0) {
        if (err) *err = "Bad magic (expected BPMMODEL)";
        return false;
    }
    auto rd_u32 = [&](size_t p) { uint32_t v; std::memcpy(&v, buf.data() + p, 4); return v; };
    auto rd_u64 = [&](size_t p) { uint64_t v; std::memcpy(&v, buf.data() + p, 8); return v; };

    uint32_t version = rd_u32(8);
    uint32_t nstages = rd_u32(12);
    uint64_t index_size = rd_u64(16);
    if (version != 1) {
        if (err) *err = "Unsupported bpm container version: " + std::to_string(version);
        return false;
    }
    if (index_size > fsize - 32 - 24) {
        if (err) *err = "Corrupt bpm index size";
        return false;
    }
    auto digest = Sha256::hash(buf.data(), fsize - 32);
    if (std::memcmp(digest.data(), buf.data() + fsize - 32, 32) != 0) {
        if (err) *err = "bpm checksum mismatch (corrupt weights file)";
        return false;
    }
    return parse_model_table(buf, fsize, 24, 24 + size_t(index_size), nstages, false, out, err);
}

inline bool load_bpm(const std::string& path, ModelM& out, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open bpm file: " + path;
        return false;
    }
    size_t fsize = size_t(f.tellg());
    std::vector<uint8_t> buf(fsize);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(fsize));
    if (!f) {
        if (err) *err = "Failed reading bpm file";
        return false;
    }
    return load_bpm_buf(buf, out, err);
}

// Legacy WGCMODEL v1 loader (kept for backwards compatibility with existing .wgcm files).
inline bool load_wgcm_v1_buf(const std::vector<uint8_t>& buf, ModelM& out, std::string* err = nullptr) {
    size_t fsize = buf.size();
    if (fsize < 88 + 32) {
        if (err) *err = "wgcm file too small";
        return false;
    }
    if (std::memcmp(buf.data(), "WGCMODEL", 8) != 0) {
        if (err) *err = "Bad magic (expected WGCMODEL)";
        return false;
    }
    auto rd_u32 = [&](size_t p) { uint32_t v; std::memcpy(&v, buf.data() + p, 4); return v; };
    auto rd_u64 = [&](size_t p) { uint64_t v; std::memcpy(&v, buf.data() + p, 8); return v; };

    uint32_t version = rd_u32(8);
    uint32_t nstages = rd_u32(12);
    uint64_t index_size = rd_u64(80);
    if (version != 1) {
        if (err) *err = "Unsupported wgcm container version: " + std::to_string(version);
        return false;
    }
    if (index_size > fsize - 32 - 88) {
        if (err) *err = "Corrupt wgcm index size";
        return false;
    }
    return parse_model_table(buf, fsize, 88, 88 + size_t(index_size), nstages, true, out, err);
}

// Auto-detect BPMMODEL (.bpm) or legacy WGCMODEL (.wgcm) and load Preset M weights.
inline bool load_model(const std::string& path, ModelM& out, std::string* err = nullptr) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "Cannot open model file: " + path;
        return false;
    }
    size_t fsize = size_t(f.tellg());
    if (fsize < 56) {
        if (err) *err = "Model file too small: " + path;
        return false;
    }
    std::vector<uint8_t> buf(fsize);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(fsize));
    if (!f) {
        if (err) *err = "Failed reading model file: " + path;
        return false;
    }
    if (std::memcmp(buf.data(), "BPMMODEL", 8) == 0) {
        return load_bpm_buf(buf, out, err);
    }
    if (std::memcmp(buf.data(), "WGCMODEL", 8) == 0) {
        return load_wgcm_v1_buf(buf, out, err);
    }
    if (err) *err = "Unknown model format magic in: " + path;
    return false;
}

inline bool load_wgcm(const std::string& path, ModelM& out, std::string* err = nullptr) {
    return load_model(path, out, err);
}

// Generate deterministic synthetic Model M weights matching clean/reference random_params distributions.
inline ModelM make_synthetic_model(uint64_t seed = 42) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);

    auto make_fp8_mat = [&](std::vector<int> shape, double scale) {
        Tensor t;
        t.shape = shape;
        size_t n = t.numel();
        t.f.resize(n);
        for (size_t i = 0; i < n; ++i) t.f[i] = float(q8_round(nd(rng) * scale));
        return t;
    };
    auto make_f16_vec = [&](std::vector<int> shape, double scale) {
        Tensor t;
        t.shape = shape;
        size_t n = t.numel();
        t.f.resize(n);
        for (size_t i = 0; i < n; ++i) t.f[i] = float(f16_round(nd(rng) * scale));
        return t;
    };
    auto make_f32_scalar = [&](float v) {
        Tensor t; t.shape = {1}; t.f = {v}; return t;
    };

    ModelM m;
    // enc0
    {
        auto& s = m.stages["enc0"];
        s["W"] = make_fp8_mat({64, 80}, 0.08);
        s["b"] = make_f16_vec({64}, 0.5);
        Tensor T;
        T.shape = {8, 16, 16};
        T.is_u8 = true;
        T.u.resize(8 * 16 * 16);
        for (auto& v : T.u) v = uint8_t(rng() % 128);
        s["T"] = std::move(T);
        s["sigma1"] = make_f32_scalar(1.2f);
        s["sigma2"] = make_f32_scalar(0.8f);
    }
    // 10 Swin stages
    for (const auto& desc : swin_stage_descs()) {
        auto& s = m.stages[desc.name];
        int C = desc.C, H = desc.heads, M = desc.mlp, D = H * 32;
        Tensor g1, g2;
        g1.shape = {C}; g1.f.resize(C);
        g2.shape = {C}; g2.f.resize(C);
        for (int i = 0; i < C; ++i) {
            g1.f[i] = float(0.5 + ud(rng));
            g2.f[i] = float(0.5 + ud(rng));
        }
        s["gamma1"] = std::move(g1);
        s["gamma2"] = std::move(g2);
        s["Wqk"] = make_fp8_mat({H, 32, C}, 1.5 / std::sqrt(double(C)));
        s["Wv"]  = make_fp8_mat({H, 32, C}, 1.0 / std::sqrt(double(C)));
        Tensor B; B.shape = {H, 16, 16}; B.f.resize(H * 256);
        for (auto& v : B.f) v = float(nd(rng) * 1.5);
        s["B"]   = std::move(B);
        s["Wp"]  = make_fp8_mat({C, D}, 1.0 / std::sqrt(double(D)));
        s["bp"]  = make_f16_vec({C}, 0.1);
        s["W1"]  = make_fp8_mat({M, C}, 1.0 / std::sqrt(double(C)));
        s["b1"]  = make_f16_vec({M}, 0.1);
        s["W2"]  = make_fp8_mat({C, M}, 1.0 / std::sqrt(double(M)));
        s["b2"]  = make_f16_vec({C}, 0.1);
        if (desc.kind == 'e') {
            s["Wm"] = make_fp8_mat({desc.C_out, 4 * C}, 1.0 / std::sqrt(double(4 * C)));
            s["bm"] = make_f16_vec({desc.C_out}, 0.1);
        } else if (desc.kind == 'd') {
            s["We"] = make_fp8_mat({4 * C, desc.C_low}, 1.0 / std::sqrt(double(desc.C_low)));
            s["be"] = make_f16_vec({4 * C}, 0.1);
        }
    }
    // dec0
    {
        auto& s = m.stages["dec0"];
        s["W"] = make_fp8_mat({4, 17, 64}, 0.25);
        s["b"] = make_f16_vec({4, 17}, 0.5);
        s["S"] = make_f32_scalar(2.0f);
        s["T"] = make_f32_scalar(0.8f);
    }
    // post
    {
        auto& s = m.stages["post"];
        s["s"] = make_f32_scalar(0.5f);
    }
    return m;
}

} // namespace bpm
