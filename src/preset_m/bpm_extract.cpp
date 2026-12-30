// Standalone zero-dependency Preset M Weight Extractor for Blackwell Preset M.
// Extracts Preset M weights from an NVIDIA nvngx_dlss.dll (DLSS 310.5+) into our
// native BPMMODEL v1 binary format (preset_m.bpm).
//
// Usage:
//   bpm_extract.exe <path\to\nvngx_dlss.dll> [output.bpm] [--verify <ref.wgcm|ref.bpm>]

#include "fp8_cpu.h"
#include "model_loader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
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

inline uint32_t read_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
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
    return bpm::Sha256::hash(p, n);
}

inline Digest keyed_sha256_bytes(const Digest& key, const uint8_t* p, size_t n) {
    bpm::Sha256 s;
    s.update(key.data(), key.size());
    s.update(p, n);
    return s.finish();
}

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
        h0 = (h0 ^ p0[i]) * kFnvPrime;
        h1 = (h1 ^ p1[i]) * kFnvPrime;
        h2 = (h2 ^ p2[i]) * kFnvPrime;
        h3 = (h3 ^ p3[i]) * kFnvPrime;
        h4 = (h4 ^ p4[i]) * kFnvPrime;
        h5 = (h5 ^ p5[i]) * kFnvPrime;
        h6 = (h6 ^ p6[i]) * kFnvPrime;
        h7 = (h7 ^ p7[i]) * kFnvPrime;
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

bool locate_pair(const uint8_t* file, uint64_t size, uint64_t gap, uint64_t fnv,
                 const Digest& sha, const Digest& key, std::vector<uint8_t>& out,
                 uint64_t* out_off = nullptr) {
    if (gap + 4 > size) return false;
    uint64_t count = size - gap - 4 + 1;
    uint64_t s0 = kFnvOffsetBasis ^ read_u64_le(key.data());
    auto scan = [&](uint64_t begin, uint64_t end, std::vector<uint64_t>& hits) {
        uint8_t cand[8];
        for (uint64_t o = begin; o < end; ++o) {
            std::memcpy(cand, file + o, 4);
            std::memcpy(cand + 4, file + o + gap, 4);
            if (fnv1a64(cand, 8, s0) == fnv) hits.push_back(o);
        }
    };
    auto hits = parallel_scan(count, scan);
    for (uint64_t o : hits) {
        uint8_t cand[8];
        std::memcpy(cand, file + o, 4);
        std::memcpy(cand + 4, file + o + gap, 4);
        if (keyed_sha256_bytes(key, cand, 8) == sha) {
            out.assign(cand, cand + 8);
            if (out_off) *out_off = o;
            return true;
        }
    }
    return false;
}

bool lz4_block_decompress(const uint8_t* in, size_t n, size_t expected_len, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve(expected_len);
    size_t pos = 0;
    auto read_ext = [&](size_t& val) -> bool {
        for (;;) {
            if (pos >= n) return false;
            uint8_t b = in[pos++];
            val += b;
            if (val > expected_len) return false;
            if (b != 255) return true;
        }
    };
    while (pos < n) {
        uint8_t tok = in[pos++];
        size_t lit = tok >> 4, match = tok & 15;
        if (lit == 15 && !read_ext(lit)) return false;
        if (lit > n - pos || lit > expected_len - out.size()) return false;
        out.insert(out.end(), in + pos, in + pos + lit);
        pos += lit;
        if (pos == n) break;
        if (n - pos < 2) return false;
        size_t dist = size_t(in[pos]) | (size_t(in[pos + 1]) << 8);
        pos += 2;
        if (dist == 0 || dist > out.size()) return false;
        if (match == 15 && !read_ext(match)) return false;
        match += 4;
        if (match > expected_len - out.size()) return false;
        for (size_t i = 0; i < match; ++i) out.push_back(out[out.size() - dist]);
    }
    return out.size() == expected_len;
}

// Element conversion helpers
inline float decode_fp8_from_f16(uint16_t h) {
    float fv = bpm::f16_bits_to_f32(h);
    float y = float(bpm::q8_round(double(fv)));
    return (y == 0.0f) ? 0.0f : y; // canonical +0.0f
}

inline float decode_f16_scaled(uint16_t h, uint32_t mul_bits, uint32_t div_bits) {
    float x = bpm::f16_bits_to_f32(h);
    float p = x * bits_to_f32(mul_bits);
    float r16 = bpm::f16_round_f32(p);
    return r16 / bits_to_f32(div_bits);
}

inline float decode_exp(uint16_t h, bool has_max, uint32_t max_bits) {
    float y = float(std::exp(double(bpm::f16_bits_to_f32(h))));
    if (has_max) {
        float m = bits_to_f32(max_bits);
        if (y > m) y = m;
    }
    return y;
}

struct StageSpec {
    std::string name;
    struct TensorEntry {
        std::string name;
        uint8_t dtype; // 0 = f32, 1 = u8
        std::vector<int> shape;
        std::vector<float> f;
        std::vector<uint8_t> u;
    };
    std::vector<TensorEntry> tensors;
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

bool write_bpm_file(const std::string& path, const std::vector<StageSpec>& stages) {
    // Compute index size first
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
    out.reserve(data_cur + 6400000);
    // Header (24 bytes)
    out.insert(out.end(), {'B', 'P', 'M', 'M', 'O', 'D', 'E', 'L'});
    append_u32(out, 1);
    append_u32(out, uint32_t(stages.size()));
    append_u64(out, uint64_t(idx_sz));

    // Index
    std::vector<uint64_t> offsets;
    for (const auto& s : stages) {
        append_u16(out, uint16_t(s.name.size()));
        out.insert(out.end(), s.name.begin(), s.name.end());
        append_u32(out, uint32_t(s.tensors.size()));
        for (const auto& t : s.tensors) {
            size_t payload_sz = (t.dtype == 0) ? (t.f.size() * 4) : t.u.size();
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
    // Payloads
    size_t oi = 0;
    for (const auto& s : stages) {
        for (const auto& t : s.tensors) {
            while (out.size() < offsets[oi]) out.push_back(0);
            if (t.dtype == 0) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(t.f.data());
                out.insert(out.end(), p, p + t.f.size() * 4);
            } else {
                out.insert(out.end(), t.u.begin(), t.u.end());
            }
            ++oi;
        }
    }
    while (out.size() < data_cur) out.push_back(0);
    // SHA-256 footer
    Digest foot = sha256_bytes(out.data(), out.size());
    out.insert(out.end(), foot.begin(), foot.end());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    return bool(f);
}

bool verify_against_ref(const std::string& bpm_path, const std::string& ref_path) {
    bpm::ModelM a, b;
    std::string err;
    if (!bpm::load_model(bpm_path, a, &err)) {
        printf("ERROR loading generated %s: %s\n", bpm_path.c_str(), err.c_str());
        return false;
    }
    if (!bpm::load_model(ref_path, b, &err)) {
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
            if (ten.is_u8 != rten.is_u8 || ten.shape != rten.shape) {
                printf("MISMATCH dtype/shape: %s/%s\n", sname.c_str(), tname.c_str());
                return false;
            }
            size_t tdiffs = 0;
            if (ten.is_u8) {
                for (size_t i = 0; i < ten.u.size(); ++i) if (ten.u[i] != rten.u[i]) ++tdiffs;
            } else {
                for (size_t i = 0; i < ten.f.size(); ++i) {
                    uint32_t ua, ub;
                    std::memcpy(&ua, &ten.f[i], 4);
                    std::memcpy(&ub, &rten.f[i], 4);
                    if (ua != ub) tdiffs += 4;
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

namespace bpm {

bool extract_preset_m_from_dll(const std::string& dll_path, const std::string& out_path, std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
#ifndef BPM_EXTRACT_LIB
        printf("ERROR: %s\n", msg.c_str());
#endif
        return false;
    };

    std::ifstream f(dll_path, std::ios::binary | std::ios::ate);
    if (!f) return fail("Cannot open " + dll_path);
    uint64_t fsize = uint64_t(f.tellg());
    if (fsize < 3191884ull) return fail("File too small: " + dll_path);
    std::vector<uint8_t> dll(static_cast<size_t>(fsize));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(dll.data()), std::streamsize(fsize));
    if (!f) return fail("Failed reading " + dll_path);

#ifndef BPM_EXTRACT_LIB
    printf("Scanning %s (%.2f MB) for Preset M parameters...\n", dll_path.c_str(), double(fsize) / (1024.0 * 1024.0));
#endif

    // Locate Source W (3,191,884 bytes = 1,595,942 f16le elements)
    std::vector<uint8_t> srcW, srcD, srcK, srcF;
    uint64_t offW = 0, offD = 0, offK = 0, offF = 0;
    const Digest shaW = hex_to_digest("f5bf7fe26f99431d8f428803525d3c3d821847aef54e4383be463241b8f1514a");
    if (!locate_block(dll.data(), fsize, 3191884, 0x521bbca1665bd046ULL, shaW, false, nullptr, srcW, &offW)) {
        return fail("Preset M weight block (W) not found (requires DLSS 310.5+)");
    }
#ifndef BPM_EXTRACT_LIB
    printf("  [OK] W block found at 0x%llX (3,191,884 bytes)\n", (unsigned long long)offW);
#endif

    // Derive keyed-hash verification key from W
    static const char kKeyTag[] = "WrongGPU converter key v1";
    Digest key{};
    {
        bpm::Sha256 s;
        s.update(kKeyTag, sizeof(kKeyTag) - 1);
        s.update(srcW.data(), srcW.size());
        key = s.finish();
    }

    // Locate Source D (4,096 bytes)
    const Digest shaD = hex_to_digest("4707682a85d793cafcfe746e70d181190ba59bd989b88e27dee9edf1f20305b8");
    if (!locate_block(dll.data(), fsize, 4096, 0x5ce0e80308d2a34bULL, shaD, false, nullptr, srcD, &offD)) {
        return fail("Preset M dither table (D) not found");
    }
#ifndef BPM_EXTRACT_LIB
    printf("  [OK] D table found at 0x%llX (4,096 bytes)\n", (unsigned long long)offD);
#endif

    // Locate Source K (pair of u32le at gap 10 bytes)
    const Digest shaK = hex_to_digest("1280f80c520d07e45a5d60ca66df8f4be8510adfe49d0039e8bef49aeb82a8e9");
    if (!locate_pair(dll.data(), fsize, 10, 0xf35c6c280ada3fd5ULL, shaK, key, srcK, &offK)) {
        return fail("Preset M encoder constants (K) not found");
    }
#ifndef BPM_EXTRACT_LIB
    printf("  [OK] K constants found at 0x%llX (+10)\n", (unsigned long long)offK);
#endif

    // Locate optional Source F (LZ4-compressed 5-tap output filter block)
    struct FilterVariant {
        size_t comp_len;
        const char* comp_sha;
        size_t dec_len;
        const char* dec_sha;
        size_t fields[5];
    };
    static const FilterVariant kFilterVariants[2] = {
        {8609, "babcc82a49ae9afc2313f4bc67a87ea1518e7f69f5906e372e2f28ef86acb603",
         28382, "d5a570d1d2d40833ca355429ecffd30a58894f14140abaddef279f3a7cd1cbee",
         {9536, 10464, 11299, 10452, 9524}},
        {8283, "a793a5af4b09d73a7efe43d9ef9cfec9f8dd63c0ca10f9955753789f421fcaa2",
         27244, "361348de500992d020c6c329097f1cc14f9be3dddb724345d072d6ef1779431c",
         {9194, 10122, 10957, 10110, 9182}},
    };
    bool has_filter = false;
    float filter_taps[5] = {};
    for (int vi = 0; vi < 2; ++vi) {
        const auto& fv = kFilterVariants[vi];
        std::vector<uint8_t> comp;
        if (locate_block(dll.data(), fsize, fv.comp_len, 0x711b866474cde935ULL,
                         hex_to_digest(fv.comp_sha), true, &key, comp, &offF)) {
            std::vector<uint8_t> txt;
            if (lz4_block_decompress(comp.data(), comp.size(), fv.dec_len, txt) &&
                keyed_sha256_bytes(key, txt.data(), txt.size()) == hex_to_digest(fv.dec_sha)) {
                for (int k = 0; k < 5; ++k) {
                    uint32_t x = 0;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t c = txt[fv.fields[k] + i];
                        uint32_t d = (c >= '0' && c <= '9') ? (c - '0') :
                                     (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : (c - 'a' + 10);
                        x = (x << 4) | d;
                    }
                    filter_taps[k] = bits_to_f32(x);
                }
                has_filter = true;
#ifndef BPM_EXTRACT_LIB
                printf("  [OK] F output filter (variant %d) found at 0x%llX (%zu bytes)\n",
                       vi, (unsigned long long)offF, fv.comp_len);
#endif
                break;
            }
        }
    }
#ifndef BPM_EXTRACT_LIB
    if (!has_filter) {
        printf("  [WARN] Optional F output filter not found in this DLL build; continuing without output_taps.\n");
    }
#endif

    // Helper readers on W
    auto w16 = [&](size_t idx) -> uint16_t { return read_u16_le(srcW.data() + idx * 2); };

    auto make_fp8 = [&](const std::string& name, std::vector<int> shape, size_t base) {
        StageSpec::TensorEntry e{name, 0, shape, {}, {}};
        size_t n = 1;
        for (int d : shape) n *= size_t(d);
        e.f.resize(n);
        for (size_t i = 0; i < n; ++i) e.f[i] = decode_fp8_from_f16(w16(base + i));
        return e;
    };
    auto make_f16 = [&](const std::string& name, std::vector<int> shape, size_t base) {
        StageSpec::TensorEntry e{name, 0, shape, {}, {}};
        size_t n = 1;
        for (int d : shape) n *= size_t(d);
        e.f.resize(n);
        for (size_t i = 0; i < n; ++i) e.f[i] = bpm::f16_bits_to_f32(w16(base + i));
        return e;
    };
    auto make_f16s = [&](const std::string& name, std::vector<int> shape, size_t base, uint32_t mul_b, uint32_t div_b) {
        StageSpec::TensorEntry e{name, 0, shape, {}, {}};
        size_t n = 1;
        for (int d : shape) n *= size_t(d);
        e.f.resize(n);
        for (size_t i = 0; i < n; ++i) e.f[i] = decode_f16_scaled(w16(base + i), mul_b, div_b);
        return e;
    };

    std::vector<StageSpec> stages;

    // 1. enc0
    {
        StageSpec st{"enc0", {}};
        st.tensors.push_back(make_fp8("W", {64, 80}, 12608));
        st.tensors.push_back(make_f16("b", {64}, 17728));
        {
            StageSpec::TensorEntry t{"T", 1, {8, 16, 16}, {}, {}};
            t.u.resize(8 * 16 * 16);
            for (size_t i = 0; i < t.u.size(); ++i) t.u[i] = uint8_t(read_u16_le(srcD.data() + i * 2) >> 9);
            st.tensors.push_back(std::move(t));
        }
        st.tensors.push_back({"sigma1", 0, {1}, {bits_to_f32(read_u32_le(srcK.data() + 0))}, {}});
        st.tensors.push_back({"sigma2", 0, {1}, {bits_to_f32(read_u32_le(srcK.data() + 4))}, {}});
        stages.push_back(std::move(st));
    }

    // 2. 10 Swin stages
    struct SwinLayout {
        const char* name;
        char kind;
        int C, H, M, aux;
        size_t base;
        uint32_t gamma_scale;
    };
    static const SwinLayout kSwin[10] = {
        {"enc1", 'e',  64, 2, 256,  96,   17792, 0x41000000u},
        {"enc2", 'e',  96, 4, 384, 128,   88544, 0x411cc471u},
        {"b0",   'b', 128, 4, 512,   0,  250208, 0x413504f3u},
        {"b1",   'b', 128, 4, 512,   0,  432480, 0x413504f3u},
        {"b2",   'b', 128, 4, 512,   0,  614752, 0x413504f3u},
        {"b3",   'b', 128, 4, 512,   0,  797024, 0x413504f3u},
        {"b4",   'b', 128, 4, 512,   0,  979296, 0x413504f3u},
        {"b5",   'b', 128, 4, 512,   0, 1161568, 0x413504f3u},
        {"dec2", 'd',  96, 4, 384, 128, 1343840, 0x411cc471u},
        {"dec1", 'd',  64, 2, 256,  96, 1505760, 0x41000000u},
    };
    for (const auto& sw : kSwin) {
        StageSpec st{sw.name, {}};
        int C = sw.C, H = sw.H, M = sw.M, D = H * 32;
        size_t p = sw.base;
        st.tensors.push_back(make_f16s("gamma1", {C}, p, sw.gamma_scale, sw.gamma_scale)); p += size_t(C);
        st.tensors.push_back(make_fp8 ("Wqk", {H, 32, C}, p));                             p += size_t(H) * 32 * C;
        st.tensors.push_back(make_fp8 ("Wv",  {H, 32, C}, p));                             p += size_t(H) * 32 * C;
        st.tensors.push_back(make_fp8 ("Wp",  {C, D}, p));                                 p += size_t(C) * D;
        st.tensors.push_back(make_f16 ("bp",  {C}, p));                                    p += size_t(C);
        st.tensors.push_back(make_f16s("B",   {H, 16, 16}, p, 0x403504f3u, 0x3f800000u));  p += size_t(H) * 256;
        st.tensors.push_back(make_f16s("gamma2", {C}, p, sw.gamma_scale, sw.gamma_scale)); p += size_t(C);
        st.tensors.push_back(make_fp8 ("W1",  {M, C}, p));                                 p += size_t(M) * C;
        st.tensors.push_back(make_f16 ("b1",  {M}, p));                                    p += size_t(M);
        st.tensors.push_back(make_fp8 ("W2",  {C, M}, p));                                 p += size_t(C) * M;
        st.tensors.push_back(make_f16 ("b2",  {C}, p));                                    p += size_t(C);
        if (sw.kind == 'e') {
            st.tensors.push_back(make_fp8("Wm", {sw.aux, 4 * C}, p)); p += size_t(sw.aux) * 4 * C;
            st.tensors.push_back(make_f16("bm", {sw.aux}, p));        p += size_t(sw.aux);
        } else if (sw.kind == 'd') {
            st.tensors.push_back(make_fp8("We", {4 * C, sw.aux}, p)); p += size_t(4) * C * sw.aux;
            st.tensors.push_back(make_f16("be", {4 * C}, p));         p += size_t(4) * C;
        }
        stages.push_back(std::move(st));
    }

    // 3. dec0
    {
        static const int kPerm[17] = {0, 1, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 9};
        StageSpec st{"dec0", {}};
        {
            StageSpec::TensorEntry W{"W", 0, {4, 17, 64}, {}, {}};
            W.f.resize(4 * 17 * 64);
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 17; ++j) {
                    for (int k = 0; k < 64; ++k) {
                        W.f[(i * 17 + j) * 64 + k] = decode_fp8_from_f16(w16(1587616 + size_t(i) * 2048 + size_t(kPerm[j]) * 64 + k));
                    }
                }
            }
            st.tensors.push_back(std::move(W));
        }
        {
            StageSpec::TensorEntry b{"b", 0, {4, 17}, {}, {}};
            b.f.resize(4 * 17);
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 17; ++j) {
                    b.f[i * 17 + j] = bpm::f16_bits_to_f32(w16(1595808 + size_t(i) * 32 + size_t(kPerm[j])));
                }
            }
            st.tensors.push_back(std::move(b));
        }
        st.tensors.push_back({"S", 0, {1}, {decode_exp(w16(1595936), true, 0x41000000u)}, {}});
        st.tensors.push_back({"T", 0, {1}, {decode_exp(w16(1595938), false, 0)}, {}});
        stages.push_back(std::move(st));
    }

    // 4. post
    {
        StageSpec st{"post", {}};
        st.tensors.push_back({"s", 0, {1}, {decode_exp(w16(1595940), false, 0)}, {}});
        stages.push_back(std::move(st));
    }

    // 5. filter (optional)
    if (has_filter) {
        StageSpec st{"filter", {}};
        st.tensors.push_back({"output_taps", 0, {5},
                              {filter_taps[0], filter_taps[1], filter_taps[2], filter_taps[3], filter_taps[4]}, {}});
        stages.push_back(std::move(st));
    }

    // Atomic write
    std::error_code ec;
    auto parent = std::filesystem::path(out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::string tmp_path = out_path + ".tmp";
    if (!write_bpm_file(tmp_path, stages)) {
        std::filesystem::remove(tmp_path, ec);
        return fail("Failed writing " + tmp_path);
    }
    std::filesystem::remove(out_path, ec);
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return fail("Failed renaming temp file to " + out_path);
    }
#ifndef BPM_EXTRACT_LIB
    printf("Wrote %s (%zu stages)\n", out_path.c_str(), stages.size());
#endif
    return true;
}

} // namespace bpm

#ifndef BPM_EXTRACT_LIB
int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: bpm_extract.exe <nvngx_dlss.dll> [output.bpm] [--verify <ref.wgcm|ref.bpm>]\n");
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
        out_path = (ep.has_parent_path() ? (ep.parent_path() / "preset_m.bpm") : std::filesystem::path("preset_m.bpm")).string();
    } else {
        std::error_code ec;
        if (std::filesystem::is_directory(out_path, ec)) {
            out_path = (std::filesystem::path(out_path) / "preset_m.bpm").string();
        }
    }

    std::string err;
    if (!bpm::extract_preset_m_from_dll(dll_path, out_path, &err)) return 1;
    if (!verify_path.empty()) {
        if (!verify_against_ref(out_path, verify_path)) return 2;
    }
    return 0;
}
#endif
