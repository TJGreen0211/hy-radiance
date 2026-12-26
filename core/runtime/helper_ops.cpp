/* helper_ops.cpp -- the expert helper's chain of libhalo rows (helper_ops.h). */
#include "helper_ops.h"
#include "helper.h"
#include "format/radfile.h"
#include "rad_encoding.h"
#include "rad_internal.h"

#include <dlfcn.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace rad {

namespace {

RadParam pi(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam ps(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
RadParam pf(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }

RadTensor mk(void* d, uint32_t dt, std::initializer_list<int64_t> dims) {
    RadTensor t{};
    t.data = d;
    t.dtype = dt;
    t.rank = (uint32_t)dims.size();
    int i = 0;
    for (int64_t v : dims) t.shape[i++] = v;
    rad_tensor_pack(&t);
    return t;
}
/* A weight table: entry 0's extents with the expert axis in front at stride 0 (Ctx::weight_table_tensor). */
RadTensor wtab(void* d, uint32_t dt, int64_t n, int64_t rows, int64_t cols) {
    RadTensor t = mk(d, dt, { n, rows, cols });
    t.stride[0] = 0;
    return t;
}

/* The roles each of the four buffers is relaid from, in the rows' plane order (rad_block_moe_fp8.h). */
const char* const kRoles[4][3] = {
    { "codes", "trellis", "trellis.mad" },   /* gate_up codes (IQR) */
    { "scale", "scale.col", nullptr },        /* gate_up scales */
    { "codes", "table", nullptr },            /* down codes (w4nl64) */
    { "scale", "scale.1", nullptr },          /* down scales */
};

}  /* namespace */

int HelperOps::open(const std::string& lib, const HelperGeom& g) {
    g_ = g;
    if (g.n_layer <= 0 || g.n_expert <= 0 || g.n_expert > 512 || g.n_embd % 256 || g.ff % 128 ||
        g.top_k != 16 || !(g.limit > 0) || g.rows < 1 || g.rows > kHelperTallRows) {
        RAD_ERR("expert helper ops: Hy4's routed arm is the shape served (n_embd %d, ff %d, top_k %d, "
                "limit %g)", g.n_embd, g.ff, g.top_k, g.limit);
        return RAD_E_SHAPE;
    }
    lib_ = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib_) {
        RAD_ERR("expert helper ops: cannot load %s: %s", lib.c_str(), dlerror());
        return RAD_E_NOTFOUND;
    }
    typedef int (*CountFn)(void);
    typedef const RadKernelInfo* (*AtFn)(int);
    const CountFn cnt = (CountFn)dlsym(lib_, "rad_kernel_count");
    const AtFn at = (AtFn)dlsym(lib_, "rad_kernel_at");
    if (!cnt || !at) {
        RAD_ERR("expert helper ops: %s exports no kernel table", lib.c_str());
        return RAD_E_NOTFOUND;
    }
    /* The hardware-neutral rows moved to libgeneric (2.13): the same directory as libhalo. */
    const size_t slash = lib.rfind('/');
    const std::string glib = (slash == std::string::npos ? std::string() : lib.substr(0, slash + 1)) +
                             "libgeneric.so";
    gen_ = dlopen(glib.c_str(), RTLD_NOW | RTLD_LOCAL);
    const CountFn gcnt = gen_ ? (CountFn)dlsym(gen_, "rad_kernel_count") : nullptr;
    const AtFn gat = gen_ ? (AtFn)dlsym(gen_, "rad_kernel_at") : nullptr;
    auto find = [&](const char* name) -> const RadKernelInfo* {
        for (int i = 0; i < cnt(); ++i) {
            const RadKernelInfo* k = at(i);
            if (k && k->name && !std::strcmp(k->name, name)) return k;
        }
        if (gcnt && gat)
            for (int i = 0; i < gcnt(); ++i) {
                const RadKernelInfo* k = gat(i);
                if (k && k->name && !std::strcmp(k->name, name)) return k;
            }
        return nullptr;
    };
    k_sort_ = find("moe_scatter_inv_i32");
    k_gu_   = find("moe_gemm_iqr");
    k_sw_   = find("swiglu_clamped_bf16");
    k_q_    = find("had_quant_act_i8g");
    k_dn_   = find("moe_gemm_w4a8i8");
    k_ga_   = find("moe_gather_inv_bf16");
    k_qf_   = find("had_quant_act_fp8");
    k_dnf_  = find("moe_gemm_w4a8");
    if (k_dnf_ && (!k_dnf_->layout || !k_dnf_->relayout)) k_dnf_ = nullptr;
    if (!k_sort_ || !k_gu_ || !k_sw_ || !k_q_ || !k_dn_ || !k_ga_ || !k_gu_->layout || !k_gu_->relayout ||
        !k_dn_->layout || !k_dn_->relayout) {
        RAD_ERR("expert helper ops: %s lacks a row the helper runs (moe_scatter_inv_i32 %d, moe_gemm_iqr %d, "
                "swiglu_clamped_bf16 %d, had_quant_act_i8g %d, moe_gemm_w4a8i8 %d, moe_gather_inv_bf16 %d)",
                lib.c_str(), !!k_sort_, !!k_gu_, !!k_sw_, !!k_q_, !!k_dn_, !!k_ga_);
        return RAD_E_NOTFOUND;
    }
    return RAD_OK;
}

/* The GEMM's parameters, as the rank declares them (rad_block_moe_fp8.h) at whole experts. A
 * five-bit down projection (`fp8`) reads rotated E4M3 codes: dtype w5nl64a8h and no `a_group`, the
 * parameter the rank states to the int8 rows alone. */
static std::vector<RadParam> gemm_params(bool up, const HelperGeom& g, int64_t n_expert, bool fp8 = false) {
    const int64_t N = up ? 2 * g.ff : g.n_embd, K = up ? g.n_embd : g.ff;
    std::vector<RadParam> p = { pi("M", g.rows), pi("N", N), pi("K", K), pi("n_expert", n_expert),
             pi("top_k", g.top_k), pi("group", 128), ps("a_order", up ? "token" : "sorted"),
             ps("dtype", up ? "i8a8h" : fp8 ? "w5nl64a8h" : "w4nl64a8i8h"), pi("N_odd", N), pi("K_odd", K),
             pi("parts", up ? 2 : 1) };
    if (up || !fp8) p.push_back(pi("a_group", 128));
    /* the chain's gather never reads a dropped slot's row: libhalo leaves them unwritten */
    p.push_back(pi("zero_tail", 0));
    return p;
}

/* Whether a down entry is the five-bit codebook (u5 codes): the ranks run it against rotated E4M3. */
static bool down_is_w5(const RadFile& f, const RadFileEntry& e) {
    const RadEncoding& enc = f.encoding(e);
    const int at = rad_enc_find(&enc, "codes");
    return at >= 0 && enc.plane[at].dtype == RAD_U5;
}

/* One buffer: its planes from the container, the row's layout, and with `dst` the relaid bytes. */
static int one(const RadKernelInfo* k, const std::vector<RadParam>& p, int operand, const RadFile& f,
               const RadFileEntry& e, const char* const* roles, RadLayout* L, std::vector<uint8_t>* dst,
               const uint8_t* unit = nullptr, uint64_t unit_off = 0, uint64_t unit_bytes = 0) {
    const RadEncoding& enc = f.encoding(e);
    int sel[RAD_ENC_MAX_PLANES];
    RadTensor pt[RAD_ENC_MAX_PLANES];
    int n = 0;
    for (int i = 0; i < 3 && roles[i]; ++i) {
        const int at = rad_enc_find(&enc, roles[i]);
        if (at < 0) return RAD_E_SHAPE;
        int64_t r = 0, c = 0;
        rad_enc_plane_dims(&enc.plane[at], e.shape[0], e.shape[1], &r, &c);
        RadTensor t{};
        t.dtype = enc.plane[at].dtype;
        t.rank = 2;
        t.shape[0] = r;
        t.shape[1] = c;
        t.stride[0] = c;
        t.stride[1] = 1;
        if (dst) {
            const RadFilePlane& pl = f.plane(e, at);
            if (!unit || pl.offset < unit_off || pl.offset + pl.bytes > unit_off + unit_bytes)
                return RAD_E_SHAPE;
            t.data = const_cast<uint8_t*>(unit + (pl.offset - unit_off));
        }
        sel[n] = at;
        pt[n++] = t;
    }
    std::memset(L, 0, sizeof(*L));
    int rc = k->layout(p.data(), (int)p.size(), operand, &enc, sel, pt, n, L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;   /* stored as is: not this container */
    if (rc != RAD_OK || L->bytes <= 0) return rc != RAD_OK ? rc : RAD_E_STATE;
    if (!dst) return RAD_OK;
    dst->assign((size_t)L->bytes, 0);
    return k->relayout(p.data(), (int)p.size(), operand, &enc, sel, pt, n, dst->data(), L->bytes);
}

static const RadFileEntry* entry_of(const RadFile& f, int layer, int expert, int slot) {
    const RadFile::ExpertGroup* g = f.group_for_layer(layer);
    if (!g) return nullptr;
    const RadFileEntry& e = f.expert_entry(*g, expert, slot);
    return e.layer == layer && e.expert == expert && e.rank == 2 ? &e : nullptr;
}

int HelperOps::expert_bytes(const RadFile& f, int layer, int expert, int64_t bytes[4]) const {
    for (int b = 0; b < 4; ++b) {
        const bool up = b < 2;
        const RadFileEntry* e = entry_of(f, layer, expert, up ? 0 : 1);
        if (!e) return RAD_E_NOTFOUND;
        if (!up) {
            const int w5 = down_is_w5(f, *e) ? 1 : 0;
            if (dn_fp8_ < 0) {
                if (w5 && (!k_qf_ || !k_dnf_)) {
                    RAD_ERR("expert helper ops: layer %d expert %d's down projection is five-bit; the helper's "
                            "library lacks had_quant_act_fp8 or moe_gemm_w4a8", layer, expert);
                    return RAD_E_UNSUPPORTED;
                }
                const_cast<HelperOps*>(this)->dn_fp8_ = w5;
            } else if (dn_fp8_ != w5) {
                RAD_ERR("expert helper ops: layer %d expert %d's down projection is %s-bit and another's is not; "
                        "the helper runs one form", layer, expert, w5 ? "five" : "four");
                return RAD_E_DTYPE;
            }
        }
        RadLayout L;
        const int rc = one(up ? k_gu_ : dn_fp8_ == 1 ? k_dnf_ : k_dn_,
                           gemm_params(up, g_, g_.n_expert, !up && dn_fp8_ == 1), 2 + (b & 1), f, *e,
                           kRoles[b], &L, nullptr);
        if (rc != RAD_OK) {
            RAD_ERR("expert helper ops: layer %d expert %d's %s %s: the helper's row cannot lay it out (%s)",
                    layer, expert, up ? "gate_up" : "down", (b & 1) ? "scales" : "codes", rad_strerror(rc));
            return rc;
        }
        bytes[b] = L.bytes;
        if (dt_[b] == 0) const_cast<HelperOps*>(this)->dt_[b] = L.dtype;
        if (dt_[b] != L.dtype) {
            RAD_ERR("expert helper ops: layer %d expert %d's %s is stored as dtype 0x%x and another as 0x%x; "
                    "one table takes one form", layer, expert, up ? "gate_up" : "down", L.dtype, dt_[b]);
            return RAD_E_DTYPE;
        }
    }
    return RAD_OK;
}

int HelperOps::relayout(const RadFile& f, int layer, int expert, const uint8_t* unit, uint64_t unit_off,
                        uint64_t unit_bytes, HelperExpertBufs* out) const {
    for (int b = 0; b < 4; ++b) {
        const bool up = b < 2;
        const RadFileEntry* e = entry_of(f, layer, expert, up ? 0 : 1);
        if (!e) return RAD_E_NOTFOUND;
        if (!up && (dn_fp8_ < 0 || dn_fp8_ != (down_is_w5(f, *e) ? 1 : 0))) return RAD_E_DTYPE;
        RadLayout L;
        const int rc = one(up ? k_gu_ : dn_fp8_ == 1 ? k_dnf_ : k_dn_,
                           gemm_params(up, g_, g_.n_expert, !up && dn_fp8_ == 1), 2 + (b & 1), f, *e,
                           kRoles[b], &L, &out->b[b], unit, unit_off, unit_bytes);
        if (rc != RAD_OK) return rc;
        if (L.dtype != dt_[b]) return RAD_E_DTYPE;
    }
    return RAD_OK;
}

int HelperOps::build(int dev, const std::vector<std::vector<std::array<void*, 4>>>& ptr) {
    dev_ = dev;
    RAD_TRY(rad_dev_set(dev));
    const int L = g_.n_layer, E = g_.n_expert;
    hmax_ = 0;
    void* any[4] = {};
    for (int l = 0; l < L; ++l) {
        int n = 0;
        for (int e = 0; e < E; ++e)
            if (ptr[(size_t)l][(size_t)e][0]) {
                ++n;
                if (!any[0]) for (int b = 0; b < 4; ++b) any[b] = ptr[(size_t)l][(size_t)e][b];
            }
        hmax_ = std::max(hmax_, n);
    }
    if (hmax_ == 0) return RAD_E_STATE;
    const int half = (hmax_ + 1) / 2;
    /* host images of the tables */
    std::vector<int32_t> remap((size_t)L * E, -1);
    std::vector<void*> tabs((size_t)L * 8 * half);
    for (int l = 0; l < L; ++l) {
        for (int t = 0; t < 8; ++t)
            for (int j = 0; j < half; ++j) tabs[((size_t)l * 8 + t) * half + j] = any[t % 2 + (t >= 4 ? 2 : 0)];
        int j = 0;
        for (int e = 0; e < E; ++e) {
            const auto& p = ptr[(size_t)l][(size_t)e];
            if (!p[0]) continue;
            remap[(size_t)l * E + e] = j;
            const int cls = j % 2, at = j / 2;
            /* tables: gate_up codes/scales even, odd, then down codes/scales even, odd */
            tabs[((size_t)l * 8 + 0 + 2 * cls) * half + at] = p[0];
            tabs[((size_t)l * 8 + 1 + 2 * cls) * half + at] = p[1];
            tabs[((size_t)l * 8 + 4 + 2 * cls) * half + at] = p[2];
            tabs[((size_t)l * 8 + 5 + 2 * cls) * half + at] = p[3];
            ++j;
        }
    }
    const int64_t R = g_.rows, T = R * g_.top_k, D = g_.n_embd, F = g_.ff;
    auto alloc = [&](int64_t bytes) -> void* {
        void* p = rad_dev_alloc(std::max<int64_t>(bytes, 256), RAD_MEM_DEVICE);
        if (p) allocs_.push_back(p);
        return p;
    };
    remap_    = (int32_t*)alloc((int64_t)remap.size() * 4);
    tabs_all_ = (void**)alloc((int64_t)tabs.size() * 8);
    tabs_cur_ = (void**)alloc((int64_t)8 * half * 8);
    xq_   = (uint8_t*)alloc(R * D);
    xs_   = (float*)alloc(R * (D / 128) * 4);
    lid_  = (int32_t*)alloc(T * 4);
    lew_  = (float*)alloc(T * 4);
    sorted_ = (int32_t*)alloc(T * 4);
    inv_  = (int32_t*)alloc(T * 4);
    eoff_ = (int32_t*)alloc((int64_t)(hmax_ + 1) * 4);
    ecnt_ = (int32_t*)alloc((int64_t)hmax_ * 4);
    egu_  = (uint16_t*)alloc(T * 2 * F * 2);
    eff_  = (uint16_t*)alloc(T * F * 2);
    effq_ = (uint8_t*)alloc(T * F);
    effs_ = (float*)alloc(T * (F / 128) * 4);
    edn_  = (uint16_t*)alloc(T * D * 2);
    part_ = (uint16_t*)alloc(R * D * 2);
    cur_rows_ = (uint32_t*)alloc(64);
    if (!remap_ || !tabs_all_ || !tabs_cur_ || !xq_ || !xs_ || !lid_ || !lew_ || !sorted_ || !inv_ ||
        !eoff_ || !ecnt_ || !egu_ || !eff_ || !effq_ || !effs_ || !edn_ || !part_ || !cur_rows_)
        return RAD_E_NOMEM;
    /* the host images onto the card, through pinned memory and a stream of the engine's */
    const int64_t img = (int64_t)remap.size() * 4 + (int64_t)tabs.size() * 8;
    void* pin = rad_dev_alloc(img, RAD_MEM_HOST_PINNED);
    RadStream st = nullptr;
    int rc = pin && rad_stream_create(&st, 0) == RAD_OK ? RAD_OK : RAD_E_NOMEM;
    if (rc == RAD_OK) {
        std::memcpy(pin, remap.data(), remap.size() * 4);
        std::memcpy((uint8_t*)pin + remap.size() * 4, tabs.data(), tabs.size() * 8);
        rc = rad_memcpy_async(remap_, pin, (int64_t)remap.size() * 4, st);
        if (rc == RAD_OK)
            rc = rad_memcpy_async(tabs_all_, (uint8_t*)pin + remap.size() * 4, (int64_t)tabs.size() * 8, st);
        if (rc == RAD_OK) rc = rad_memset_async(cur_rows_, 0, 64, st);
        /* RADIANCE_HELPER_CONST_PARTIAL=1: every partial is 1.0 (a test that the ranks add it) */
        if (const char* v = std::getenv("RADIANCE_HELPER_CONST_PARTIAL"); rc == RAD_OK && v && *v == '1')
            rc = rad_memset_async(cur_rows_ + 3, 1, 1, st);
        if (rc == RAD_OK) rc = rad_memset_async(lid_, 0xff, T * 4, st);
        if (rc == RAD_OK) rc = rad_stream_sync(st);
    }
    if (st) rad_stream_destroy(st);
    if (pin) rad_dev_free(pin, RAD_MEM_HOST_PINNED);
    if (rc != RAD_OK) return rc;
    RAD_TRY(setup_rows());
    if (const char* v = std::getenv("RADIANCE_HELPER_OPSTAMP"); v && *v == '1') {
        ticks_ = (uint64_t*)alloc((8 + 1024 * (kTicks + 2)) * 8);
        RadStream t = nullptr;
        if (ticks_ && rad_stream_create(&t, 0) == RAD_OK) {
            (void)rad_memset_async(ticks_, 0, (8 + 1024 * (kTicks + 2)) * 8, t);
            (void)rad_stream_sync(t);
            rad_stream_destroy(t);
        }
    }
    built_ = true;
    return RAD_OK;
}

std::string HelperOps::stage_report() {
    if (!ticks_) return "";
    const int64_t n = 8 + 1024 * (kTicks + 2);
    std::vector<uint64_t> h((size_t)n);
    void* pin = rad_dev_alloc(n * 8, RAD_MEM_HOST_PINNED);
    RadStream t = nullptr;
    if (!pin || rad_stream_create(&t, 0) != RAD_OK) return "stage stamps unreadable";
    int rc = rad_memcpy_async(pin, ticks_, n * 8, t);
    if (rc == RAD_OK) rc = rad_stream_sync(t);
    rad_stream_destroy(t);
    std::memcpy(h.data(), pin, (size_t)n * 8);
    rad_dev_free(pin, RAD_MEM_HOST_PINNED);
    if (rc != RAD_OK) return "stage stamps unreadable";
    static const char* names[kTicks - 1] = { "prep", "sort", "gate_up", "swiglu", "quant", "down", "gather", "put" };
    std::vector<std::vector<double>> d(kTicks - 1);
    std::vector<double> rows, slots;
    const double us = 1000.0 / std::max(1, rad_hl_clock_khz(dev_));
    for (int i = 0; i < 1024; ++i) {
        const uint64_t* e = &h[(size_t)(8 + i * (kTicks + 2))];
        bool ok = e[0] != 0;
        for (int k = 1; k < kTicks && ok; ++k) ok = e[k] >= e[k - 1];
        if (!ok || e[kTicks] == 0) continue;
        for (int k = 1; k < kTicks; ++k) d[(size_t)k - 1].push_back((double)(e[k] - e[k - 1]) * us);
        rows.push_back((double)e[kTicks]);
        slots.push_back((double)e[kTicks + 1]);
    }
    auto med = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::string s = fmt("chain stages over %zu handshakes (p50): rows %.0f, the helper's slots %.0f", rows.size(),
                        med(rows), med(slots));
    double tot = 0.0;
    for (int k = 0; k < kTicks - 1; ++k) {
        const double m = med(d[(size_t)k]);
        tot += m;
        s += fmt("; %s %.1f us", names[k], m);
    }
    return s + fmt("; sum %.1f us", tot);
}

int HelperOps::setup_rows() {
    const int64_t R = g_.rows, k = g_.top_k, T = R * k, D = g_.n_embd, F = g_.ff;
    const int64_t he = (hmax_ + 1) / 2, ho = hmax_ / 2, half = he;
    void** tc = tabs_cur_;
    sort_ = Row{ k_sort_, { pi("M", R), pi("n_expert", hmax_), pi("top_k", k) },
                 { mk(lid_, RAD_I32, { R, k }), mk(sorted_, RAD_I32, { T }), mk(eoff_, RAD_I32, { hmax_ + 1 }),
                   mk(ecnt_, RAD_I32, { hmax_ }), mk(inv_, RAD_I32, { T }) } };
    gu_ = Row{ k_gu_, gemm_params(true, g_, hmax_),
               { mk(xq_, RAD_I8, { R, D }), mk(xs_, RAD_F32, { R, D / 128 }),
                 wtab(tc + 0 * half, dt_[0], he, 2 * F, D), wtab(tc + 1 * half, dt_[1], he, 2 * F, D / 128),
                 mk(sorted_, RAD_I32, { T }), mk(eoff_, RAD_I32, { hmax_ + 1 }),
                 wtab(tc + 2 * half, dt_[0], ho, 2 * F, D), wtab(tc + 3 * half, dt_[1], ho, 2 * F, D / 128),
                 mk(egu_, RAD_BF16, { T, 2 * F }) } };
    sw_.clear();
    for (int64_t r0 = 0; r0 < T; r0 += 32768) {
        const int64_t m = std::min<int64_t>(32768, T - r0);
        sw_.push_back(Row{ k_sw_, { pi("M", m), pi("n", F), pf("limit", g_.limit), ps("dtype", "bf16") },
                           { mk(egu_ + r0 * 2 * F, RAD_BF16, { m, 2 * F }), mk(eff_ + r0 * F, RAD_BF16, { m, F }) } });
    }
    /* The gated product's codes: rotated int8, or rotated E4M3 for a five-bit down (one byte either way). */
    const bool f8 = dn_fp8_ == 1;
    const uint32_t qdt = f8 ? RAD_F8E4M3 : RAD_I8;
    q_ = Row{ f8 ? k_qf_ : k_q_, { pi("M", T), pi("n", F), pi("group", 128), ps("dtype", "bf16") },
              { mk(eff_, RAD_BF16, { T, F }), mk(effq_, qdt, { T, F }), mk(effs_, RAD_F32, { T, F / 128 }) } };
    dn_ = Row{ f8 ? k_dnf_ : k_dn_, gemm_params(false, g_, hmax_, f8),
               { mk(effq_, qdt, { T, F }), mk(effs_, RAD_F32, { T, F / 128 }),
                 wtab(tc + 4 * half, dt_[2], he, D, F), wtab(tc + 5 * half, dt_[3], he, D, F / 64),
                 mk(sorted_, RAD_I32, { T }), mk(eoff_, RAD_I32, { hmax_ + 1 }),
                 wtab(tc + 6 * half, dt_[2], ho, D, F), wtab(tc + 7 * half, dt_[3], ho, D, F / 64),
                 mk(edn_, RAD_BF16, { T, D }) } };
    ga_ = Row{ k_ga_, { pi("M", R), pi("n", D), pi("top_k", k), ps("dtype", "bf16") },
               { mk(edn_, RAD_BF16, { T, D }), mk(lew_, RAD_F32, { R, k }), mk(inv_, RAD_I32, { T }),
                 mk(nullptr, RAD_BF16, { R, D }), mk(nullptr, RAD_BF16, { R, 1 }), mk(part_, RAD_BF16, { R, D }) } };
    std::vector<Row*> all = { &sort_, &gu_, &q_, &dn_, &ga_ };
    for (Row& r : sw_) all.push_back(&r);
    for (Row* r : all) {
        if (!r->k->scratch) continue;
        RadArgs a{};
        a.t = r->t.data(); a.n_t = (int)r->t.size(); a.p = r->p.data(); a.n_p = (int)r->p.size(); a.world_size = 1;
        const int64_t need = r->k->scratch(&a);
        if (need < 0) {
            RAD_ERR("expert helper ops: %s refuses the helper's shape (scratch: %s)", r->k->name,
                    rad_strerror((int)need));
            return (int)need;
        }
        if (need > 0) {
            r->scratch = rad_dev_alloc(need, RAD_MEM_DEVICE);
            if (!r->scratch) return RAD_E_NOMEM;
            allocs_.push_back(r->scratch);
            r->scratch_bytes = need;
        }
    }
    return RAD_OK;
}

int HelperOps::launch(Row& r, RadStream s, const char* what) {
    RadArgs a{};
    a.t = r.t.data(); a.n_t = (int)r.t.size(); a.p = r.p.data(); a.n_p = (int)r.p.size(); a.world_size = 1;
    a.scratch = r.scratch; a.scratch_bytes = r.scratch_bytes;
    const int rc = r.k->launch(&a, s);
    if (rc != RAD_OK)
        RAD_ERR("expert helper ops: %s (%s) refused its launch: %s", what, r.k->name, rad_strerror(rc));
    return rc;
}

int HelperOps::issue(RadStream s, const uint8_t* inbox, uint8_t* outbox, uint32_t out_row_max, uint64_t* s_out) {
    if (!built_) return RAD_E_STATE;
    const int half = (hmax_ + 1) / 2;
    auto tick = [&](uint32_t k) { return !ticks_ || rad_hl_tick_launch(ticks_, k, kTicks, cur_rows_, s) >= 0; };
    if (!tick(0)) return RAD_E_DEVICE;
    if (rad_hl_prep_launch(inbox, xq_, xs_, lid_, lew_, remap_, tabs_all_, tabs_cur_, cur_rows_,
                           (uint32_t)g_.n_layer, (uint32_t)g_.n_expert, (uint32_t)g_.n_embd,
                           (uint32_t)(g_.n_embd / 128 * 4), (uint32_t)g_.top_k, (uint32_t)half,
                           (uint32_t)g_.rows, (uint32_t)g_.in_row_max, s) < 0 || !tick(1))
        return RAD_E_DEVICE;
    if (rad_hl_early_launch(outbox, s_out, cur_rows_, (uint32_t)(g_.n_embd * 2),
                            g_.rows <= kHelperMaxRows ? 1u : 0u, s) < 0)
        return RAD_E_DEVICE;
    RAD_TRY(launch(sort_, s, "the sort"));
    if (!tick(2)) return RAD_E_DEVICE;
    RAD_TRY(launch(gu_, s, "gate_up"));
    if (!tick(3)) return RAD_E_DEVICE;
    /* The tall chain's SwiGLU over the live slots only (helper.hip); decode's is libhalo's row. */
    if (g_.rows > kHelperMaxRows) {
        if (rad_hl_swiglu_launch(egu_, eff_, eoff_ + hmax_, (uint32_t)g_.ff, (float)g_.limit, s) < 0)
            return RAD_E_DEVICE;
    } else {
        for (Row& r : sw_) RAD_TRY(launch(r, s, "swiglu"));
    }
    if (!tick(4)) return RAD_E_DEVICE;
    RAD_TRY(launch(q_, s, "the quantiser"));
    if (!tick(5)) return RAD_E_DEVICE;
    RAD_TRY(launch(dn_, s, "down"));
    if (!tick(6)) return RAD_E_DEVICE;
    RAD_TRY(launch(ga_, s, "the gather"));
    if (!tick(7)) return RAD_E_DEVICE;
    if (rad_hl_put_launch(part_, outbox, cur_rows_, (uint32_t)(g_.n_embd * 2), out_row_max, (uint32_t)g_.rows, s) < 0 ||
        !tick(8))
        return RAD_E_DEVICE;
    if (rad_hl_mark_late_launch(s_out, cur_rows_, s) < 0) return RAD_E_DEVICE;
    return RAD_OK;
}

void HelperOps::close() {
    for (void* p : allocs_) rad_dev_free(p, RAD_MEM_DEVICE);
    allocs_.clear();
    built_ = false;
    if (gen_) dlclose(gen_);
    gen_ = nullptr;
    if (lib_) dlclose(lib_);
    lib_ = nullptr;
}

}  /* namespace rad */
