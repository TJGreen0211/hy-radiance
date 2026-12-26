/* helper_ops.h -- what an expert helper card computes (notes/backlog/design/E-01.md §3.2, E-01d): the
 * routed FFN of the experts it holds, for the rows a rank sent, as libhalo's rows on the helper's
 * own card, called directly (no Registry, no Program: the helper runs one fixed chain a handshake).
 *
 * Per handshake, on the helper's queue after its wait on S_in:
 *
 *   hl_prep            the inbox header's layer and rows; the rows' codes and scales into fixed
 *                      64-row buffers; each slot's expert as the helper's local index in that layer
 *                      (-1 for an expert it does not hold, and for rows past the pass); the layer's
 *                      weight tables into the tables the GEMMs read
 *   moe_scatter_inv    the local ids sorted by expert
 *   moe_gemm_iqr       gate_up (i8a8h, u4 IQR), whole experts: N 2F, K n_embd
 *   swiglu_clamped     the limit the rank uses
 *   had_quant_act_i8g  group 128 (had_quant_act_fp8 for a five-bit down projection)
 *   moe_gemm_w4a8i8    down (w4nl64a8i8h): N n_embd, K F; or moe_gemm_w4a8 (w5nl64a8h) against
 *                      the rotated E4M3 codes, as the ranks run that form (rad_block_moe_fp8.h's
 *                      down_codebook_fp8)
 *   moe_gather_inv     the weighted sum per token, bf16 [64, n_embd]
 *   hl_put             the pass's rows into the rank's outbox, released at system scope
 *
 * Everything after hl_prep launches at a fixed row count (HelperGeom::rows: 64 for decode's link,
 * 4,096 for E-01f's tall one), since the helper's thread issues ahead of
 * the rank and does not know a handshake's rows or layer; rows past the pass carry no slot, so the
 * sort, the GEMMs and the gather do no work for them. The weights are the band's whole experts,
 * relaid on the host by libhalo's own hooks (the bytes libr4d's give the ranks, for the unsharded
 * tensor) and uploaded once. */
#pragma once
#include "rad_abi.h"
#include "rad_device.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

class RadFile;

struct HelperGeom {
    int    n_layer = 0;      /* trunk layers (rows of the tables) */
    int    n_expert = 0;     /* the model's experts a layer */
    int    n_embd = 0;       /* the routed arm's width: Hy4's latent, 1536 */
    int    ff = 0;           /* a whole expert's intermediate width */
    int    top_k = 0;
    double limit = 0.0;      /* SwiGLU clamp */
    /* The chain's rows (every row after hl_prep launches at this many) and the inbox's row width:
     * decode's link, or E-01f's tall one (helper.h). */
    int     rows = 64;
    int64_t in_row_max = 4096;
};

/* One expert's four relaid buffers: gate_up codes and scales, down codes and scales. */
struct HelperExpertBufs {
    std::vector<uint8_t> b[4];
};

class HelperOps {
public:
    HelperOps() = default;
    HelperOps(const HelperOps&) = delete;
    HelperOps& operator=(const HelperOps&) = delete;
    ~HelperOps() { close(); }

    /* Loads libhalo from `lib` and libgeneric beside it (the clamped SwiGLU's row lives there since
     * 2.13), finds the rows, checks the geometry. Host only; no device memory. */
    int open(const std::string& lib, const HelperGeom& g);
    /* An expert's stored form, relaid from its planes by the rows' hooks. `unit` holds the
     * expert's bytes as read from the container at file offset `unit_off` (`unit_bytes` long; a read,
     * not the mapping, so the pages can be dropped behind it). Thread-safe. */
    int relayout(const RadFile& f, int layer, int expert, const uint8_t* unit, uint64_t unit_off,
                 uint64_t unit_bytes, HelperExpertBufs* out) const;
    /* The bytes `relayout` produces for one expert (every expert of the container has the same). */
    int expert_bytes(const RadFile& f, int layer, int expert, int64_t bytes[4]) const;
    /* After the band's experts are on the card (`ptr[l][e][4]`, device addresses, null outside the
     * band): the device tables, the remap and the arena on the helper card `dev`. */
    int build(int dev, const std::vector<std::vector<std::array<void*, 4>>>& ptr);
    /* One handshake's chain on `s` (the helper's queue), reading `inbox`, writing `outbox`. */
    /* ... and its mark of `s_out`: early, with a zero partial, when no slot is the helper's. */
    int issue(RadStream s, const uint8_t* inbox, uint8_t* outbox, uint32_t out_row_max, uint64_t* s_out);
    void close();
    bool ready() const { return built_; }
    /* With RADIANCE_HELPER_OPSTAMP=1, each stage's p50 over the last handshakes; empty otherwise. */
    std::string stage_report();

private:
    struct Row { const RadKernelInfo* k = nullptr; std::vector<RadParam> p; std::vector<RadTensor> t;
                 void* scratch = nullptr; int64_t scratch_bytes = 0; };
    int  launch(Row& r, RadStream s, const char* what);
    static constexpr int kTicks = 9;   /* stage stamps: after the wait, then after each of 8 stages */
    int  setup_rows();

    HelperGeom g_;
    void* lib_ = nullptr;
    void* gen_ = nullptr;   /* libgeneric.so, from the same directory */
    const RadKernelInfo *k_sort_ = nullptr, *k_gu_ = nullptr, *k_sw_ = nullptr, *k_q_ = nullptr,
                        *k_dn_ = nullptr, *k_ga_ = nullptr;
    /* The five-bit down projection's pair (w5nl64a8h against rotated E4M3), where libhalo has it. */
    const RadKernelInfo *k_qf_ = nullptr, *k_dnf_ = nullptr;
    int      dn_fp8_ = -1;         /* -1 until the first expert is seen; then 1 for w5nl64a8h */
    uint32_t dt_[4] = {};          /* the relaid buffers' dtypes (the tables' dtype) */
    int      hmax_ = 0;            /* most band experts in one layer: the GEMMs' n_expert */
    bool     built_ = false;
    int      dev_ = -1;
    /* helper card */
    std::vector<void*> allocs_;
    int32_t* remap_ = nullptr;     /* [n_layer][n_expert] local index or -1 */
    void**   tabs_all_ = nullptr;  /* [n_layer][8][half] */
    void**   tabs_cur_ = nullptr;  /* [8][half] */
    uint8_t *xq_ = nullptr, *effq_ = nullptr;
    float   *xs_ = nullptr, *effs_ = nullptr, *lew_ = nullptr;
    int32_t *lid_ = nullptr, *sorted_ = nullptr, *eoff_ = nullptr, *ecnt_ = nullptr, *inv_ = nullptr;
    uint16_t *egu_ = nullptr, *eff_ = nullptr, *edn_ = nullptr, *part_ = nullptr;
    uint32_t* cur_rows_ = nullptr; /* [0] the handshake's rows, [1] its layer, [2] bad headers */
    uint64_t* ticks_ = nullptr;    /* RADIANCE_HELPER_OPSTAMP's ring (hl_tick) */
    Row sort_, gu_, q_, dn_, ga_;
    std::vector<Row> sw_;          /* in pieces: the row takes at most 65,535 rows a launch */
};

}  /* namespace rad */
