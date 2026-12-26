/* Hy4-flash's declared graph and step (arch/hyv4flash), without a GPU or checkpoint: the harness's
 * `mini` geometry (ref/minicfg.py, the convert test's fixture) at one and two ranks, and its
 * `mini4` twin (twice the heads and experts) at one, two and four ranks, bf16. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "rad_plugin.h"
#include "../arch/hyv4flash/hyv4flash.cpp"

#include <cstdlib>
#include <memory>

using namespace rad_fake;

namespace {

/* The `mini` preset as rad-convert records its config: 3 layers (sparse, sliding, sparse; layer 0
 * dense, 1-2 latent MoE), two streams, an Engram in front of layer 1, dense limit 16. `wide` is
 * `mini4`: 4 sparse and 8 sliding heads and 8 experts, so four ranks hold whole heads. */
MetaKV mini_meta(bool wide = false, int64_t ff_exp = 128, int64_t n_embd = 128,
                 int64_t latent = 0, int64_t top_k = 0, int64_t n_exp = 0) {
    RadModelMeta m{};
    m.arch_id = "hyv4flash";
    m.name = "test-hy4-mini";
    m.quant = "";
    m.n_layers = 3;
    m.n_embd = n_embd;
    m.n_head = 2;
    m.n_head_kv = 2;
    m.head_dim = 8;
    m.n_ff = 256;
    m.n_vocab = 320;
    m.n_ctx_train = 64;
    m.rms_eps = 1e-5f;
    m.rope_theta = 10000.0f;
    m.n_expert = 4;
    m.n_expert_used = 2;
    MetaKV k(m);
    const char* kv[][2] = {
        { "hc_mult", "2" }, { "q_lora_rank", "64" }, { "kv_lora_rank", "32" },
        { "num_attention_heads", "2" }, { "qk_nope_head_dim", "24" }, { "qk_rope_head_dim", "8" },
        { "v_head_dim", "32" }, { "swa_num_attention_heads", "4" },
        { "swa_qk_nope_head_dim", "24" }, { "swa_qk_rope_head_dim", "8" },
        { "swa_v_head_dim", "32" }, { "sliding_window", "8" },
        { "layer_types", "deepseek_sparse_attention sliding_attention deepseek_sparse_attention" },
        { "mlp_layer_types", "dense sparse sparse" }, { "intermediate_size", "256" },
        { "n_routed_experts", "4" }, { "n_shared_experts", "1" }, { "num_experts_per_tok", "2" },
        { "moe_intermediate_size", "128" }, { "routed_expert_hidden_size", "128" },
        { "routed_scaling_factor", "3.998" }, { "swiglu_limit", "10" }, { "norm_topk_prob", "1" },
        { "index_n_heads", "2" }, { "index_head_dim", "16" },
        { "compressed_indexer_compress_ratio", "4" }, { "compressed_indexer_group_topk", "4" },
        { "use_mla", "1" }, { "gated_mla", "1" }, { "learnable_sink", "1" },
        { "sandwich_norm", "1" }, { "enable_ihc", "1" }, { "use_dsa", "1" },
        { "use_compressed_indexer", "1" }, { "attention_bias", "0" },
        { "moe_router_use_sigmoid", "1" }, { "moe_router_enable_expert_bias", "1" },
        { "hc_eps", "1e-06" }, { "hc_magnitude", "2" },
        { "rope_parameters.sliding_attention.rope_theta", "10000" },
        { "rope_parameters.deepseek_sparse_attention.rope_theta", "10000000" },
        { "engram_layer_ids", "2" }, { "engram_max_ngram_size", "3" },
        { "engram_n_head_per_ngram", "5" }, { "engram_n_embed_per_ngram", "40" },
        { "engram_layer_head_vocab_sizes.2", "11 13 17 19 23 29 31 37 41 43" },
        { "engram_pad_id", "2" }, { "engram_lookup_table_size", "300" },
        { "engram_fp8_embedding", "1" }, { "image_token_id", "120120" },
        { "video_token_id", "120124" },
    };
    for (const auto& p : kv) k.set(p[0], p[1]);
    if (wide) {
        k.m.n_head = k.m.n_head_kv = 4;
        k.m.n_expert = 8;
        k.set("num_attention_heads", "4").set("swa_num_attention_heads", "8");
        k.set("n_routed_experts", "8");
    }
    if (ff_exp != 128) k.set("moe_intermediate_size", std::to_string(ff_exp).c_str());
    /* A trunk whose routed MoE is wider than the preset's (K-19's fusion wants a latent a 256-group
     * divides and the sixteen-slot selection), and one with a wider routed arm. */
    if (latent) k.set("routed_expert_hidden_size", std::to_string(latent).c_str());
    if (top_k) k.set("num_experts_per_tok", std::to_string(top_k).c_str());
    if (n_exp) {
        k.m.n_expert = n_exp;
        k.set("n_routed_experts", std::to_string(n_exp).c_str());
    }
    return k;
}

/* A bf16 container: the experts plain (MoeFP8 reads the format off the first expert). */
void bf16_encs(RadBuilder* b) {
    b->encs.clear();
    b->encs.push_back({ "ffn_gate_up_exps", rad_enc_plain(RAD_BF16) });
    b->encs.push_back({ "ffn_down_exps", rad_enc_plain(RAD_BF16) });
    b->encs.push_back({ "blk.1.glm_router.weight", rad_enc_plain(RAD_BF16) });
    b->encs.push_back({ "blk.2.glm_router.weight", rad_enc_plain(RAD_F32) });
}

/* The quantised forms of PLAN §4.3 (libquant's encodings, as rad-convert records them). */
RadEncoding enc_i8(bool rot) {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    if (rot) rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
/* The codebook at E4M3 scales a 64 of K under a fixed f32: w4nl64, w5nl64, w6nl64. */
RadEncoding enc_nl64(int bits) {
    RadEncoding e = rad_enc_affine(bits == 4 ? RAD_U4 : bits == 5 ? RAD_U5 : RAD_U6, RAD_F8E4M3,
                                   1, 64);
    rad_enc_add_plane(&e, "scale.1", RAD_F32, 0, 0);
    rad_enc_add_table(&e, "table", RAD_F32, 1, 1 << bits);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
/* The rotated computed trellis under one f32 scale a row (IQR; tcq_code=mad), its run (libquant's
 * tcq_rows: the rows a run of the plane's table) as given. */
RadEncoding enc_trellis(uint32_t codes, bool colf, uint32_t run = 128) {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", codes, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = run;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    if (colf) rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

/* G-3's launch fusions are declared only by the tests that ask (g3_fusions); every other test keeps
 * the unfused chains its assertions count. */
bool g3_fusions = false;
struct G3Env {
    std::vector<const char*> set;
    G3Env() {
        if (g3_fusions) return;
        for (const char* k : { "RADIANCE_HY4_FUSE_SWIGLU", "RADIANCE_HY4_FUSE_EXPAND_QUANT",
                               "RADIANCE_HY4_FUSE_JUNCTION_Q", "RADIANCE_HY4_FUSE_QPROJ",
                               "RADIANCE_HY4_FUSE_QA_GATE" })
            if (!std::getenv(k)) { setenv(k, "0", 1); set.push_back(k); }
    }
    ~G3Env() { for (const char* k : set) unsetenv(k); }
};
/* Two Engram layers (in front of layers 0 and 2): the case P-06 is about, where the group is
 * shared -- one window, one bound layer, and only the last of the two layers commits a step. */
void two_engram_layers(MetaKV& k) {
    k.set("engram_layer_ids", "1 3");
    k.set("engram_layer_head_vocab_sizes.1", "11 13 17 19 23 29 31 37 41 43");
    k.set("engram_layer_head_vocab_sizes.3", "11 13 17 19 23 29 31 37 41 43");
}

struct Declared {
    MetaKV mk;
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    int rc = 0;
    explicit Declared(void (*encs)(RadBuilder*) = bf16_encs, int world = 1, int rank = 0,
                      bool wide = false, int64_t ff_exp = 128, int64_t latent = 0,
                      int64_t top_k = 0, int64_t n_exp = 0, void (*kvset)(MetaKV&) = nullptr)
        : mk(mini_meta(wide, ff_exp, 128, latent, top_k, n_exp)) {
        if (kvset) kvset(mk);
        encs(&b);
        ctx = build_ctx(rank, world);
        G3Env g3env;
        std::string err;
        err = stderr_of([&] { rc = hyv4flash::declare(&b, mk.meta(), &ctx); });
        if (rc != RAD_OK && std::getenv("HY4_TEST_STDERR")) fputs(err.c_str(), stderr);
    }
};

const RecKV* kv_named(const RadBuilder& b, const char* name) {
    for (const auto& k : b.kv_groups)
        if (k.name == name) return &k;
    return nullptr;
}

int64_t block_of(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.kv_groups.size(); ++i)
        if (b.kv_groups[i].name == name) return rad_kv_block_size(const_cast<RadBuilder*>(&b), (rad_kvgroup)(i + 1));
    return -1;
}

int count_issued(const RadBuilder& b, const RadCtx& c, const char* op) {
    int n = 0;
    for (const auto& s : issued_ops(b, c)) n += s == op;
    return n;
}

}  // namespace

/* WP16.0c / WP16.1a: the whole-on-every-rank paged groups are declared replicated at every world
 * (the host tier keeps each once a slot), the per-rank state groups are not, and the plugin asks
 * for chained launches. */
TEST(the_replicated_kv_groups_and_the_chain_request) {
    for (int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            Declared d(bf16_encs, world, rank);
            REQUIRE_EQ(d.rc, RAD_OK);
            for (const char* n : { "kv_latent_sparse", "kv_latent_sliding", "kv_index_keys" }) {
                const RecKV* k = kv_named(d.b, n);
                REQUIRE(k != nullptr);
                CHECK(k->replicated);
            }
            for (const char* n : { "kv_index_tail", "kv_engram_tokens" }) {
                const RecKV* k = kv_named(d.b, n);
                REQUIRE(k != nullptr);
                CHECK(!k->replicated);
            }
        }
    }
    Declared d;
    RadArchProbe p{};
    CHECK_OK(hyv4flash::probe(d.mk.meta(), &p));
    CHECK_EQ(p.chain_pays, (int)RAD_CHAIN_ALWAYS);
}


/* The steps the core builds, each lint clean (liveness by declaration order, spans, KV binds):
 * decode past the dense limit (the selection), a fresh prefill below it (non-absorbed on every
 * layer), a mixed step, a chunk with a cached prefix (absorbed), and the absorbed switch. */
TEST(every_step_kind_is_lint_clean) {
    Declared d;
    REQUIRE_EQ(d.rc, RAD_OK);
    RadBuilder& b = d.b;
    struct Case { const char* what; std::vector<int> dq, pq; int32_t ctx; bool host_pos; };
    const Case cases[] = {
        { "decode", { 1, 1, 1 }, {}, 0, true },
        { "fresh prefill", {}, { 12 }, 0, true },
        { "fresh prefill, long", {}, { 40 }, 0, true },
        { "mixed", { 1 }, { 10 }, 0, true },
        { "mixed, prefix", { 1, 1 }, { 4 }, 8, true },
        { "prefix chunk", {}, { 16 }, 16, true },
        { "no host positions", {}, { 12 }, 0, false },
    };
    for (const Case& cs : cases) {
        auto k = kit(b, cs.dq, cs.pq, cs.ctx);
        if (cs.host_pos) k->b.positions_h = k->pos.data();
        RadCtx c{ .b = &b, .batch = &k->b };
        hyv4flash::step(&c, &k->b);
        CHECK_LINT(b, &c);
        if (!c.step_fail.empty()) fprintf(stderr, "%s: %s\n", cs.what, c.step_fail.c_str());
        CHECK(c.step_fail.empty());
        const int dense = count_issued(b, c, "attn_kv_sink");
        const int sel = count_issued(b, c, "mla_attn_sel_sink");
        /* P-04: the prefill sequences' bounds are rebased once a step, into the one buffer
         * every layer of both geometries reads; a step with no prefill sequence rebases nothing. */
        CHECK_EQ(count_issued(b, c, "sub_i32"), cs.pq.empty() ? 0 : 1);
        if (!std::strcmp(cs.what, "fresh prefill")) {
            CHECK_EQ(dense, 3);       /* every layer non-absorbed */
            CHECK_EQ(sel, 0);
            CHECK_EQ(count_issued(b, c, "idx_score"), 0);
        } else if (!std::strcmp(cs.what, "fresh prefill, long")) {
            CHECK_EQ(dense, 1);       /* the sliding layer; the sparse ones select */
            CHECK_EQ(sel, 2);
        } else if (!std::strcmp(cs.what, "decode")) {
            CHECK_EQ(dense, 0);
            CHECK_EQ(sel, 2);         /* contexts of 40 and more pass the limit of 16 */
            CHECK_EQ(count_issued(b, c, "mla_attn_paged_sink"), 1);   /* the stable one only */
        } else if (!std::strcmp(cs.what, "mixed, prefix")) {
            /* both instances (WP16 3.4.1): decode rows stable, the absorbed prefill rows fast */
            CHECK_EQ(dense, 0);
            CHECK_EQ(sel, 4);
            CHECK_EQ(count_issued(b, c, "mla_attn_paged_sink"), 2);
        } else if (!std::strcmp(cs.what, "prefix chunk") ||
                   !std::strcmp(cs.what, "no host positions")) {
            CHECK_EQ(dense, 0);       /* a cached prefix (or none known) is absorbed */
        }
    }
    setenv("RADIANCE_HY4_PREFILL", "absorbed", 1);
    Declared a;
    unsetenv("RADIANCE_HY4_PREFILL");
    REQUIRE_EQ(a.rc, RAD_OK);
    auto k = kit(a.b, {}, { 12 }, 0);
    k->b.positions_h = k->pos.data();
    RadCtx c{ .b = &a.b, .batch = &k->b };
    hyv4flash::step(&c, &k->b);
    CHECK_LINT(a.b, &c);
    CHECK_EQ(count_issued(a.b, c, "attn_kv_sink"), 0);
    CHECK_EQ(count_issued(a.b, c, "sub_i32"), 1);   /* P-04: absorbed on every layer, rebased once */
}


/* #74 review, point 1: the tail's capacity counts the three rotary planes exactly when the
 * derivation writes them, which is when the step carries rope_pos: the core hands it to a program
 * that declares an encoder (batch.cpp, mm_on_). Served tower: an encoder, five planes; declared
 * and not served (weights only): no encoder, two; left out: two. */
TEST(the_tail_capacity_counts_the_rotary_planes_the_core_derives) {
    auto check = [](const RadBuilder& b, bool weights) -> int64_t {
        const auto& g = hyv4flash::models[0]->g;
        const RecBuf* tail = find_b(b, "prefill_tail");
        CHECK(tail != nullptr);
        if (!tail) return 0;
        CHECK_EQ(find_w(b, "v.blk.0.attn_qkv.weight") != nullptr, weights);
        const int64_t planes = b.encoder.modalities ? 5 : 2;
        CHECK_EQ(tail->d.shape[0], 7 + 2 * g.max_seqs + planes * g.max_logit_rows);
        return planes;
    };
    for (int state : {0, 1, 2}) {   /* left out, declared and not served, served */
        Declared d;
        if (state) {
            d.mk.set("vision_config.num_hidden_layers", "1").set("vision_config.hidden_size", "32")
                .set("vision_config.intermediate_size", "64").set("vision_config.patch_size", "4")
                .set("vision_config.num_channels", "3").set("vision_config.spatial_merge_size", "2")
                .set("vision_config.num_attention_heads", "2")
                .set("vision_config.max_image_size", "16")
                .set("vision_config.max_vit_seq_len", "16")
                .set("vision_config.rms_norm_eps", "1e-05");
            if (state == 2)
                d.mk.set("rope_parameters.sliding_attention.mrope_section", "2 1 1")
                    .set("rope_parameters.deepseek_sparse_attention.mrope_section", "2 1 1");
            d.b = RadBuilder();
            bf16_encs(&d.b);
            d.ctx = build_ctx();
            d.ctx.max_enc_patches = 64;
            d.rc = hyv4flash::declare(&d.b, d.mk.meta(), &d.ctx);
        }
        REQUIRE_EQ(d.rc, RAD_OK);
        CHECK_EQ(check(d.b, state != 0), state == 2 ? 5 : 2);
    }
}

/* WP13.0: a verify step that crosses the dense limit issues other ops (the selection) than one of
 * the same shape just below it, and the core's recording key holds only the rounded context bound.
 * The plugin's pass key must therefore tell the two apart, or the second step of a request that
 * crosses the limit is refused as issued differently from its recording (found on gpu-mini at
 * context 2042, six rows). Prefill and mixed passes stay unkeyed. */
TEST(the_pass_key_tells_a_selecting_step_from_a_dense_one) {
    Declared d;
    REQUIRE_EQ(d.rc, RAD_OK);
    uint64_t keys[3] = {};
    int sel[3] = {};
    const int first[3] = { 8, 11, 12 };           /* rows first..first+5; the dense limit is 16 */
    for (int i = 0; i < 3; ++i) {
        auto k = kit(d.b, { 6 }, {});
        for (int j = 0; j < 6; ++j) k->pos[(size_t)j] = first[i] + j;
        k->b.max_ctx_len = 16;                    /* what the core keys: a rounded bound, equal for all three */
        k->b.positions_h = k->pos.data();
        RadCtx c{ .b = &d.b, .batch = &k->b };
        keys[i] = hyv4flash::pass_key(&c, &k->b, nullptr);
        hyv4flash::step(&c, &k->b);
        CHECK(c.step_fail.empty());
        sel[i] = count_issued(d.b, c, "mla_attn_sel_sink");
    }
    CHECK_EQ(sel[0], 0);                          /* rows 8..13: dense */
    CHECK_EQ(sel[1], 2);                          /* rows 11..16: the last passes the limit */
    CHECK_EQ(sel[2], 2);
    CHECK(keys[0] != 0);
    CHECK(keys[0] != keys[1]);
    CHECK_EQ(keys[1], keys[2]);
    auto pf = kit(d.b, {}, { 12 });
    pf->b.positions_h = pf->pos.data();
    RadCtx pc{ .b = &d.b, .batch = &pf->b };
    CHECK_EQ(hyv4flash::pass_key(&pc, &pf->b, nullptr), (uint64_t)0);
}

/* P-08: a decode step whose every row is an output row skips the gather and reads the head off
 * final_hidden; the choice changes what the step issues, so the pass key carries it. Two batches
 * with the same choice (one verify row per sequence or per step, whatever the split) share a key;
 * a step with a row that does not output differs from one where every row does. */
TEST(the_pass_key_tells_a_direct_head_step_from_a_gathered_one) {
    Declared d;
    REQUIRE_EQ(d.rc, RAD_OK);
    auto full = kit(d.b, { 6 }, {});
    full->b.positions_h = full->pos.data();
    RadCtx fc{ .b = &d.b, .batch = &full->b };
    const uint64_t k_full = hyv4flash::pass_key(&fc, &full->b, nullptr);
    CHECK(k_full != 0);
    CHECK((k_full & 8u) != 0);
    /* the same choice in another shape (two verifies): the same key */
    auto split = kit(d.b, { 3, 3 }, {});
    split->b.positions_h = split->pos.data();
    RadCtx sc{ .b = &d.b, .batch = &split->b };
    CHECK_EQ(hyv4flash::pass_key(&sc, &split->b, nullptr), k_full);
    /* one row of the step is not an output row: the gather runs, another key */
    auto part = kit(d.b, { 6 }, {});
    part->b.positions_h = part->pos.data();
    part->b.n_out = part->b.n_tok - 1;
    RadCtx pc{ .b = &d.b, .batch = &part->b };
    const uint64_t k_part = hyv4flash::pass_key(&pc, &part->b, nullptr);
    CHECK_EQ(k_full ^ k_part, (uint64_t)8u);      /* the choice bit only */
}

/* P-08: on those steps the head reads final_hidden directly, one launch and the T x E round trip
 * a step gone; a step with a row that does not output (or a prefill entry) keeps the gather. */
TEST(the_head_reads_final_hidden_when_every_row_outputs) {
    Declared d;
    REQUIRE_EQ(d.rc, RAD_OK);
    auto full = kit(d.b, { 6 }, {});
    full->b.positions_h = full->pos.data();
    RadCtx fc{ .b = &d.b, .batch = &full->b };
    hyv4flash::step(&fc, &full->b);
    CHECK(fc.step_fail.empty());
    CHECK_LINT(d.b, &fc);
    CHECK_EQ(count_issued(d.b, fc, "logits_gemm"), 1);
    CHECK_EQ(count_issued(d.b, fc, "gather_rows"), 0);
    /* a decode step with a row that does not output keeps the gather */
    auto part = kit(d.b, { 6 }, {});
    part->b.positions_h = part->pos.data();
    part->b.n_out = part->b.n_tok - 1;
    RadCtx pc{ .b = &d.b, .batch = &part->b };
    hyv4flash::step(&pc, &part->b);
    CHECK(pc.step_fail.empty());
    CHECK_LINT(d.b, &pc);
    CHECK_EQ(count_issued(d.b, pc, "gather_rows"), 1);
    CHECK_EQ(count_issued(d.b, pc, "logits_gemm"), 1);
    /* a mixed step: the prefill rows are not all outputs, the gather stays */
    auto mix = kit(d.b, { 1 }, { 6 });
    mix->b.positions_h = mix->pos.data();
    RadCtx mc{ .b = &d.b, .batch = &mix->b };
    hyv4flash::step(&mc, &mix->b);
    CHECK(mc.step_fail.empty());
    CHECK_LINT(d.b, &mc);
    CHECK_EQ(count_issued(d.b, mc, "gather_rows"), 1);
    CHECK_EQ(count_issued(d.b, mc, "logits_gemm"), 1);
}

/* K-49: the rotaries that turn over a whole prefill chunk are declared under the row-form name.
 * `rope_rows` is the same op with the same parameters -- one thread per (token, pair) looping the
 * heads, so one `sincosf` a (token, pair) instead of one a (token, head, pair) -- byte-identical,
 * and libr4d's launch takes it at 64+ rows and 4+ heads (r4d_model_bf16.hip:1530-1541), so one
 * declaration still runs the per-(head, pair) kernel at decode. What stays on `rope` is the key's
 * rotary: one head a row, where the row form only cuts the thread count. The wide fixture is the
 * one whose head counts reach the launch's bound; the mini's do not, and the declaration is the
 * same either way. */
TEST(the_rotaries_of_a_prefill_chunk_are_declared_under_the_row_form_name) {
    for (const bool wide : { false, true }) {
        Declared d(bf16_encs, 1, 0, wide);
        REQUIRE_EQ(d.rc, RAD_OK);
        const RadBuilder& b = d.b;
        /* The mini program, wide or not: a query rope and a key rope a layer (three layers), and
         * the two sparse layers' indexer query rope. */
        int rows_form = 0, per_pair = 0;
        for (const auto& o : b.ops) {
            if (o.op == "rope_rows") {
                /* The query rotaries: the heads that share one position's angles. */
                CHECK(pint(&o, "n_head") > 1);
                CHECK_EQ(pint(&o, "n_head_kv"), 0);
                CHECK(pflt(&o, "scale") > 0.0);
                ++rows_form;
            } else if (o.op == "rope") {
                CHECK_EQ(pint(&o, "n_head"), 1);       /* the key part's rotary, alone */
                ++per_pair;
            }
        }
        CHECK_EQ(rows_form, 5);
        CHECK_EQ(per_pair, 3);
    }
}

/* RADIANCE_HY4_TAPS=1: the harness's buffers (ref/README.md "Tap contract"), PERSIST, and a step
 * that writes them stays lint clean. */
TEST(the_debug_taps_are_persistent_buffers_and_lint_clean) {
    setenv("RADIANCE_HY4_TAPS", "1", 1);
    Declared d;
    unsetenv("RADIANCE_HY4_TAPS");
    REQUIRE_EQ(d.rc, RAD_OK);
    for (const char* n : { "dbg.resid.0", "dbg.resid_mid.2", "dbg.attn_hc_x.1", "dbg.attn_hc_post.0",
                           "dbg.attn_out.1", "dbg.mlp_out.0", "dbg.engram_out.1",
                           "dbg.router_topk_idx.1", "dbg.index_token_keys.0",
                           "dbg.index_group_keys.2", "dbg.index_sel.0", "dbg.index_nsel.2", "dbg.index_score.0",
                           "dbg.embed", "dbg.final_hidden" }) {
        const RecBuf* t = find_b(d.b, n);
        CHECK(t != nullptr);
        if (t) CHECK_EQ(t->d.kind, RAD_BUF_PERSIST);
    }
    CHECK(find_b(d.b, "dbg.engram_out.0") == nullptr);
    CHECK(find_b(d.b, "dbg.index_sel.1") == nullptr);
    CHECK_EQ(find_b(d.b, "dbg.router_topk_idx.1")->d.dtype, RAD_I32);
    for (const auto& pq : { std::vector<int>{ 12 }, std::vector<int>{ 40 } }) {
        auto k = kit(d.b, {}, pq, 0);
        k->b.positions_h = k->pos.data();
        RadCtx c{ .b = &d.b, .batch = &k->b };
        hyv4flash::step(&c, &k->b);
        CHECK_LINT(d.b, &c);
        CHECK(c.step_fail.empty());
    }
}

/* X-05's Change line, as a guard rather than as prose. The backlog's X-05 entry asks that `hyv4flash`
 * set `kv_stream_ok` and that `mla_attn_sel_sink` read a selection of the sparse latent; both shipped
 * ahead of this card -- the flag at `arch/hyv4flash/hyv4flash.cpp:1603` (`489fd4f4`), the op in
 * `libavx/avx_hy4.cpp:520` -- and the rows X-05a adds to GUIDE §4.4.1 and ARCHITECTURES state which
 * of the three latent/index groups streams and which is read whole. That claim now fails a test
 * instead of a reader's trust: the probe claims the capability, the selection-reading attention is
 * declared, the indexer's pooled keys are dense-read (the scorer reads every group of the history
 * every step, so they are never a streamed group), and the two latent groups are not. */
TEST(x05_which_group_streams_and_which_is_read_whole) {
    Declared d;
    REQUIRE_EQ(d.rc, RAD_OK);
    RadBuilder& b = d.b;

    RadArchProbe pr{};
    REQUIRE_EQ(hyv4flash::probe(d.mk.meta(), &pr), RAD_OK);
    CHECK_EQ(pr.kv_stream_ok, 1);                  /* the item's first clause */
    CHECK(count_op(b, "mla_attn_sel_sink") > 0);    /* and its second: a selection is read */

    for (const char* n : { "kv_latent_sparse", "kv_latent_sliding" }) {
        const RecKV* k = kv_named(b, n);
        REQUIRE(k != nullptr);
        CHECK(!k->dense);                          /* paged; the sparse one is the streamed one */
    }
    const RecKV* ix = kv_named(b, "kv_index_keys");
    REQUIRE(ix != nullptr);
    CHECK(ix->dense);                              /* `rad_kv_group_dense_read`, never streamed */
    CHECK_EQ(count_op(b, "kv_store_streamed"), 2);  /* the sparse layers, and nothing else */
    CHECK_EQ(count_op(b, "kv_resolve"), 2);
}

/* What this build does not serve is refused by name at declare: a quantised kv_b (DECISIONS U2),
 * a recipe over a parameter the model applies in f32, a quantised token embedding, and a trunk
 * linear in a form that reads E4M3 codes no producer of this graph writes (MXFP4). */
TEST(unserved_forms_are_refused_at_declare) {
    auto kvb = [](RadBuilder* b) {
        bf16_encs(b);
        b->encs.insert(b->encs.begin(), { "attn_kv_b", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) });
    };
    CHECK_EQ(Declared(kvb).rc, RAD_E_UNSUPPORTED);
    auto experts = [](RadBuilder* b) {
        bf16_encs(b);
        RadEncoding i8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(i8.transform, "fwht128");
        b->encs[0].second = i8;
        b->encs[1].second = i8;
    };
    /* The case this test used to refuse: quantised routed experts declare and are served (the
     * refused forms above are the ones no producer of this graph writes). */
    {
        Declared q(experts);
        REQUIRE_EQ(q.rc, RAD_OK);
        CHECK(find_w(q.b, "blk.2.ffn_gate_up_exps.3.weight") != nullptr);
        CHECK(find_w(q.b, "blk.2.glm_router.weight") != nullptr);
    }
    auto hc = [](RadBuilder* b) {
        bf16_encs(b);
        b->encs.insert(b->encs.begin(), { "hc_attn.fn", rad_enc_affine(RAD_I8, RAD_BF16, 1, 128) });
    };
    CHECK(Declared(hc).rc < 0);
    auto tok = [](RadBuilder* b) {
        bf16_encs(b);
        b->encs.insert(b->encs.begin(), { "token_embd", enc_i8(false) });
    };
    CHECK_EQ(Declared(tok).rc, RAD_E_UNSUPPORTED);
    auto mx = [](RadBuilder* b) {
        bf16_encs(b);
        RadEncoding e = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
        b->encs.insert(b->encs.begin(), { "attn_q_a", e });
    };
    CHECK_EQ(Declared(mx).rc, RAD_E_DTYPE);
}


/* ------------------------------------------------------------------ tensor parallelism (PLAN §1.5) */
namespace {

/* What a weight's name says it is: an attention part split by whole heads, a width split, the
 * vocabulary-split head, a routed expert (whole on one rank), or replicated. */
enum Part { kReplicated, kRows, kCols, kExpert };
Part part_of(const std::string& n) {
    auto has = [&](const char* x) { return n.find(x) != std::string::npos; };
    if (has("_exps.")) return kExpert;
    if (n.rfind("dfly.", 0) == 0 || n.rfind("v.", 0) == 0) return kReplicated;   /* not served */
    for (const char* r : { ".attn_q_nope.", ".attn_q_rope.", ".attn_kv_b.", ".attn_gate.",
                           ".attn_sinks.", ".ffn_gate_up.", ".ffn_gate_up_shexp." })
        if (has(r)) return kRows;
    if (n == "output.weight") return kRows;
    for (const char* c : { ".attn_output.", ".ffn_down.", ".ffn_down_shexp." })
        if (has(c)) return kCols;
    return kReplicated;
}

rad_buf buf_named(const RadBuilder& b, const char* n) {
    for (size_t i = 0; i < b.bufs.size(); ++i)
        if (b.bufs[i].name == n) return (rad_buf)(i + 1);
    return 0;
}

void steps_clean_at(RadBuilder& b, int rank, int world) {
    struct Case { std::vector<int> dq, pq; int32_t ctx; };
    const Case cases[] = { { { 1, 1, 1 }, {}, 0 }, { {}, { 12 }, 0 }, { {}, { 40 }, 0 },
                           { { 1 }, { 10 }, 0 }, { {}, { 16 }, 16 } };
    for (const Case& cs : cases) {
        auto k = kit(b, cs.dq, cs.pq, cs.ctx);
        k->b.positions_h = k->pos.data();
        auto v = run_passes(b, hyv4flash::step, { k.get() }, rank, world);
        for (auto& c : v)
            if (!c->step_fail.empty()) fprintf(stderr, "rank %d/%d: %s\n", rank, world,
                                               c->step_fail.c_str());
        CHECK_PASSES(b, v);
    }
}

}  // namespace

/* Every weight of the one-rank graph is covered exactly once by the ranks of two and four: a head
 * or width split is an even share along its split dimension on every rank (each stacked half of
 * a fused gate_up on its own), a routed expert is whole on exactly one rank (bf16 experts,
 * `expert_base = rank * E / world`), and everything else (iHC, norms, q_a, kv_a, the indexer,
 * the router, the latent pair, the Engram, the embedding) is the whole weight on every rank. */
TEST(the_ranks_cover_every_weight_exactly_once) {
    for (bool wide : { false, true }) {
        Declared one(bf16_encs, 1, 0, wide);
        REQUIRE_EQ(one.rc, RAD_OK);
        std::map<std::string, const RecWeight*> whole;
        for (const auto& w : one.b.weights) whole[w.name] = &w;
        for (int world : { 2, 4 }) {
            if (!wide && world == 4) continue;   /* mini's 2 sparse heads: refused, below */
            std::vector<std::unique_ptr<Declared>> ranks;
            std::map<std::string, int> seen;
            for (int r = 0; r < world; ++r) {
                ranks.push_back(std::make_unique<Declared>(bf16_encs, world, r, wide));
                REQUIRE_EQ(ranks.back()->rc, RAD_OK);
                for (const auto& w : ranks.back()->b.weights) {
                    ++seen[w.name];
                    auto it = whole.find(w.name);
                    REQUIRE(it != whole.end());
                    const RadWeightDecl& o = it->second->d;
                    const Part pt = part_of(w.name);
                    CHECK_EQ(w.d.rank, o.rank);
                    CHECK(!w.span_set);   /* every split here is even */
                    const int split = pt == kRows ? 0 : pt == kCols ? 1 : -1;
                    CHECK_EQ(w.d.shard, pt == kRows ? (int)RAD_SHARD_ROW
                                        : pt == kCols ? (int)RAD_SHARD_COL
                                                      : (int)RAD_SHARD_NONE);
                    for (uint32_t k = 0; k < o.rank; ++k) {
                        const int64_t want = (int)k == split ? o.shape[k] / world : o.shape[k];
                        if (w.d.shape[k] != want)
                            fprintf(stderr, "%s dim %u: %lld, want %lld (world %d)\n",
                                    w.name.c_str(), k, (long long)w.d.shape[k], (long long)want,
                                    world);
                        CHECK_EQ(w.d.shape[k], want);
                    }
                    /* A fused gate_up splits each half (an expert is whole: no parts). */
                    if (pt == kExpert) continue;
                    CHECK_EQ(w.d.n_row_parts, o.n_row_parts);
                    for (int q = 0; q < o.n_row_parts; ++q)
                        CHECK_EQ(w.d.row_parts[q], o.row_parts[q] / (pt == kRows ? world : 1));
                }
            }
            for (const auto& [name, w] : whole) {
                const int want = part_of(name) == kExpert ? 1 : world;
                if (seen[name] != want)
                    fprintf(stderr, "%s on %d of %d ranks, want %d\n", name.c_str(), seen[name],
                            world, want);
                CHECK_EQ(seen[name], want);
            }
            /* Experts [r E / W, (r + 1) E / W) on rank r. */
            const int E = wide ? 8 : 4;
            for (int r = 0; r < world; ++r)
                for (int e = 0; e < E; ++e) {
                    char n[64];
                    std::snprintf(n, sizeof n, "blk.2.ffn_down_exps.%d.weight", e);
                    CHECK_EQ(find_w(ranks[(size_t)r]->b, n) != nullptr, e / (E / world) == r);
                }
        }
    }
}

/* The taps the harness compares are the replicated values at every world; a rank's partial sums
 * (the gate logits of its heads, the arms' outputs) are tapped at one rank only, o_proj after its
 * reduction. */
TEST(taps_at_more_ranks_are_the_replicated_values) {
    setenv("RADIANCE_HY4_TAPS", "1", 1);
    Declared d(bf16_encs, 2, 1);
    unsetenv("RADIANCE_HY4_TAPS");
    REQUIRE_EQ(d.rc, RAD_OK);
    for (const char* n : { "dbg.resid.0", "dbg.attn_out.1", "dbg.mlp_out.2", "dbg.attn_o_proj.0",
                           "dbg.router_topk_idx.1", "dbg.index_sel.0", "dbg.engram_out.1" })
        CHECK(find_b(d.b, n) != nullptr);
    for (const char* n : { "dbg.attn_gate_logits.0", "dbg.moe_experts_out.1",
                           "dbg.moe_routed_out.1", "dbg.moe_shared_out.2" })
        CHECK(find_b(d.b, n) == nullptr);
    steps_clean_at(d.b, 1, 2);
}

/* What does not split is refused by name at declare: a world other than 1, 2 or 4, heads that are
 * not whole a rank (mini's two sparse heads over four), quantised experts whose width is not whole
 * 128-column groups a rank (mini's 128 at two), and a library without an exact all-reduce. */
TEST(tensor_parallel_refusals) {
    CHECK_EQ(Declared(bf16_encs, 3, 0, true).rc, RAD_E_UNSUPPORTED);
    CHECK_EQ(Declared(bf16_encs, 8, 0, true).rc, RAD_E_UNSUPPORTED);
    CHECK_EQ(Declared(bf16_encs, 4, 0, false).rc, RAD_E_UNSUPPORTED);
    auto experts = [](RadBuilder* b) {
        bf16_encs(b);
        RadEncoding i8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(i8.transform, "fwht128");
        b->encs[0].second = i8;
        b->encs[1].second = i8;
    };
    CHECK_EQ(Declared(experts, 2).rc, RAD_E_UNSUPPORTED);
    auto no_ar = [](RadBuilder* b) {
        bf16_encs(b);
        b->refuse.insert("all_reduce");
    };
    CHECK_EQ(Declared(no_ar, 2).rc, RAD_E_UNSUPPORTED);
    CHECK_EQ(Declared(no_ar, 1).rc, RAD_OK);   /* one rank reduces nothing */
}

/* ------------------------------------------------------------------ quantised formats (PLAN §4.3) */
namespace {

/* Every declared weight of the served graph (all but the drafter and the tower, declared and not
 * served) is a weight operand of some op: no plane is declared and left unread. */
void every_weight_read(const RadBuilder& b) {
    std::vector<bool> read(b.weights.size() + 1, false);
    for (const auto& o : b.ops)
        for (rad_weight w : o.w)
            if (w > 0 && (size_t)w <= b.weights.size()) read[(size_t)w] = true;
    for (size_t i = 0; i < b.weights.size(); ++i) {
        const std::string& n = b.weights[i].name;
        if (n.rfind("dfly.", 0) == 0 || n.rfind("v.", 0) == 0) continue;
        if (!read[i + 1]) fprintf(stderr, "declared and not read: %s\n", n.c_str());
        CHECK(read[i + 1]);
    }
}

/* Layer 1's routed arm in the form `gu` / `dn`: the GEMMs' dtypes, and the clamped product's
 * chain (swiglu_clamped, then the quantiser the down projection reads). */
void check_routed(const RadBuilder& b, const char* gu_dt, const char* dn_dt, const char* quant) {
    int n = 0;
    for (const auto& o : b.ops)
        if (o.op == "moe_gemm_q") {
            CHECK_EQ(pstr(&o, "dtype"), std::string(n % 2 == 0 ? gu_dt : dn_dt));
            ++n;
        }
    CHECK_EQ(n, 4);   /* two MoE layers, gate_up and down */
    CHECK_EQ(count_op(b, "moe_gemm"), 0);
    CHECK_EQ(count_op(b, "swiglu_clamped"), 2);
    const RecOp* cl = find_op(b, "swiglu_clamped");
    REQUIRE(cl != nullptr);
    CHECK_EQ(pflt(cl, "limit"), 10.0);
    REQUIRE_EQ(cl->writes.size(), (size_t)1);
    const rad_buf prod = cl->writes[0];
    bool quantised = false;
    for (const auto& o : b.ops)
        if (o.op == quant && in(o.reads, prod)) quantised = true;
    CHECK(quantised);
}

}  // namespace

/* K-18: the block declares the sort's inverse table, so the fused selection or the separate
 * `moe_scatter_inv` writes `moe.expert_slot` and `moe_gather_inv` reads it instead of rebuilding
 * it; without the device rows the pair falls back to `moe_scatter` / `moe_gather`, which scan the
 * sort and add the two prepass launches above 512 slots. */
std::vector<std::string> g_undecl;
void undeclaring_encs(RadBuilder* b) {
    bf16_encs(b);
    for (const std::string& op : g_undecl) b->undeclared.insert(op);
}


/* An expert helper's band (E-01 D3): on the passes the link serves (rad_helper_mask non-null) the
 * routing sort -- the fused selection or the separate one -- takes the drop mask as its last
 * operand, raw, at a word per 32 experts; on a taller pass the same sorts take none. A layer whose
 * sort cannot take a mask (no inverse table, a CPU engine) fails the step rather than computing
 * the helper's experts too. */
TEST(the_routing_sort_takes_the_helpers_drop_mask) {
    static uint32_t words[16] = {};
    struct Case {
        const char* what;
        std::vector<std::string> undecl;
        const char* sort;   /* the op that sorts, or null where the step must fail */
    };
    const Case cases[] = {
        { "the fused selection", {}, "router_sigmoid_topk_scatter" },
        { "the separate sort", { "router_sigmoid_topk_scatter" }, "moe_scatter_inv" },
        { "no inverse table", { "router_sigmoid_topk_scatter", "moe_scatter_inv", "moe_gather_inv" },
          nullptr },
    };
    for (const Case& c : cases) {
        fprintf(stderr, "case %s\n", c.what);
        g_undecl = c.undecl;
        Declared d(undeclaring_encs);
        g_undecl.clear();
        REQUIRE_EQ(d.rc, RAD_OK);
        fake_helper_mask = words;
        fake_helper_mask_rows = 8;
        for (int tall = 0; tall < 2; ++tall) {
            auto k = tall ? kit(d.b, {}, { 40 }, 0) : kit(d.b, { 1, 1, 1 }, {}, 0);
            k->b.positions_h = k->pos.data();
            auto v = run_passes(d.b, hyv4flash::step, { k.get() }, 0, 1);
            bool failed = false;
            int sorts = 0, masked = 0;
            for (const auto& cx : v) {
                failed = failed || !cx->step_fail.empty();
                for (const auto& i : cx->issues) {
                    const RecOp* o = d.b.op_of(i.op);
                    /* a taller pass may sort apart from the fused selection */
                    if (!o || !c.sort ||
                        (o->op != c.sort && o->op != "moe_scatter_inv"))
                        continue;
                    ++sorts;
                    const RadOperand& m = i.opd.back();
                    if (m.kind == RAD_OPK_RAW && m.raw == words && m.dtype == RAD_U32 && m.rows >= 1)
                        ++masked;
                }
            }
            if (!c.sort) {
                CHECK_EQ(failed, !tall);   /* only the pass that would be masked fails */
                continue;
            }
            CHECK(!failed);
            CHECK(sorts > 0);
            CHECK_EQ(masked, tall ? 0 : sorts);
        }
        fake_helper_mask = nullptr;
        fake_helper_mask_rows = 64;
    }
}

/* E-01f: a prefill pass the tall link serves takes the same drop mask in its sort as a decode pass,
 * and the helper's partial as its quantising gather's addend (operand 6), at every routed layer. */
void int8_trunk_encs(RadBuilder* b);
TEST(a_prefill_pass_takes_the_helpers_mask_and_partial) {
    static uint32_t words[16] = {};
    static uint16_t part[64 * 4096] = {};
    /* the quantising gather (K-19): int8 trunk, a latent of 256, sixteen slots */
    Declared d(int8_trunk_encs, 1, 0, false, 128, 256, 16, 16);
    REQUIRE_EQ(d.rc, RAD_OK);
    fake_helper_mask = words;
    fake_helper_partial = part;
    fake_helper_mask_rows = 4096;   /* the tall link's rows */
    auto k = kit(d.b, {}, { 40 }, 0);
    k->b.positions_h = k->pos.data();
    auto v = run_passes(d.b, hyv4flash::step, { k.get() }, 0, 1);
    int sorts = 0, masked = 0, gathers = 0, added = 0;
    for (const auto& cx : v) {
        if (!cx->step_fail.empty()) fprintf(stderr, "step failed: %s\n", cx->step_fail.c_str());
        CHECK(cx->step_fail.empty());
        for (const auto& i : cx->issues) {
            const RecOp* o = d.b.op_of(i.op);
            if (!o) continue;
            if (o->op == "moe_scatter_inv" || o->op == "router_sigmoid_topk_scatter") {
                ++sorts;
                const RadOperand& m = i.opd.back();
                masked += m.kind == RAD_OPK_RAW && m.raw == words;
            }
            if (o->op.rfind("moe_gather_inv", 0) == 0) {
                ++gathers;
                added += i.opd.size() > 6 && i.opd[6].kind == RAD_OPK_RAW && i.opd[6].raw == part &&
                         i.opd[6].dtype == RAD_BF16 && i.opd[6].rows == 40;
            }
        }
    }
    CHECK(sorts > 0);
    CHECK_EQ(masked, sorts);
    CHECK(gathers > 0);
    CHECK_EQ(added, gathers);
    fake_helper_mask = nullptr;
    fake_helper_partial = nullptr;
    fake_helper_mask_rows = 64;
}

/* Trunk linears a recipe made int8 (rotated or not) or the u5 trellis read int8 codes from their
 * input's bf16 plane; the others stay bf16 GEMMs, and an int8 lm_head is read by logits_gemm at its
 * codes' dtype. Linears of one input and one code form share one quantiser (Lin::feed: q_a with
 * the gate, the latent with the shared expert's gate_up; the u5 trellis and the rotated int8 read
 * the same had_quant_act_i8g codes), and where the library serves it the shared expert's gate writes
 * its down projection's codes itself (gated_had_quant_i8g). Without the device rows (a CPU
 * engine), or with RADIANCE_HY4_SHARE_CODES=0 / RADIANCE_HY4_FUSED_QUANT=0, each quantises its own. */
void int8_trunk_encs(RadBuilder* b) {
    bf16_encs(b);
    b->encs.insert(b->encs.begin(), { { "attn_output", rad_enc_plain(RAD_BF16) },
                                      { "attn_q_a.", enc_trellis(RAD_U5, true) },
                                      { "attn_gate.", enc_i8(true) },
                                      { "ffn_gate_up_shexp", enc_i8(true) },
                                      { "ffn_down_shexp", enc_i8(true) },
                                      { "ffn_gate_up.", enc_i8(true) },
                                      { "ffn_down.", enc_i8(false) },
                                      { "ffn_latent_in", enc_i8(true) },
                                      { "ffn_latent_out", enc_i8(true) },
                                      { "output.weight", enc_i8(false) } });
}
/* The same on a CPU engine: no device-only fused rows. */
void int8_trunk_encs_host(RadBuilder* b) {
    int8_trunk_encs(b);
    for (const char* op : { "gated_had_quant_i8g", "rmsnorm_had_quant_i8g", "router_sigmoid_topk_scatter" })
        b->undeclared.insert(op);
}

/* K-23: the iqr-gptq recipe's FFN is a u4 trellis gate_up and a rotated int8 down, so the gate
 * and up rows' GEMM carries the product's rotated int8 quantiser in its own epilogue
 * (decl_gated_fold_iqr = gemm_nt_q_gated at i8a8h) for the rows libr4d's gemm_iqr_gated serves
 * (M <= 16): layer 0's dense MLP and both MoE layers' shared expert. The gate_up + gated_had_quant
 * pair stays declared beside it for the longer rows, and it writes the same two code buffers, so a
 * decode step is one launch where the pair is two and the codes are the pair's own (docs/OPS.md,
 * "gemm_nt_q_gated": byte-identical). Where the library serves no such row, the pair runs. */
void iqr_ffn_encs(RadBuilder* b) {
    bf16_encs(b);
    b->encs.insert(b->encs.begin(), { { "ffn_down_shexp", enc_i8(true) },
                                      { "ffn_gate_up_shexp", enc_trellis(RAD_U4, true) },
                                      { "ffn_down.", enc_i8(true) },
                                      { "ffn_gate_up.", enc_trellis(RAD_U4, true) } });
}
/* ---- P-01 (#71): the shared expert beside the routed GEMMs (MoeFP8's `side`, SharedSide). */
namespace {

rad_buf buf_h(const RadBuilder& b, const char* name) {
    const RecBuf* r = find_b(b, name);
    return r ? (rad_buf)(r - b.bufs.data() + 1) : 0;
}
bool names_w(const RadBuilder& b, const RecOp& o, const std::string& name) {
    for (rad_weight w : o.w)
        if (w && w <= b.weights.size() && b.weights[w - 1].name == name) return true;
    return false;
}
bool has_buf(const std::vector<rad_buf>& v, rad_buf h) {
    return h && std::find(v.begin(), v.end(), h) != v.end();
}

/* Where one MoE layer's launches sit in a pass: the routed gate_up, its quantiser, the routed
 * down, the gather, latent_out, and the shared arm's gate_up (or the fold, which names the same
 * weight), gate and down. -1 when absent: no gate behind the fold (K-23), which writes the codes
 * down reads and no gate_up product. */
struct MoeOrder {
    int rgu = -1, rq = -1, rdn = -1, gather = -1, lat_out = -1, sgu = -1, sact = -1, sdn = -1;
};
MoeOrder moe_order(const RadBuilder& b, const RadCtx& c, int l) {
    MoeOrder m;
    char lin[64], lout[64], sgu[64], sdn[64];
    std::snprintf(lin, sizeof lin, "blk.%d.ffn_latent_in.weight", l);
    std::snprintf(lout, sizeof lout, "blk.%d.ffn_latent_out.weight", l);
    std::snprintf(sgu, sizeof sgu, "blk.%d.ffn_gate_up_shexp.weight", l);
    std::snprintf(sdn, sizeof sdn, "blk.%d.ffn_down_shexp.weight", l);
    const rad_buf egu = buf_h(b, "moe.expert_gate_up"), edn = buf_h(b, "moe.expert_down"),
                  sgu_b = buf_h(b, "moe.shared_gate_up");
    int start = -1;
    for (int i = 0; i < (int)c.issues.size(); ++i) {
        const RecOp* o = b.op_of(c.issues[(size_t)i].op);
        if (!o) continue;
        if (start < 0) {
            if (names_w(b, *o, lin)) start = i;
            continue;
        }
        if (m.rgu < 0 && has_buf(o->writes, egu)) m.rgu = i;
        else if (m.rgu >= 0 && m.rq < 0 && has_buf(o->reads, egu)) m.rq = i;
        if (m.rdn < 0 && has_buf(o->writes, edn)) m.rdn = i;
        else if (m.rdn >= 0 && m.gather < 0 && has_buf(o->reads, edn)) m.gather = i;
        if (m.sgu < 0 && names_w(b, *o, sgu)) m.sgu = i;
        else if (m.sgu >= 0 && m.sact < 0 && has_buf(o->reads, sgu_b)) m.sact = i;
        if (m.sdn < 0 && names_w(b, *o, sdn)) m.sdn = i;
        if (m.lat_out < 0 && names_w(b, *o, lout)) m.lat_out = i;
        if (m.lat_out >= 0 && m.sdn >= 0) break;
    }
    return m;
}

/* The side's places in one MoE layer's pass (SharedSide): stage 0 -- the fold where it serves the
 * rows, gate_up otherwise -- behind the routed gate_up (in front of it where MoeFP8 puts its own
 * first stage, `first`); the gate behind the routed quantiser, none after the fold (stage 1 then
 * issues nothing); down behind the routed down; all before the gather. */
void side_order(const MoeOrder& m, bool fold, bool first = false) {
    REQUIRE(m.rgu >= 0 && m.rq > m.rgu && m.rdn > m.rq && m.gather > m.rdn);
    REQUIRE(m.sgu >= 0 && m.sdn > m.sgu);
    if (first) CHECK(m.sgu < m.rgu);
    else CHECK(m.sgu > m.rgu && m.sgu < m.rq);
    if (fold) {
        CHECK_EQ(m.sact, -1);
    } else {
        REQUIRE(m.sact > m.sgu && m.sdn > m.sact);
        CHECK(m.sact > m.rq && m.sact < m.rdn);
    }
    CHECK(m.sdn > m.rdn && m.sdn < m.gather);
}

/* One launch as its op, rows, lane and operands (names, offsets, extents): two steps issuing the
 * same launches in another order give the same sorted list. */
std::vector<std::string> launches(const RadBuilder& b, const RadCtx& c) {
    std::vector<std::string> v;
    for (const RecIssue& r : c.issues) {
        const RecOp* o = b.op_of(r.op);
        std::string s = o ? o->op : "<null>";
        s += "|" + std::to_string(r.n) + "|" + std::to_string(r.lane);
        for (const RadOperand& d : r.opd) {
            s += "|" + std::to_string(d.kind) + ":" + std::to_string(d.offset) + ":" +
                 std::to_string(d.rows) + ":" + std::to_string(d.cols) + ":";
            if (d.kind == RAD_OPK_BUF && d.handle && d.handle <= b.bufs.size())
                s += b.bufs[d.handle - 1].name;
            else if ((d.kind == RAD_OPK_WEIGHT || d.kind == RAD_OPK_WTAB) && d.handle &&
                     d.handle <= b.weights.size())
                s += b.weights[d.handle - 1].name;
        }
        v.push_back(s);
    }
    std::sort(v.begin(), v.end());
    return v;
}

}  // namespace

/* K-23 under the side: where the shared gate_up is an IQR trellis fed by the latent linear's
 * rotated int8 codes and its down is rotated int8, the arm's gate_up and gate are one launch for
 * the rows the fold serves (M <= 16): the side's stage 0 issues the fold, stage 1 nothing, stage 2
 * down -- two launches where the pair's arm is three. The fold writes the gate's code pair (concurrent with
 * the rest of the arm's buffers) and quantises nothing (its input codes are fed), so the arm still
 * writes only its own buffers and rides the pass. Past 16 rows the pair runs as three stages. On
 * and off (RADIANCE_HY4_SHARED_SIDE=0) issue the same launches with the same operands, in another
 * order, at decode, verify and prefill heights, and every step kind is lint clean. */
void iqr_side_encs(RadBuilder* b) {
    iqr_ffn_encs(b);
    b->encs.insert(b->encs.begin(), { { "ffn_latent_in", enc_i8(true) } });
}
/* The handle a declared buffer was given, for a check on which of two pairs an op took: a rad_buf
 * is the buffer's index in RadBuilder::bufs, from 1. */
static rad_buf buf_handle(const RadBuilder& b, const std::string& name) {
    for (size_t k = 0; k < b.bufs.size(); ++k)
        if (b.bufs[k].name == name) return (rad_buf)(k + 1);
    return 0;
}

/* K-23 where the gate_up's input codes are fed: a recipe whose latent linear is rotated int8 opens
 * the MoE layer's input, so the trunk's junction quantises the feed-forward's input once (G-3b) and
 * the shared expert's gate_up reads that pair (Lin::feed) with no quantiser of its own -- the shape
 * a served u3/IQR build takes, layer 0's dense MLP being the only gate_up with nothing in front of
 * it. The fold reads the pair the layer was given, and nothing writes that pair a second time. */
void iqr_fed_ffn_encs(RadBuilder* b) {
    iqr_ffn_encs(b);
    b->encs.insert(b->encs.begin(), { { "ffn_latent_in", enc_i8(true) } });
}
/* q_nope and q_rope rotated int8 of one form at a q_lora of whole 128 groups: the q residual's norm
 * writes their codes in its pass (rmsnorm_had_quant_i8g) from q_a's raw output, so neither has a
 * quantiser; on a CPU engine q_nope quantises the normed residual once and q_rope reads its codes. */
void q_b_i8_encs(RadBuilder* b) {
    bf16_encs(b);
    b->encs.insert(b->encs.begin(), { { "attn_q_nope", enc_i8(true) }, { "attn_q_rope", enc_i8(true) } });
}
void q_b_i8_encs_host(RadBuilder* b) {
    q_b_i8_encs(b);
    b->undeclared.insert("rmsnorm_had_quant_i8g");
}
TEST(the_q_residuals_norm_writes_q_bs_rotated_codes) {
    for (int host = 0; host < 2; ++host) {
        MetaKV mk = mini_meta();
        mk.set("q_lora_rank", "128");
        RadBuilder b;
        (host ? q_b_i8_encs_host : q_b_i8_encs)(&b);
        RadBuildCtx ctx = build_ctx();
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "rmsnorm_had_quant_i8g"), host ? 0 : 3);
        CHECK_EQ(count_op(b, "had_quant_act_i8g"), host ? 3 : 0);
        CHECK_EQ(find_b(b, "sparse.q_a_raw") != nullptr, !host);
        CHECK_EQ(find_b(b, "sliding.q_a_raw") != nullptr, !host);
        int i8h = 0;
        for (const auto& o : b.ops) i8h += o.op == "gemm_nt_q" && pstr(&o, "dtype") == "i8a8h";
        CHECK_EQ(i8h, 6);
        every_weight_read(b);
        steps_clean_at(b, 0, 1);
    }
}

/* A sizing declare with the tower served holds every fixed parameter to the real declare's. The
 * engine's builder lays a sizing declare over the real buffers and refuses an op whose fixed
 * parameter changes with the step size (only ranges may follow the probe): the tower's attention
 * took its max_seqlen from the probe's rows, its blocks failed their HY4_NEED, and the arena lost
 * its 256- and 1024-token levels -- and with them the expert loan and the prefill stager --
 * whenever vision was on. */
TEST(a_sizing_declare_with_the_tower_holds_its_fixed_parameters) {
    struct Vis : Declared {
        explicit Vis(int64_t probe_tok) : Declared(bf16_encs) {
            mk.set("vision_config.num_hidden_layers", "1").set("vision_config.hidden_size", "32")
                .set("vision_config.intermediate_size", "64").set("vision_config.patch_size", "4")
                .set("vision_config.num_channels", "3").set("vision_config.spatial_merge_size", "2")
                .set("vision_config.num_attention_heads", "2")
                .set("vision_config.max_image_size", "16")
                .set("vision_config.max_vit_seq_len", "16")
                .set("vision_config.rms_norm_eps", "1e-05")
                .set("rope_parameters.sliding_attention.mrope_section", "2 1 1")
                .set("rope_parameters.deepseek_sparse_attention.mrope_section", "2 1 1");
            b = RadBuilder();
            bf16_encs(&b);
            ctx = build_ctx();
            ctx.max_enc_patches = 64;
            if (probe_tok) {
                ctx.max_tok = probe_tok;
                ctx.shape_probe = 1;
            }
            G3Env g3env;
            rc = hyv4flash::declare(&b, mk.meta(), &ctx);
        }
    };
    Vis real(0);
    REQUIRE_EQ(real.rc, RAD_OK);
    REQUIRE(real.b.encoder.out != 0);
    REQUIRE(find_op(real.b, "attn_dense") != nullptr);
    CHECK_EQ(pint(find_op(real.b, "attn_dense"), "max_seqlen"), 64);
    for (int64_t mt : { (int64_t)16, (int64_t)32 }) {   /* steps under the 64-patch pass */
        Vis probe(mt);
        REQUIRE_EQ(probe.rc, RAD_OK);
        REQUIRE_EQ(probe.b.ops.size(), real.b.ops.size());
        for (size_t k = 0; k < real.b.ops.size(); ++k) {
            const RecOp &q = probe.b.ops[k], &f = real.b.ops[k];
            CHECK_EQ(q.op, f.op);
            for (const RecParam& x : f.p) {
                if (x.kind != RAD_P_INT) continue;
                const RecParam* y = param(&q, x.key.c_str());
                REQUIRE(y != nullptr);
                /* The builder's rule (rad_builder.cpp): a fixed parameter equals the real one,
                 * except a capacity (RAD_PROLE_CAPACITY in the op's schema), which may shrink.
                 * The fake records no roles, so the trunk's capacities are named here
                 * (qsa_work_pool_tail is K-24's fused qsa_work and carries its `work`). */
                const bool capacity = (f.op == "qsa_work" && x.key == "work") ||
                                      (f.op == "qsa_work_pool_tail" && x.key == "work") ||
                                      (f.op.rfind("qsa_norm_work_pool_tail", 0) == 0 && x.key == "work") ||
                                      (f.op == "attn_kv_sink" && x.key == "N");
                const bool ok = capacity ? y->ival <= x.ival : y->ival == x.ival;
                if (!ok)
                    fprintf(stderr, "op %zu '%s': '%s' %lld in the sizing declare, %lld real\n", k,
                            f.op.c_str(), x.key.c_str(), y->ival, x.ival);
                CHECK(ok);
            }
        }
        CHECK_EQ(pint(find_op(probe.b, "attn_dense"), "max_seqlen"), 64);
    }
}

/* A sizing declare (RadBuildCtx::shape_probe) at a smaller step declares the same ops and buffers,
 * every buffer at most as tall and no other extent changed, and leaves the served model alone:
 * the real declare's steps still issue its own handles. The probe says so (shape_probe_ok). */
TEST(a_sizing_declare_matches_the_real_one_and_leaves_its_model_alone) {
    for (int i8 = 0; i8 < 2; ++i8) {
        Declared d(i8 ? int8_trunk_encs : bf16_encs);
        REQUIRE_EQ(d.rc, RAD_OK);
        RadBuilder pb;
        (i8 ? int8_trunk_encs : bf16_encs)(&pb);
        RadBuildCtx pc = build_ctx();
        pc.max_tok = 64;
        pc.shape_probe = 1;
        G3Env g3env;
        REQUIRE_EQ(hyv4flash::declare(&pb, d.mk.meta(), &pc), RAD_OK);
        REQUIRE_EQ(pb.ops.size(), d.b.ops.size());
        for (size_t k = 0; k < pb.ops.size(); ++k) CHECK_EQ(pb.ops[k].op, d.b.ops[k].op);
        REQUIRE_EQ(pb.bufs.size(), d.b.bufs.size());
        for (size_t k = 0; k < pb.bufs.size(); ++k) {
            const auto &q = pb.bufs[k].d, &f = d.b.bufs[k].d;
            CHECK_EQ(pb.bufs[k].name, d.b.bufs[k].name);
            CHECK_EQ(q.rank, f.rank);
            CHECK(q.shape[0] <= f.shape[0]);
            for (uint32_t x = 1; x < f.rank; ++x) CHECK_EQ(q.shape[x], f.shape[x]);
        }
        steps_clean_at(d.b, 0, 1);
    }
    RadArchProbe p{};
    CHECK_OK(hyv4flash::probe(mini_meta().meta(), &p));
    CHECK_EQ(p.shape_probe_ok, 1);
}

/* The same at more ranks, where the pipeline lives. With `RADIANCE_HY4_PIPE` on, a junction
 * declares the narrow twin its second lane issues, and every sizing declare at a smaller step has
 * to declare exactly the same ops -- that is how the arena sizes the levels it lends, and a level
 * whose declare differs is dropped ("the sizing declare failed"), which is what happened while the
 * twin was declared only above the pipeline's 1024-row floor: an 8192-token deployment lost its
 * 256- and 1024-token levels, so small steps could not lend their arena back to the slab and boot
 * held 1.9 GiB more than it needed. The row floor is the step's, not the graph's. */
TEST(a_sizing_declare_at_four_ranks_matches_with_the_pipeline_on_and_off) {
    for (int pipe = 0; pipe < 2; ++pipe) {
        if (pipe) setenv("RADIANCE_HY4_PIPE", "1", 1);
        else unsetenv("RADIANCE_HY4_PIPE");
        for (int world : { 1, 2, 4 }) {
            Declared d(bf16_encs, world, 0, true);
            REQUIRE_EQ(d.rc, RAD_OK);
            for (int64_t mt : { (int64_t)64, (int64_t)512, (int64_t)2048 }) {
                RadBuilder pb;
                bf16_encs(&pb);
                RadBuildCtx pc = build_ctx(0, world);
                pc.max_tok = mt;
                pc.shape_probe = 1;
                G3Env g3env;
                REQUIRE_EQ(hyv4flash::declare(&pb, d.mk.meta(), &pc), RAD_OK);
                REQUIRE_EQ(pb.ops.size(), d.b.ops.size());
                for (size_t k = 0; k < pb.ops.size(); ++k) CHECK_EQ(pb.ops[k].op, d.b.ops[k].op);
                for (size_t k = 0; k < pb.bufs.size(); ++k)
                    CHECK_EQ(pb.bufs[k].name, d.b.bufs[k].name);
            }
        }
        unsetenv("RADIANCE_HY4_PIPE");
    }
}

/* #282: the pipelined prefill, run card-less. With the floor and the cut moved to the GEMMs' 64-row
 * grain (RADIANCE_HY4_PIPE_MIN / _ROWS), a 128-row fresh prefill cuts 64 + 64, the shape a served
 * 4096-row chunk takes at 2048 + 2048. The int8 recipe makes the junctions write the G-3b codes the
 * feed-forward's and the attention's input linears read. Checked against the same graph declared
 * with the pipeline off (the same ops, the sizing test above):
 *  - every junction piece carries every buffer the whole step's issue of that op carries: a piece
 *    without the codes left the linears behind it reading stale ones (on-card: long prompts off
 *    topic, and different from run to run);
 *  - every buffer an issue on the second lane touches is named concurrent (lane1_unnamed): the last
 *    junction's pieces wrote `final_hidden` there unnamed, into bytes lane 0's arms could hold;
 *  - the piped step is lint clean;
 *  - a cut whose second piece is under the floor does not pipe (96 rows: 64 + 32), the gate's
 *    both-pieces rule (it used to check the first piece only, so 1984 rows piped as 1024 + 960). */
void pipe_i8_encs(RadBuilder* b) {
    bf16_encs(b);   /* only the replicated linears int8: a rank's shard of the others is too narrow */
    b->encs.insert(b->encs.begin(), { { "ffn_latent_in", enc_i8(true) }, { "attn_q_a.", enc_i8(true) } });
}


/* ================================================================== DFly2 (WP13.3) */
namespace {
/* mini with its drafter configured as ref/minicfg.py writes it: one draft layer over trunk layer
 * 2 (sparse) for both the cache and the selection, mask id V - 1, the selection width
 * group_topk * ratio. `two` is mini6d2's shape on mini's trunk: two draft layers, both over layer
 * 2 for the selection and layers 2 and 0 for the cache (0 is refused, so `two` uses 2 twice for
 * the selection and the test that wants distinct caches edits the keys). */
MetaKV dfly_meta(int layers = 1, bool wide = false, int64_t n_embd = 128) {
    MetaKV k = mini_meta(wide, 128, n_embd);
    k.set("dfly_num_hidden_layers", std::to_string(layers).c_str());
    k.set("dfly_target_kv_layers", layers == 1 ? "2" : "2 2");
    k.set("dfly_target_index_layer", layers == 1 ? "2" : "2 2");
    k.set("dfly_mask_token_id", "319");
    k.set("dfly_target_index_topk", "16");
    return k;
}
/* dfly_meta's drafter as Hy4.1-flash's DFly2.1 (D-21): the logit correction (rank 16 over a 64-wide
 * MLP, 7 slots) in place of the hidden one, fusion into rows 0..2, the chain sampled from the anchor,
 * the trained block 8. */
MetaKV dfly21_meta() {
    MetaKV k = dfly_meta();
    k.set("dfly_enable_logit_correction", "1");
    k.set("dfly_enable_hidden_correction", "0");
    k.set("dfly_use_mtp_fuse012", "1");
    k.set("dfly_sample_from_anchor", "1");
    k.set("dfly_logit_correction_rank", "16");
    k.set("dfly_logit_correction_intermediate_size", "64");
    k.set("dfly_logit_correction_num_slots", "7");
    k.set("dfly_block_size", "8");
    return k;
}
struct DeclDfly {
    MetaKV mk;
    RadBuilder b;
    RadBuildCtx ctx;
    int rc = 0;
    std::string err;
    /* `refuse`: ops this build's kernels do not serve, so the declare must fall back (D-01). */
    explicit DeclDfly(int depth = 5, MetaKV m = dfly_meta(), int world = 1, int rank = 0,
                      void (*encs)(RadBuilder*) = bf16_encs,
                      const std::vector<const char*>& refuse = {}, int max_seqs = 8)
        : mk(std::move(m)) {
        encs(&b);
        for (const char* r : refuse) b.refuse.insert(r);
        ctx = spec_ctx(rank, world, depth);
        ctx.max_seqs = max_seqs;
        err = stderr_of([&] { rc = hyv4flash::declare(&b, mk.meta(), &ctx); });
        if (rc != RAD_OK && std::getenv("HY4_TEST_STDERR")) fputs(err.c_str(), stderr);
    }
    const hyv4flash::Dfly& df() const { return hyv4flash::models[0]->df; }
};
/* The core's query pass for `n` sequences at `block` rows each, anchored past contexts 40, 47, ..
 * (kit's decode contexts), the anchor rows the trunk step's rows of the committed ends. */
struct Query {
    std::unique_ptr<Kit> k;
    std::vector<int32_t> anchors;
    Query(const RadBuilder& b, int64_t n, int64_t block, int64_t depth) {
        k = query_pass(b, n, block, depth);
        for (int64_t s = 0; s < n; ++s) anchors.push_back((int32_t)s);
        k->b.anchor_rows = anchors.data();
        k->b.positions_h = k->pos.data();
    }
};
const char* kTrunkOnly[] = { "qsa_work", "qsa_work_pool_tail", "qsa_tail_store", "idx_pool_gated",
                             "idx_score", "qsa_select", "engram_ids", "ihc_pre", "ihc_post",
                             "idx_pool_gated_fp8", "dsa_score", "attn_kv_sink",
                             "mla_attn_paged_sink" };
}  // namespace

/* kernels/dfly2.md §3.1: a block drafter of block depth + 1 (the anchor predicts nothing), no cache
 * of its own and window 1 (§3.5 point 1), its proposals at the depth's pitch, the trunk's mask id. */
TEST(dfly2_is_a_block_drafter_of_block_depth_plus_one_with_window_1) {
    for (int depth : { 5, 3, 1 }) {
        DeclDfly d(depth);
        REQUIRE_EQ(d.rc, RAD_OK);
        const RadDrafterDecl& dd = d.b.drafter;
        CHECK_EQ(d.b.drafter_name, std::string("dfly2"));
        CHECK_EQ(dd.kind, (int)RAD_DRAFT_BLOCK);
        CHECK_EQ(dd.depth, depth);
        CHECK_EQ(dd.block, (int64_t)depth + 1);
        CHECK_EQ(dd.window, (int64_t)1);
        CHECK_EQ(dd.mask_token, 319);
        CHECK_EQ(dd.proposal_pitch, (int64_t)depth);
        /* D-06: a short block of 4 rows (3 proposals) where the block is longer */
        CHECK_EQ(d.b.drafter_short, depth >= 4 ? (int64_t)4 : (int64_t)0);
        CHECK(dd.proposal != 0);
        CHECK(!d.b.drafter_shared && d.b.drafter_parents == 0);
        /* No KV group of its own; the snapshots and the proposal persist. P-09: the selections
         * live in two layer-major planes named without the layer. With the drafter served,
         * final_hidden persists too: the query pass reads anchor rows of an earlier trunk step. */
        for (const auto& g : d.b.kv_groups) CHECK(g.name.find("dfly") == std::string::npos);
        for (const char* n : { "dfly.sel_snap", "dfly.nsel_snap", "dfly.tokens" }) {
            const RecBuf* bb = find_b(d.b, n);
            REQUIRE(bb != nullptr);
            CHECK_EQ(bb->d.kind, (int)RAD_BUF_PERSIST);
        }
        CHECK_EQ(find_b(d.b, "final_hidden")->d.kind, (int)RAD_BUF_PERSIST);
        /* The served weights are read every step; nothing is renamed or fused anew. */
        const RecWeight* qb = find_w(d.b, "dfly.blk.0.attn_q_b.weight");
        REQUIRE(qb != nullptr);
        CHECK_EQ(qb->d.access, (int)RAD_ACCESS_PER_TOKEN);
        CHECK(find_w(d.b, "dfly.blk.0.attn_q_nope.weight") == nullptr);
        CHECK(find_w(d.b, "dfly.correct_gate.weight") != nullptr);
        CHECK(find_w(d.b, "dfly.correct_up.weight") != nullptr);
    }
    /* Without the drafter's config keys (the convert fixture's case) the manifest is declared and
     * nothing is served. */
    MetaKV m = mini_meta();
    m.set("dfly_num_hidden_layers", "1");
    DeclDfly d(5, m);
    REQUIRE_EQ(d.rc, RAD_OK);
    CHECK_EQ(d.b.drafter.kind, (int)RAD_DRAFT_NONE);
    const RecWeight* qb = find_w(d.b, "dfly.blk.0.attn_q_b.weight");
    REQUIRE(qb != nullptr);
    CHECK_EQ(qb->d.access, (int)RAD_ACCESS_RARE);
    CHECK(d.err.find("DFly2 is declared and not served") != std::string::npos);
    CHECK_EQ(count_op(d.b, "dfly_sel"), 0);
    /* P-09: with no drafter nothing reads final_hidden across steps: it is a step plane. */
    CHECK(find_b(d.b, "dfly.sel_snap") == nullptr);
    CHECK_EQ(find_b(d.b, "final_hidden")->d.kind, (int)RAD_BUF_TRANSIENT);
}

/* --draft-suffix beside DFly2 (WP13.8b): with the drafter in the container the probe says its
 * depth is fixed, so the core cuts a suffix chain to num-speculative-tokens instead of widening the
 * verify window past the block (DFly2 would decline the wider max_spec). No depth is stated
 * (auto keeps speculation off), and a container without the drafter states nothing. */
TEST(the_probe_keeps_a_suffix_chain_inside_dfly2s_block) {
    MetaKV m = dfly_meta();
    RadArchProbe p{};
    CHECK_OK(hyv4flash::probe(m.meta(), &p));
    CHECK_EQ(p.draft_depth_fixed, 1);
    CHECK_EQ(p.draft_depth, 0);
    MetaKV plain = mini_meta();
    RadArchProbe q{};
    CHECK_OK(hyv4flash::probe(plain.meta(), &q));
    CHECK_EQ(q.draft_depth_fixed, 0);
    CHECK_EQ(q.draft_depth, 0);
}

/* §3.3 / §6: one engine step -- the trunk step (with its snapshots), the empty context pass, the
 * query pass at depth 5, 3 and 1 -- is lint clean as a whole; the context pass issues nothing; the
 * query pass none of the trunk's key-side, selection, Engram or hyper-connection ops; and it
 * stores every block row before its attention. */
TEST(an_engine_step_with_dfly2_is_lint_clean_and_the_query_pass_touches_no_trunk_state) {
    for (int depth : { 5, 3, 1 }) {
        DeclDfly d(depth);
        REQUIRE_EQ(d.rc, RAD_OK);
        RadBuilder& b = d.b;
        const int64_t block = depth + 1;
        auto trunk = kit(b, std::vector<int>(2, (int)block), {});
        trunk->b.positions_h = trunk->pos.data();
        auto ctxp = context_pass(b, *trunk);
        Query qp(b, 2, block, depth);
        auto ps = run_passes(b, hyv4flash::step, { trunk.get(), ctxp.get(), qp.k.get() });
        for (const auto& c : ps) {
            if (!c->step_fail.empty()) fprintf(stderr, "%s\n", c->step_fail.c_str());
            CHECK(c->step_fail.empty());
        }
        CHECK_LINT(b, ps[0].get(), ps[1].get(), ps[2].get());
        CHECK_EQ(ps[1]->issues.size(), (size_t)0);
        const auto q = issued_ops(b, *ps[2]);
        for (const char* op : kTrunkOnly) CHECK_EQ(std::count(q.begin(), q.end(), std::string(op)), 0);
        CHECK_EQ(std::count(q.begin(), q.end(), std::string("dfly_sel")), 1);
        CHECK_EQ(std::count(q.begin(), q.end(), std::string("mla_attn_sel_sink")), 1);
        CHECK_EQ(std::count(q.begin(), q.end(), std::string("logits_gemm")), depth);
        /* the f32 logits' top-k in one op where a library serves it (D-04) */
        CHECK_EQ(std::count(q.begin(), q.end(), std::string("cast_row_topk")), depth);
        CHECK_EQ(std::count(q.begin(), q.end(), std::string("row_topk")), 0);
        const auto& df = d.df();
        size_t store = SIZE_MAX, attn = SIZE_MAX;
        for (size_t i = 0; i < ps[2]->issues.size(); ++i) {
            /* D-01: the row's norm, key rotary and store are one launch where declared */
            const rad_op h = ps[2]->issues[i].op;
            if ((h == df.lay[0].op_store || h == df.lay[0].op_row_q) && store == SIZE_MAX) store = i;
            if (ps[2]->issues[i].op == df.lay[0].op_attn) attn = i;
        }
        REQUIRE(store != SIZE_MAX && attn != SIZE_MAX);
        CHECK(store < attn);
        /* The trunk step (contexts 40+ pass mini's dense limit of 16) writes its selection
         * straight into the snapshot plane (P-09): no copy launch, the selection's own op. */
        const auto& m = *hyv4flash::models[0];
        const rad_op ix_sel = m.layers[df.snap[0].layer].ix.op_select;
        int snap = 0, sels = 0;
        for (const auto& is : ps[0]->issues) {
            snap += is.op == df.op_sel;
            sels += is.op == ix_sel;
        }
        CHECK_EQ(snap, 0);
        CHECK_EQ(sels, 1);
    }
}

/* D-04: each chain round's top-k reads the f32 logits through cast_row_topk, which rounds them as
 * `cast` does (the same bytes, one op); without a library that declares it, or with one that
 * refuses it, the round keeps the pair, `cast` into logits_bf16 then row_topk. Whole and sharded. */
void no_cast_topk(RadBuilder* b) { bf16_encs(b); b->undeclared.insert("cast_row_topk"); }
void refused_cast_topk(RadBuilder* b) { bf16_encs(b); b->refuse.insert("cast_row_topk"); }
TEST(dfly2_takes_cast_row_topk_where_served_and_the_cast_pair_otherwise) {
    const int depth = 5;
    for (int world : { 1, 2 }) for (int form = 0; form < 3; ++form) {
        DeclDfly d(depth, dfly_meta(), world, 0,
                   form == 0 ? bf16_encs : form == 1 ? no_cast_topk : refused_cast_topk);
        REQUIRE_EQ(d.rc, RAD_OK);
        RadBuilder& b = d.b;
        const auto& df = d.df();
        const bool fused = form == 0;
        for (const auto& S : df.steps) {
            CHECK_EQ(S.op_ctopk != 0, fused);
            CHECK_EQ(S.op_lcast != 0, !fused);
            CHECK_EQ(S.op_topk != 0, !fused);
            const RecOp* o = b.op_of(fused ? S.op_ctopk : S.op_topk);
            REQUIRE(o);
            CHECK_EQ(pstr(o, "dtype"), std::string(fused ? "f32" : "bf16"));
            CHECK_EQ(pint(o, "N"), 320 / world);
            REQUIRE_EQ(o->reads.size(), (size_t)1);
            CHECK_EQ(b.bufs[o->reads[0] - 1].name.find(fused ? "dfly.logits" : "logits_bf16") !=
                         std::string::npos, true);
            CHECK_EQ(o->writes.size(), (size_t)(world > 1 ? 3 : 2));
            if (world > 1) CHECK_EQ(pint(o, "vocab_off"), 0);
        }
        if (world > 1) continue;   /* the passes below are the whole-vocabulary engine's */
        auto trunk = kit(b, std::vector<int>(2, depth + 1), {});
        trunk->b.positions_h = trunk->pos.data();
        auto ctxp = context_pass(b, *trunk);
        Query qp(b, 2, depth + 1, depth);
        auto ps = run_passes(b, hyv4flash::step, { trunk.get(), ctxp.get(), qp.k.get() });
        for (const auto& c : ps) {
            if (!c->step_fail.empty()) fprintf(stderr, "%s\n", c->step_fail.c_str());
            CHECK(c->step_fail.empty());
        }
        CHECK_LINT(b, ps[0].get(), ps[1].get(), ps[2].get());
        const auto q = issued_ops(b, *ps[2]);
        auto count = [&](const char* op) { return (int64_t)std::count(q.begin(), q.end(), std::string(op)); };
        CHECK_EQ(count("cast_row_topk"), fused ? depth : 0);
        CHECK_EQ(count("row_topk"), fused ? 0 : depth);
        CHECK_EQ(count("cast") >= (fused ? 0 : depth), true);
        /* each round: the head, then (the cast and) the top-k */
        for (const auto& S : df.steps) {
            size_t at_head = SIZE_MAX, at_cast = SIZE_MAX, at_top = SIZE_MAX;
            const auto& is = ps[2]->issues;
            for (size_t i = 0; i < is.size(); ++i) {
                if (is[i].op == S.op_head && at_head == SIZE_MAX) at_head = i;
                if (S.op_lcast && is[i].op == S.op_lcast && at_cast == SIZE_MAX) at_cast = i;
                if (is[i].op == (fused ? S.op_ctopk : S.op_topk) && at_top == SIZE_MAX) at_top = i;
            }
            REQUIRE(at_head != SIZE_MAX && at_top != SIZE_MAX);
            CHECK(at_head < at_top);
            if (!fused) { REQUIRE(at_cast != SIZE_MAX); CHECK(at_head < at_cast && at_cast < at_top); }
        }
    }
}

/* D-06 (#91): DFly2 also serves a short block (rad_drafter_short_block) of 4 rows, the anchor and 3
 * masks, which the core stages under load (--draft-short-from): 3 proposals, two chain rounds fewer
 * at depth 5. The draft is causal (dfly_sel gives a row the keys up to its own position), so the
 * short pass is the full pass's first rows. Declared only where the drafter's block is longer; the
 * query pass takes either block, finds each anchor row and each round's row at its block's own
 * stride, and runs one round a proposal (coupled: one draw a round); any other block is refused. */
TEST(dfly2_serves_a_short_block_of_four_rows) {
    for (int depth : { 5, 4, 3 }) {
        DeclDfly d(depth);
        REQUIRE_EQ(d.rc, RAD_OK);
        CHECK_EQ(d.b.drafter_short, depth >= 4 ? (int64_t)4 : (int64_t)0);
    }
    for (int world : { 1, 2 })
        for (int coupled : { 0, 1 }) {
            MetaKV mk = dfly_meta();
            RadBuilder b;
            bf16_encs(&b);
            RadBuildCtx ctx = spec_ctx(0, world, 5);
            ctx.draft_coupling = coupled;
            int rc = 0;
            const std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, mk.meta(), &ctx); });
            if (rc != RAD_OK) fputs(err.c_str(), stderr);
            REQUIRE_EQ(rc, RAD_OK);
            const auto& df = hyv4flash::models[0]->df;
            REQUIRE(df.served);
            CHECK_EQ(b.drafter_short, (int64_t)4);
            REQUIRE(df.op_row0_lo != 0);
            CHECK_EQ(pint(b.op_of(df.op_row0), "step"), 6);
            CHECK_EQ(pint(b.op_of(df.op_row0_lo), "step"), 4);
            for (int64_t blk : { (int64_t)6, (int64_t)4 }) {
                const int64_t rounds = blk - 1;
                auto trunk = kit(b, std::vector<int>(2, 6), {});
                trunk->b.positions_h = trunk->pos.data();
                auto ctxp = context_pass(b, *trunk);
                Query qp(b, 2, blk, rounds);
                auto ps = run_passes(b, hyv4flash::step, { trunk.get(), ctxp.get(), qp.k.get() }, 0,
                                     world);
                for (const auto& c : ps) {
                    if (!c->step_fail.empty()) fprintf(stderr, "%s\n", c->step_fail.c_str());
                    CHECK(c->step_fail.empty());
                }
                CHECK_LINT(b, ps[0].get(), ps[1].get(), ps[2].get());
                const auto q = issued_ops(b, *ps[2]);
                auto count = [&](const char* op) {
                    return (int64_t)std::count(q.begin(), q.end(), std::string(op));
                };
                CHECK_EQ(count("logits_gemm"), rounds);
                CHECK_EQ(count("cast_row_topk"), rounds);
                CHECK_EQ(count("mtp_couple_propose"), coupled ? rounds : 0);
                /* each anchor and each round's row found at this block's stride */
                int row0 = 0, row0_lo = 0, rowk = 0, rowk_lo = 0;
                for (const auto& is : ps[2]->issues) {
                    row0 += is.op == df.op_row0;
                    row0_lo += is.op == df.op_row0_lo;
                    for (const auto& st : df.steps) {
                        rowk += is.op == st.op_rowk;
                        rowk_lo += st.op_rowk_lo && is.op == st.op_rowk_lo;
                    }
                }
                CHECK_EQ(row0, blk == 6 ? 1 : 0);
                CHECK_EQ(row0_lo, blk == 4 ? 1 : 0);
                CHECK_EQ(rowk, blk == 6 ? 5 : 0);
                CHECK_EQ(rowk_lo, blk == 4 ? 3 : 0);
            }
            /* a block the drafter declared neither way is refused, by name */
            auto trunk = kit(b, std::vector<int>(2, 6), {});
            trunk->b.positions_h = trunk->pos.data();
            auto ctxp = context_pass(b, *trunk);
            Query bad(b, 2, 5, 4);
            auto ps = run_passes(b, hyv4flash::step, { trunk.get(), ctxp.get(), bad.k.get() }, 0,
                                 world);
            CHECK(!ps[2]->step_fail.empty());
        }
}


/* WP13.9: the drafter's linears stored quantised (IQ8R, rotated int8, ...) are read as the trunk's
 * are (Lin): each its own input quantised into the rank's code pair, then gemm_nt_q; this rank's
 * slice at TP; every other tensor as before. A form no Lin reads, or a quantised kv_b / embedding,
 * declines the drafter by name and leaves the manifest whole. */
namespace {
void dfly_i8_encs(RadBuilder* b) {
    bf16_encs(b);
    std::vector<std::pair<std::string, RadEncoding>> q;
    /* mini's widths take int8 in these (q_b's K is 64, kv_a's 40 rows, and the output projection's
     * and the MLP down's K split below 128 at TP2); the rest stay bf16, a mix being served too. */
    for (const char* n : { "attn_q_a", "attn_gate", "ffn_gate_up" })
        q.push_back({ std::string("dfly.blk.0.") + n + ".weight", enc_i8(true) });
    for (const char* n : { "fusion", "correct_gate", "correct_up", "correct_down" })
        q.push_back({ std::string("dfly.") + n + ".weight", enc_i8(n[0] == 'f' ? false : true) });
    b->encs.insert(b->encs.begin(), q.begin(), q.end());
}
void dfly_kvb_encs(RadBuilder* b) {
    dfly_i8_encs(b);
    b->encs.insert(b->encs.begin(), { "dfly.blk.0.attn_kv_b.weight", enc_i8(true) });
}
void dfly_trellis_encs(RadBuilder* b) {
    dfly_i8_encs(b);
    b->encs.insert(b->encs.begin(), { "dfly.blk.0.attn_q_a.weight", enc_nl64(4) });
}
}  // namespace
TEST(dfly2_reads_quantised_linears_as_the_trunk_does) {
    const char* lin[] = { "attn_q_a", "attn_gate", "ffn_gate_up" };
    for (const int world : { 1, 2 }) {
        for (int rank = 0; rank < world; ++rank) {
            /* 256 wide, so that a rank's correction K (128 at two ranks) is a whole scale group:
             * the down is a K split, and mini's 128 does not divide into 128-wide groups. */
            DeclDfly d(5, dfly_meta(1, true, 256), world, rank, dfly_i8_encs);
            REQUIRE_EQ(d.rc, RAD_OK);
            if (!d.df().served) fprintf(stderr, "%s\n", d.df().why.c_str());
            REQUIRE(d.df().served);
            CHECK_EQ(d.b.drafter.kind, (int)RAD_DRAFT_BLOCK);
            CHECK_EQ(d.df().n_quant, 3 + 4);
            RadBuilder& b = d.b;
            /* Seven linears: int8 GEMMs over rotated codes; the rest, the gains and the head as before. */
            int q = 0;
            for (const auto& o : b.ops)
                if (o.op == "gemm_nt_q" && o.w.size() >= 1) ++q;
            CHECK(q >= 3 + 4);
            for (const char* n : lin) {
                const std::string nm = std::string("dfly.blk.0.") + n;
                const RecWeight* w = find_w(b, (nm + ".weight").c_str());
                REQUIRE(w != nullptr);
                CHECK_EQ(w->d.dtype, RAD_I8);
                CHECK(find_w(b, (nm + ".scale").c_str()) != nullptr);
            }
            /* This rank's slice at TP (the same shapes the bf16 manifest slices). */
            const RecWeight* ga = find_w(b, "dfly.blk.0.attn_gate.weight");
            const RecWeight* gu = find_w(b, "dfly.blk.0.ffn_gate_up.weight");
            CHECK_EQ(ga->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
            CHECK_EQ(ga->d.shape[0], (int64_t)(4 * 32 / world));
            if (world > 1) {
                CHECK_EQ(gu->d.n_row_parts, 2);
                CHECK_EQ(gu->d.row_parts[0], d.df().ff / world);
            }
            CHECK(find_w(b, "dfly.blk.0.attn_kv_b.weight")->d.dtype == RAD_BF16);
            CHECK(find_w(b, "dfly.blk.0.attn_q_a.weight") != nullptr);
            /* The correction slices with it, its down as a K split in whole scale groups. */
            CHECK_EQ(find_w(b, "dfly.correct_gate.weight")->d.shard,
                     world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
            CHECK_EQ(find_w(b, "dfly.correct_down.weight")->d.shard,
                     world > 1 ? (int)RAD_SHARD_COL : (int)RAD_SHARD_NONE);
            CHECK(d.df().c_g.q && d.df().c_u.q && d.df().c_d.q);
            CHECK_EQ(pint(b.op_of(d.df().c_g.lin.op), "N"), d.df().E / world);
            CHECK_EQ(pint(b.op_of(d.df().c_d.lin.op), "K"), d.df().E / world);
            CHECK(d.df().op_ar_c != 0 || world == 1);
            /* One engine step, lint clean, the query pass issuing the int8 chain. */
            auto trunk = kit(b, std::vector<int>(2, 6), {});
            trunk->b.positions_h = trunk->pos.data();
            auto ctxp = context_pass(b, *trunk);
            Query qp(b, 2, 6, 5);
            auto ps = run_passes(b, hyv4flash::step, { trunk.get(), ctxp.get(), qp.k.get() }, rank,
                                 world);
            CHECK_PASSES(b, ps);
            const auto is = issued_ops(b, *ps[2]);
            CHECK(std::count(is.begin(), is.end(), std::string("gemm_nt_q")) >= 3 + 3 * 5 + 1);
        }
    }
    /* A form no draft linear reads, and a quantised kv_b: declined by name, the manifest whole. */
    for (auto encs : { +dfly_trellis_encs, +dfly_kvb_encs }) {
        DeclDfly d(5, dfly_meta(), 1, 0, encs);
        REQUIRE_EQ(d.rc, RAD_OK);
        CHECK(!d.df().served);
        CHECK_EQ(d.b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK_EQ(count_op(d.b, "dfly_sel"), 0);
        CHECK(d.err.find("DFly2 is declared and not served") != std::string::npos);
        CHECK(d.err.find("quantised") != std::string::npos || d.err.find("does not read") != std::string::npos);
        const RecWeight* w = find_w(d.b, "dfly.blk.0.attn_q_a.weight");
        REQUIRE(w != nullptr);   /* kept as its planes' views */
        CHECK(find_w(d.b, "dfly.blk.0.attn_q_a.scale") != nullptr);
        CHECK(find_w(d.b, "dfly.blk.0.attn_gate.scale") != nullptr);
    }
}

/* ------------------------------------------------------------------ D-02 (#88): the chain replayed
 *
 * The tests above read a tape's ops and counts. D-02 moves operands (every round's rows of z
 * gathered and normalised in one launch, rounds reading row blocks of shared planes, the anchors'
 * embeddings kept across the layers), so these replay a query pass's tape over symbolic values: a
 * cell is a 64-bit name of the expression that produced it, operands resolved as the core resolves
 * them (offset, rows, cols at the declared pitch). The ops the chain is made of are modelled by row
 * (a copy keeps its cells, so a moved or merged launch gives the same cells exactly when it gives
 * the same values); every other op is opaque, a function of all it reads. */
namespace {
struct Replay {
    static uint64_t mix(uint64_t h, uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
        return h ^ (h >> 33);
    }
    static uint64_t tag(const std::string& s) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
        return h;
    }
    static uint64_t fold(const std::vector<uint64_t>& v) {
        uint64_t h = tag("row");
        for (uint64_t x : v) h = mix(h, x);
        return h;
    }
    /* The modelled ops' values, which the test's own statement of the chain is written in. */
    static uint64_t embed(uint64_t tok, int64_t c) { return mix(mix(tag("embed"), tok), (uint64_t)c); }
    static uint64_t linear(const char* op, uint64_t w, uint64_t row, int64_t j) {
        return mix(mix(mix(tag(op), w), row), (uint64_t)j);
    }
    static uint64_t silu_mul(uint64_t g, uint64_t u) { return mix(mix(tag("silu_mul"), g), u); }
    static uint64_t add(uint64_t a, uint64_t b2) { return mix(mix(tag("add"), a), b2); }

    /* An operand's cells, row major. */
    struct View {
        int64_t rows = 0, cols = 0;
        std::vector<uint64_t*> at;       /* a buffer's cells */
        std::vector<uint64_t>  own;      /* a raw operand's, a weight's or a cache's */
        bool written = false, buf = false;
        uint64_t get(int64_t r, int64_t c) const {
            const size_t i = (size_t)(r * cols + c);
            return buf ? *at[i] : own[i];
        }
        std::vector<uint64_t> row(int64_t r) const {
            std::vector<uint64_t> v;
            for (int64_t c = 0; c < cols; ++c) v.push_back(get(r, c));
            return v;
        }
        std::vector<uint64_t> all() const {
            std::vector<uint64_t> v;
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < cols; ++c) v.push_back(get(r, c));
            return v;
        }
    };

    const RadBuilder& b;
    std::vector<std::vector<uint64_t>> mem;   /* by buffer handle */
    std::vector<std::string> bad;
    uint64_t spill = 0;
    explicit Replay(const RadBuilder& bld) : b(bld), mem(bld.bufs.size() + 1) {
        for (size_t h = 1; h <= b.bufs.size(); ++h) {
            const RadBufDecl& d = b.bufs[h - 1].d;
            int64_t n = 1;
            for (uint32_t i = 0; i < d.rank; ++i) n *= d.shape[i];
            /* what an earlier pass left there: a name of its own a cell */
            const uint64_t t = tag("left in " + b.bufs[h - 1].name);
            for (int64_t i = 0; i < n; ++i) mem[h].push_back(mix(t, (uint64_t)i));
        }
    }
    View view(const RecOp& o, const RadOperand& od) {
        View v;
        if (od.kind == RAD_OPK_BUF) {
            const RadBufDecl& d = b.bufs[od.handle - 1].d;
            int64_t pitch = 1;
            for (uint32_t i = 1; i < d.rank; ++i) pitch *= d.shape[i];
            v.buf = true;
            v.rows = od.rows > 0 ? od.rows : d.shape[0];
            v.cols = od.cols > 0 ? od.cols : pitch;
            v.written = in(o.writes, od.handle);
            std::vector<uint64_t>& m = mem[od.handle];
            for (int64_t r = 0; r < v.rows; ++r)
                for (int64_t c = 0; c < v.cols; ++c) {
                    const int64_t i = od.offset + r * pitch + c;
                    if (i < 0 || (size_t)i >= m.size()) {
                        bad.push_back(o.op + ": an operand past '" + b.bufs[od.handle - 1].name + "'");
                        v.at.push_back(&spill);   /* keeps the view's size; `bad` fails the case */
                        continue;
                    }
                    v.at.push_back(&m[(size_t)i]);
                }
        } else if (od.kind == RAD_OPK_RAW) {
            v.rows = od.rows > 0 ? od.rows : 1;
            v.cols = od.cols > 0 ? od.cols : 1;
            for (int64_t i = 0; i < v.rows * v.cols; ++i)
                v.own.push_back(od.dtype == RAD_I32 && od.raw
                                    ? (uint64_t)(int64_t)((const int32_t*)od.raw)[i]
                                    : mix(tag("raw"), (uint64_t)i));
        } else if (od.kind == RAD_OPK_WEIGHT) {
            v.rows = v.cols = 1;
            /* A slice of a weight (an element of DFly2.1's slot scales) is a value of its own; a
             * whole weight keeps its name's tag. */
            const uint64_t wt = tag("weight " + b.weights[od.handle - 1].name);
            v.own.push_back(od.offset || od.rows > 0 ? mix(mix(wt, (uint64_t)od.offset), (uint64_t)od.rows)
                                                     : wt);
        } else if (od.kind != RAD_OPK_NONE) {
            v.rows = v.cols = 1;
            v.own.push_back(mix(mix(tag("handle"), od.kind), mix((uint64_t)od.offset, (uint64_t)od.rows)));
        }
        return v;
    }
    void put(View& v, int64_t r, int64_t c, uint64_t x) { *v.at[(size_t)(r * v.cols + c)] = x; }

    /* One issue. `after` sees it once its outputs are written. */
    void issue(const RecIssue& is) {
        const RecOp* op = b.op_of(is.op);
        if (!op) { bad.push_back("a null op issued"); return; }
        const RecOp& o = *op;
        std::vector<View> v;
        for (const RadOperand& od : is.opd) v.push_back(view(o, od));
        auto need = [&](size_t n) {
            if (v.size() >= n) return true;
            bad.push_back(o.op + ": too few operands");
            return false;
        };
        if (o.op == "iota") {
            if (!need(1)) return;
            const long long start = pint(&o, "start"), step = pint(&o, "step");
            const RecParam* per = param(&o, "period");
            for (int64_t i = 0; i < v[0].rows * v[0].cols; ++i)
                *v[0].at[(size_t)i] = (uint64_t)(start + (per ? i % per->ival : i) * step);
        } else if (o.op == "cast" && pstr(&o, "from") == pstr(&o, "to") && v.size() == 2 &&
                   v[0].rows * v[0].cols == v[1].rows * v[1].cols) {   /* a copy, cell for cell */
            const std::vector<uint64_t> x = v[0].all();
            for (size_t i = 0; i < x.size(); ++i) *v[1].at[i] = x[i];
        } else if (o.op == "embed_lookup") {
            if (!need(3)) return;
            for (int64_t r = 0; r < v[2].rows; ++r)
                for (int64_t c = 0; c < v[2].cols; ++c) put(v[2], r, c, embed(v[0].get(r, 0), c));
        } else if (o.op == "gather_rows") {
            if (!need(3)) return;
            for (int64_t r = 0; r < v[2].rows; ++r) {
                const int64_t i = (int64_t)v[1].get(r, 0);
                if (i < 0 || i >= v[0].rows || v[0].cols != v[2].cols) {
                    bad.push_back("gather_rows: an index that is not a row of its source");
                    return;
                }
                const std::vector<uint64_t> x = v[0].row(i);
                for (int64_t c = 0; c < v[2].cols; ++c) put(v[2], r, c, x[(size_t)c]);
            }
        } else if (o.op == "scatter_rows") {
            if (!need(3)) return;
            for (int64_t r = 0; r < v[0].rows; ++r) {
                const int64_t i = (int64_t)v[1].get(r, 0);
                if (i < 0 || i >= v[2].rows) { bad.push_back("scatter_rows: a row out of range"); return; }
                for (int64_t c = 0; c < v[0].cols; ++c) put(v[2], i, c, v[0].get(r, c));
            }
        } else if (o.op == "rmsnorm" || o.op == "gemm_nt" || o.op == "logits_gemm") {
            if (!need(3)) return;
            for (int64_t r = 0; r < v[2].rows; ++r) {
                const uint64_t h = fold(v[0].row(r));   /* before the row is written: may be in place */
                for (int64_t c = 0; c < v[2].cols; ++c)
                    put(v[2], r, c, linear(o.op.c_str(), v[1].own[0], h, c));
            }
        } else if (o.op == "silu_mul") {
            if (!need(2)) return;
            for (int64_t r = 0; r < v[1].rows; ++r)
                for (int64_t c = 0; c < v[1].cols; ++c)
                    put(v[1], r, c, silu_mul(v[0].get(r, c), v[0].get(r, v[1].cols + c)));
        } else if (o.op == "add") {
            if (!need(3)) return;
            for (int64_t r = 0; r < v[2].rows; ++r)
                for (int64_t c = 0; c < v[2].cols; ++c)
                    put(v[2], r, c, add(v[0].get(r, c), v[1].get(r, c)));
        } else {
            /* Opaque: each output cell a function of the op, its fixed parameters and everything
             * it reads (an operand it only writes is not read). */
            uint64_t h = tag(o.op);
            for (const auto& p : o.p)
                if (p.key != "M") h = mix(mix(h, tag(p.key + "=" + p.sval)), (uint64_t)p.ival);
            for (size_t k = 0; k < v.size(); ++k)
                if (!v[k].written || in(o.reads, is.opd[k].handle)) h = mix(h, fold(v[k].all()));
            for (size_t k = 0; k < v.size(); ++k)
                if (v[k].buf && v[k].written)
                    for (size_t i = 0; i < v[k].at.size(); ++i)
                        *v[k].at[i] = mix(mix(h, (uint64_t)k), (uint64_t)i);
        }
    }
    /* A buffer's first `rows` rows. */
    std::vector<uint64_t> rows_of(rad_buf h, int64_t rows) {
        RecOp none;
        return view(none, hyv4flash::brows(h, rows)).all();
    }
};

/* A drafter declared as the server's: `seqs` drafting sequences at most. */
struct DflyAt {
    MetaKV mk;
    RadBuilder b;
    int rc = 0;
    DflyAt(int depth, int world, int coupled, int64_t seqs, void (*encs)(RadBuilder*) = bf16_encs,
           MetaKV m = dfly_meta())
        : mk(std::move(m)) {
        encs(&b);
        RadBuildCtx ctx = spec_ctx(0, world, depth);
        ctx.max_seqs = seqs;
        ctx.draft_coupling = coupled;
        const std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, mk.meta(), &ctx); });
        if (rc != RAD_OK) fputs(err.c_str(), stderr);
    }
    const hyv4flash::Dfly& df() const { return hyv4flash::models[0]->df; }
    /* The query pass of `n` sequences at `blk` rows each, alone: what it reads of the trunk step
     * is whatever that left. */
    std::unique_ptr<RadCtx> query(int64_t n, int64_t blk, int world, Query** keep) {
        *keep = new Query(b, n, blk, blk - 1);
        auto c = std::make_unique<RadCtx>();
        c->b = &b;
        c->batch = &(*keep)->k->b;
        c->world = world;
        hyv4flash::step(c.get(), c->batch);
        return c;
    }
};
}  // namespace

/* D-21: DFly2.1's pass, stated from the modelled ops at every depth it serves (1..7), full block
 * and short, greedy and coupled:
 *
 *   fusion   x[j] += gate_j * f for j = 1, 2 from the fused row f before row 0's gate scales it;
 *            rows 3.. stay the block's embeddings
 *   round k  low = down(silu(gate(c)) * up(c)),  c = [hnorm(z[k]) | enorm(embed(prev))], z[k] the
 *            block's row k (the anchor's for k = 0); low scaled by element k of the slot scales;
 *            the head over z[k] itself; the shortlist over bf16(logits) + out(low)
 *
 * prev the anchor's token, then each proposal. */
TEST(dfly21_chain_rounds_compute_the_logit_correction_at_every_served_shape) {
    int64_t wrong = -1;
    auto run = [&](int depth, int coupled, int64_t n, int64_t blk) {
        wrong = -1;
        DflyAt d(depth, 1, coupled, 16, bf16_encs, dfly21_meta());
        REQUIRE_EQ(d.rc, RAD_OK);
        const auto& df = d.df();
        if (!df.served) fprintf(stderr, "    not served: %s\n", df.why.c_str());
        REQUIRE(df.served);
        REQUIRE(df.lc && df.fuse012 && df.aoff == 0);
        Query* qp = nullptr;
        auto c = d.query(n, blk, 1, &qp);
        std::unique_ptr<Query> hold(qp);
        if (!c->step_fail.empty()) fprintf(stderr, "%s\n", c->step_fail.c_str());
        REQUIRE(c->step_fail.empty());
        const int64_t rounds = depth - (df.block - blk), E = df.E, Vr = df.g.n_vocab;
        const RadBuilder& b = d.b;
        Replay rp(b);
        std::vector<uint64_t> Z, F, prev, low;
        for (int64_t s = 0; s < n; ++s) prev.push_back((uint64_t)qp->k->tok[(size_t)(s * blk)]);
        const uint64_t wh = Replay::tag("weight dfly.lc_hidden_norm.weight"),
                       we = Replay::tag("weight dfly.lc_embed_norm.weight"),
                       wg = Replay::tag("weight dfly.lc_gate.weight"),
                       wu = Replay::tag("weight dfly.lc_up.weight"),
                       wd = Replay::tag("weight dfly.lc_down.weight"),
                       wo = Replay::tag("weight dfly.lc_out.weight");
        int64_t heads = 0, slots = 0, adds = 0, shares = 0;
        bool gated = false, added = false;
        wrong = 0;
        for (const RecIssue& is : c->issues) {
            int64_t k = -1;
            for (int64_t i = 0; i < rounds; ++i) {
                const auto& st = df.steps[(size_t)i];
                if (is.op == st.op_head || is.op == st.op_slot || is.op == st.op_ladd ||
                    is.op == st.op_topk)
                    k = i;
            }
            const auto* st = k >= 0 ? &df.steps[(size_t)k] : nullptr;
            /* fusion rows 1, 2: read the fused row as its GEMM left it */
            for (int ji = 0; ji < 2; ++ji)
                if (is.op == df.op_fj[ji]) {
                    ++shares;
                    if (gated) ++wrong;
                    const Replay::View fu = rp.view(*b.op_of(is.op), is.opd[0]);
                    wrong += fu.all() != std::vector<uint64_t>(F.begin(), F.begin() + (long)(n * E));
                }
            if (is.op == df.op_fgate) gated = true;
            if (st && is.op == st->op_slot) {
                ++slots;
                /* the input: the correction's low-rank row, from the header's c. Under coupling a
                 * round past the first embeds the token mtp_couple_propose drew into `prev`, which
                 * the replay cannot know, so only the first round's is checked there. */
                const Replay::View lo = rp.view(*b.op_of(is.op), is.opd[0]);
                REQUIRE_EQ(lo.cols, df.CR);
                for (int64_t s = 0; s < n && (!coupled || k == 0); ++s) {
                    const size_t row = (size_t)((s * blk + k) * E);
                    const std::vector<uint64_t> z(Z.begin() + (long)row, Z.begin() + (long)(row + E));
                    std::vector<uint64_t> cc, pe, act;
                    for (int64_t j = 0; j < E; ++j) pe.push_back(Replay::embed(prev[(size_t)s], j));
                    for (int64_t j = 0; j < E; ++j) cc.push_back(Replay::linear("rmsnorm", wh, Replay::fold(z), j));
                    for (int64_t j = 0; j < E; ++j) cc.push_back(Replay::linear("rmsnorm", we, Replay::fold(pe), j));
                    for (int64_t j = 0; j < df.CIw; ++j)
                        act.push_back(Replay::silu_mul(Replay::linear("gemm_nt", wg, Replay::fold(cc), j),
                                                       Replay::linear("gemm_nt", wu, Replay::fold(cc), j)));
                    for (int64_t j = 0; j < df.CR; ++j)
                        wrong += lo.get(s, j) != Replay::linear("gemm_nt", wd, Replay::fold(act), j);
                }
                /* the scale: element k of the slot scales, alone */
                const RadOperand& w = is.opd[1];
                wrong += w.kind != RAD_OPK_WEIGHT || w.handle != df.c_slot || w.offset != k || w.rows != 1;
            }
            if (st && is.op == st->op_head) {
                ++heads;
                const Replay::View zr = rp.view(*b.op_of(is.op), is.opd[0]);
                REQUIRE_EQ(zr.rows, n);
                for (int64_t s = 0; s < n; ++s)
                    for (int64_t j = 0; j < E; ++j)
                        wrong += zr.get(s, j) != Z[(size_t)((s * blk + k) * E + j)];
            }
            if (st && is.op == st->op_ladd) {
                ++adds;
                added = true;
                const Replay::View dl = rp.view(*b.op_of(is.op), is.opd[1]);
                REQUIRE_EQ(dl.cols, Vr);
                for (int64_t s = 0; s < n; ++s) {
                    const std::vector<uint64_t> l(low.begin() + (long)(s * df.CR),
                                                  low.begin() + (long)((s + 1) * df.CR));
                    for (int64_t j = 0; j < Vr; ++j)
                        wrong += dl.get(s, j) != Replay::linear("gemm_nt", wo, Replay::fold(l), j);
                }
            }
            if (st && is.op == st->op_topk) {   /* the shortlist reads the corrected bf16 logits */
                wrong += !added || is.opd[0].handle != df.lbf;
                added = false;
            }
            rp.issue(is);
            if (is.op == df.p_fuse.op) F = rp.rows_of(df.fu, n);
            if (is.op == df.op_scatter) {   /* the block after the fusion */
                const std::vector<uint64_t> X = rp.rows_of(df.x, n * blk);
                for (int64_t s = 0; s < n; ++s)
                    for (int64_t j = 1; j < blk; ++j) {
                        const uint64_t tk = (uint64_t)qp->k->tok[(size_t)(s * blk + j)];
                        bool same = true;
                        for (int64_t cI = 0; cI < E; ++cI)
                            same = same && X[(size_t)((s * blk + j) * E + cI)] == Replay::embed(tk, cI);
                        wrong += j <= 2 ? same : !same;
                    }
            }
            if (is.op == (df.op_final_add ? df.op_final_add : df.op_final)) Z = rp.rows_of(df.z, n * blk);
            if (st && is.op == st->op_slot) low = rp.rows_of(df.cd, n);
            for (int64_t i = 0; i < rounds; ++i) {
                const auto& sti = df.steps[(size_t)i];
                if (is.op == sti.op_tok) {
                    const Replay::View t = rp.view(*b.op_of(is.op), is.opd[0]);
                    for (int64_t s = 0; s < n; ++s) prev[(size_t)s] = t.get(s, 0);
                }
            }
        }
        for (size_t i = 0; i < rp.bad.size() && i < 4; ++i) fprintf(stderr, "    replay: %s\n", rp.bad[i].c_str());
        CHECK_EQ(rp.bad.size(), (size_t)0);
        CHECK_EQ(heads, rounds);
        CHECK_EQ(slots, rounds);
        CHECK_EQ(adds, rounds);
        CHECK_EQ(shares, std::min<int64_t>(2, blk - 1));
    };
    for (int depth = 1; depth <= 7; ++depth)
        for (int coupled : { 0, 1 })
            for (int64_t n : { (int64_t)1, (int64_t)2, (int64_t)8 }) {
                run(depth, coupled, n, depth + 1);
                CHECK_EQ(wrong, (int64_t)0);
                if (depth >= 4) {
                    run(depth, coupled, n, 4);
                    CHECK_EQ(wrong, (int64_t)0);
                }
            }
}

/* D-21: DFly2.1 serves 1..min(slots, block - 1) proposals and DFly2 still 1..5; at two ranks the
 * correction splits (its MLP by rows and columns, its out by the head's vocabulary) and the pass
 * runs. */
TEST(dfly21_serves_up_to_its_slots_and_splits_over_two_ranks) {
    {
        DeclDfly d(8, dfly21_meta());
        CHECK(!d.df().served);
        CHECK(d.df().why.find("DFly2.1 has 7 correction slots") != std::string::npos);
    }
    {
        DeclDfly d(6);
        CHECK(!d.df().served);
        CHECK(d.df().why.find("DFly2 was trained at 5 proposals") != std::string::npos);
    }
    for (int coupled : { 0, 1 }) {
        DflyAt d(7, 2, coupled, 16, bf16_encs, dfly21_meta());
        REQUIRE_EQ(d.rc, RAD_OK);
        const auto& df = d.df();
        REQUIRE(df.served);
        CHECK_EQ(df.CIw, (int64_t)32);
        CHECK(df.op_ar_c != 0);
        for (int64_t n : { (int64_t)1, (int64_t)8 }) {
            Query* qp = nullptr;
            auto c = d.query(n, 8, 2, &qp);
            std::unique_ptr<Query> hold(qp);
            if (!c->step_fail.empty()) fprintf(stderr, "%s\n", c->step_fail.c_str());
            CHECK(c->step_fail.empty());
            int64_t merges = 0;
            for (const RecIssue& is : c->issues)
                for (const auto& st : df.steps) merges += is.op == st.op_merge;
            CHECK_EQ(merges, (int64_t)7);
        }
    }
}

/* D-21: DFly2.1's correction MLP read quantised, as the trunk's Lin reads it (gate and up int8 at
 * mini's K = 256; down's K is the 64-wide MLP, too narrow for a 128 group, so it stays bf16 here):
 * still served, and the pass runs at one and two ranks. */
void dfly21_i8_encs(RadBuilder* b) {
    bf16_encs(b);
    b->encs.insert(b->encs.begin(), { "dfly.lc_gate.weight", enc_i8(true) });
    b->encs.insert(b->encs.begin(), { "dfly.lc_up.weight", enc_i8(true) });
}
TEST(dfly21_reads_its_correction_quantised) {
    for (const int world : { 1, 2 }) {
        DflyAt d(7, world, 0, 16, dfly21_i8_encs, dfly21_meta());
        REQUIRE_EQ(d.rc, RAD_OK);
        const auto& df = d.df();
        if (!df.served) fprintf(stderr, "    not served: %s\n", df.why.c_str());
        REQUIRE(df.served);
        CHECK(df.c_g.q && df.c_u.q);
        CHECK(!df.c_d.q && !df.c_o.q);
        for (int64_t n : { (int64_t)1, (int64_t)8 })
            for (int64_t blk : { (int64_t)8, (int64_t)4 }) {
                Query* qp = nullptr;
                auto c = d.query(n, blk, world, &qp);
                std::unique_ptr<Query> hold(qp);
                if (!c->step_fail.empty()) fprintf(stderr, "%s\n", c->step_fail.c_str());
                CHECK(c->step_fail.empty());
            }
    }
}

/* D-01 (#87): a draft layer takes the trunk's fused producers wherever a loaded kernel library
 * serves them and the draft's linears read rotated int8 codes of the 128 group -- the norm of the
 * attention's input and the feed-forward's write their readers' codes, the q residual's norm writes
 * q_b's, the MLP's activation writes down's, the expansion keeps its gate and o_proj's quantiser,
 * the cache row's norm, key rotary and store are one launch, and the pass's last residual add folds
 * into the final norm -- so the layer issues nine fewer launches for the same bytes and the same
 * codes (docs/OPS.md states each byte-identical to the chain it replaces). A switch off, or a build
 * without an op, keeps the plain chain and the pass is lint clean either way. */
namespace {
/* D-01's container: every draft linear a fused producer feeds reads rotated int8 codes of the 128
 * group, q_lora and o_proj's input whole groups (the default 64 and 64 are not). */
void dfly_fused_encs(RadBuilder* b) {
    dfly_i8_encs(b);
    std::vector<std::pair<std::string, RadEncoding>> q;
    for (const char* n : { "attn_kv_a", "attn_q_b", "attn_output", "ffn_down" })
        q.push_back({ std::string("dfly.blk.0.") + n + ".weight", enc_i8(true) });
    b->encs.insert(b->encs.begin(), q.begin(), q.end());
}
MetaKV dfly_fused_meta() {
    MetaKV k = dfly_meta(1, true, 256);
    k.set("q_lora_rank", "128");       /* q_b's K is whole 128 groups */
    k.set("kv_lora_rank", "40");       /* so kv_a's 40 + 8 columns are int8 rows of 16s */
    return k;
}
/* The switches a case turns off, restored when it ends. */
struct DflyOff {
    std::vector<const char*> set;
    explicit DflyOff(std::initializer_list<std::pair<const char*, const char*>> kv) {
        for (const auto& p : kv) {
            setenv(p.first, p.second, 1);
            set.push_back(p.first);
        }
    }
    ~DflyOff() { for (const char* k : set) unsetenv(k); }
};
/* One query pass over D-01's container: every draft op's issue count, and the layer's launch count
 * (its first norm through its last add/norm, so the trunk's launches do not enter it). */
struct DflyIssues {
    std::map<std::string, int> n;
    int64_t launches = 0;
};
}  // namespace
/* §3.2 / P-09: a dense trunk step clears the snapshot's counts with the one fill over the
 * plane, and a selecting single-span step writes the selection into the plane itself: the
 * attention reads it from the layer's window, and no copy launch runs in between. */
TEST(the_trunk_writes_its_selection_into_the_snapshot_and_clears_it_on_a_dense_step) {
    DeclDfly d;
    REQUIRE_EQ(d.rc, RAD_OK);
    const auto& m = *hyv4flash::models[0];
    const auto& sn = m.df.snap[0];
    for (int dense = 0; dense < 2; ++dense) {
        auto k = kit(d.b, { 1 }, {});
        if (dense) { k->pos[0] = 5; k->used[0] = 6; k->ctxl[0] = 5; k->b.max_ctx_len = 6; }
        k->b.positions_h = k->pos.data();
        RadCtx c{ .b = &d.b, .batch = &k->b };
        hyv4flash::step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(d.b, &c);
        size_t sel = SIZE_MAX, cp = SIZE_MAX, zero = SIZE_MAX, attn = SIZE_MAX;
        int cps = 0, zeros = 0;
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const rad_op op = c.issues[i].op;
            if (op == m.layers[2].ix.op_select && sel == SIZE_MAX) sel = i;
            if (op == m.df.op_sel) { cp = i; ++cps; }
            if (op == m.df.op_zero) { zero = i; ++zeros; }
            if ((op == m.layers[2].attn.op_sel || op == m.layers[2].attn.op_paged) &&
                attn == SIZE_MAX)
                attn = i;
        }
        REQUIRE(attn != SIZE_MAX);
        /* The copy is never issued on a step that writes in place, and the fill runs once a
         * step for the whole plane, never once a layer. */
        CHECK_EQ(cps, 0);
        if (dense) {
            CHECK(zero != SIZE_MAX && zero < attn);
            CHECK_EQ(zeros, 1);
            CHECK_EQ(sel, SIZE_MAX);
        } else {
            CHECK(sel != SIZE_MAX && sel < attn);
            CHECK_EQ(zero, SIZE_MAX);
            /* qsa_select wrote the plane's window for this layer, and the attention reads the
             * selection from there. */
            CHECK_EQ((rad_buf)c.issues[sel].opd[5].handle, m.df.snap_sel);
            CHECK_EQ((rad_buf)c.issues[sel].opd[6].handle, m.df.snap_nsel);
            CHECK_EQ(c.issues[sel].opd[5].offset, sn.base * m.s.ix_group_topk);
            CHECK_EQ(c.issues[sel].opd[6].offset, sn.base);
            CHECK_EQ((rad_buf)c.issues[attn].opd[3].handle, m.df.snap_sel);
            CHECK_EQ(c.issues[attn].opd[3].offset, sn.base * m.s.ix_group_topk);
        }
    }
}

/* P-09: with taps on, the in-place step still refreshes the tap's group ids in the snapshot (the
 * drafter's tap table reads them): only the ids are copied, the selection itself is not. */
TEST(the_in_place_snapshot_step_still_copies_the_tap_group_ids) {
    setenv("RADIANCE_HY4_TAPS", "1", 1);
    {
        DeclDfly d;
        REQUIRE_EQ(d.rc, RAD_OK);
        const auto& m = *hyv4flash::models[0];
        const auto& sn = m.df.snap[0];
        REQUIRE(m.df.op_ids != 0);
        auto k = kit(d.b, { 1 }, {});
        k->b.positions_h = k->pos.data();
        RadCtx c{ .b = &d.b, .batch = &k->b };
        hyv4flash::step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(d.b, &c);
        size_t tap = SIZE_MAX, ids = SIZE_MAX;
        int cps = 0;
        for (size_t i = 0; i < c.issues.size(); ++i) {
            const rad_op op = c.issues[i].op;
            if (op == m.layers[2].ix.op_tap_select && tap == SIZE_MAX) tap = i;
            if (op == m.df.op_sel) ++cps;
            if (op == m.df.op_ids && ids == SIZE_MAX) ids = i;
        }
        REQUIRE(tap != SIZE_MAX && ids != SIZE_MAX);
        CHECK(tap < ids);
        CHECK_EQ(cps, 0);
        CHECK_EQ((rad_buf)c.issues[ids].opd[1].handle, m.df.snap_ids);
        CHECK_EQ(c.issues[ids].opd[1].offset, sn.base * m.s.ix_group_topk);
    }
    unsetenv("RADIANCE_HY4_TAPS");
}

/* P-09: a streamed group keeps the copy: its kv_resolve rewrites the wire selection in place,
 * so the snapshot is still taken between the selection and the attention — now at the layer's
 * window in the plane, and the attention keeps reading the wire. */
TEST(a_streamed_sparse_group_keeps_the_snapshot_copy_at_the_layer_window) {
    DeclDfly d;
    REQUIRE_EQ(d.rc, RAD_OK);
    const auto& m = *hyv4flash::models[0];
    const auto& sn = m.df.snap[0];
    const int64_t blocks = 64, slots = 16, bbytes = 320;
    std::vector<uint8_t> host((size_t)(blocks * bbytes * 3));
    std::vector<int32_t> res((size_t)(blocks * 3)), slot_block((size_t)(slots * 3)),
        slot_state((size_t)(slots * 6)), ctl(16);
    RadKVStream st{};
    st.host = host.data(); st.res = res.data(); st.slot_block = slot_block.data();
    st.slot_state = slot_state.data(); st.ctl = ctl.data(); st.block_bytes = bbytes;
    st.host_layer_stride = bbytes * blocks; st.slots = slots; st.host_bytes = (int64_t)host.size();
    auto k = kit(d.b, { 1 }, {});
    k->b.positions_h = k->pos.data();
    k->kv[(size_t)m.kv_sparse - 1].stream = &st;
    RadCtx c{ .b = &d.b, .batch = &k->b };
    hyv4flash::step(&c, &k->b);
    if (!c.step_fail.empty()) fprintf(stderr, "%s\n", c.step_fail.c_str());
    CHECK(c.step_fail.empty());
    CHECK_LINT(d.b, &c);
    size_t sel = SIZE_MAX, cp = SIZE_MAX, attn = SIZE_MAX;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const rad_op op = c.issues[i].op;
        if (op == m.layers[2].ix.op_select && sel == SIZE_MAX) sel = i;
        if (op == m.df.op_sel) cp = i;
        if (op == m.layers[2].attn.op_sel && attn == SIZE_MAX) attn = i;
    }
    REQUIRE(sel != SIZE_MAX && cp != SIZE_MAX && attn != SIZE_MAX);
    CHECK(sel < cp && cp < attn);
    CHECK_EQ((rad_buf)c.issues[cp].opd[0].handle, m.iw.sel);        /* src: the wire */
    CHECK_EQ((rad_buf)c.issues[cp].opd[1].handle, m.df.snap_sel);   /* dst: the layer's window */
    CHECK_EQ(c.issues[cp].opd[1].offset, sn.base * m.s.ix_group_topk);
    CHECK_EQ((rad_buf)c.issues[attn].opd[3].handle, m.iw.sel);      /* the attention: the wire */
}

/* Under streaming (WP14) the query pass resolves its table between the draft rows' store and the
 * attention, with dfly_sel's entry count, as the trunk resolves its selection. */
TEST(a_streamed_sparse_group_resolves_the_draft_table_too) {
    DeclDfly d;
    REQUIRE_EQ(d.rc, RAD_OK);
    const auto& m = *hyv4flash::models[0];
    const auto& L = m.df.lay[0];
    REQUIRE(L.op_resolve != 0);
    REQUIRE(L.op_store_stream != 0);
    const int64_t blocks = 64, slots = 16, bbytes = 320;
    std::vector<uint8_t> host((size_t)(blocks * bbytes * 3));
    std::vector<int32_t> res((size_t)(blocks * 3)), slot_block((size_t)(slots * 3)),
        slot_state((size_t)(slots * 6)), ctl(16);
    RadKVStream st{};
    st.host = host.data(); st.res = res.data(); st.slot_block = slot_block.data();
    st.slot_state = slot_state.data(); st.ctl = ctl.data(); st.block_bytes = bbytes;
    st.host_layer_stride = bbytes * blocks; st.slots = slots; st.host_bytes = (int64_t)host.size();
    Query qp(d.b, 1, 6, 5);
    qp.k->kv[(size_t)m.kv_sparse - 1].stream = &st;
    RadCtx c{ .b = &d.b, .batch = &qp.k->b };
    hyv4flash::step(&c, &qp.k->b);
    if (!c.step_fail.empty()) fprintf(stderr, "%s\n", c.step_fail.c_str());
    CHECK(c.step_fail.empty());
    CHECK_LINT(d.b, &c);
    size_t store = SIZE_MAX, res_i = SIZE_MAX, attn = SIZE_MAX, plain = SIZE_MAX;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const rad_op op = c.issues[i].op;
        if (op == L.op_store_stream) store = i;
        if (op == L.op_store) plain = i;
        if (op == L.op_resolve) res_i = i;
        if (op == L.op_attn) attn = i;
    }
    REQUIRE(store != SIZE_MAX && res_i != SIZE_MAX && attn != SIZE_MAX);
    CHECK(store < res_i && res_i < attn);
    CHECK_EQ(plain, SIZE_MAX);
    CHECK_EQ(c.issues[res_i].opd[0].handle, L.tab);
    CHECK_EQ(c.issues[res_i].opd[1].handle, L.cnt);
}

/* §2: what the drafter cannot serve declares the manifest, names the reason, and declares no
 * drafter (prompt lookup remains). */
TEST(dfly2_configurations_it_cannot_serve_are_refused_by_name) {
    struct Case { const char* key; const char* val; const char* says; int depth; int world; };
    const Case cases[] = {
        { "dfly_mask_token_id", "320", "outside the vocabulary", 5, 1 },
        { "dfly_mask_token_id", "-1", "outside the vocabulary", 5, 1 },
        { "dfly_target_kv_layers", "1", "not a sparse layer", 5, 1 },          /* sliding */
        { "dfly_target_index_layer", "0", "not a sparse layer", 5, 1 },
        { "dfly_target_index_topk", "2048", "group_topk * ratio", 5, 1 },
        { "dfly_context_local_window", "4", "local window", 5, 1 },
        { nullptr, nullptr, "trained at 5 proposals", 6, 1 },
    };
    for (const Case& cs : cases) {
        MetaKV m = dfly_meta();
        if (cs.key) m.set(cs.key, cs.val);
        DeclDfly d(cs.depth, m, cs.world);
        REQUIRE_EQ(d.rc, RAD_OK);
        if (d.err.find(cs.says) == std::string::npos) fprintf(stderr, "%s: %s\n", cs.says, d.err.c_str());
        CHECK(d.err.find(cs.says) != std::string::npos);
        CHECK_EQ(d.b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK_EQ(count_op(d.b, "dfly_sel"), 0);
        CHECK(find_w(d.b, "dfly.fusion.weight") != nullptr);
    }
    /* TP: a draft MLP width that does not split over the ranks (the checkpoint's, 191 here). */
    {
        MetaKV m = dfly_meta();
        RadBuilder b;
        bf16_encs(&b);
        b.encs.push_back({ "dfly.blk.0.ffn_down", rad_enc_plain(RAD_BF16) });
        b.shapes["dfly.blk.0.ffn_down.weight"] = { 128, 191 };
        RadBuildCtx ctx = spec_ctx(0, 2, 5);
        int rc = 0;
        const std::string err = stderr_of([&] { rc = hyv4flash::declare(&b, m.meta(), &ctx); });
        REQUIRE_EQ(rc, RAD_OK);
        CHECK(err.find("does not split evenly over the ranks") != std::string::npos);
        CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_NONE);
        CHECK_EQ(count_op(b, "dfly_sel"), 0);
        const RecWeight* dn = find_w(b, "dfly.blk.0.ffn_down.weight");
        REQUIRE(dn != nullptr);
        CHECK_EQ(dn->d.shard, (int)RAD_SHARD_NONE);   /* declared whole */
        CHECK_EQ(dn->d.shape[1], (int64_t)191);
    }
    /* Two draft layers over one cache layer: duplicate Lkv. */
    MetaKV two = dfly_meta(2);
    DeclDfly d(5, two);
    REQUIRE_EQ(d.rc, RAD_OK);
    CHECK(d.err.find("names layer 2 twice") != std::string::npos);
    /* RADIANCE_HY4_DFLY=0: prompt lookup alone, as --spec-ngram needs. */
    setenv("RADIANCE_HY4_DFLY", "0", 1);
    DeclDfly off;
    unsetenv("RADIANCE_HY4_DFLY");
    CHECK_EQ(off.b.drafter.kind, (int)RAD_DRAFT_NONE);
}

/* §3.6 (WP13.6): at 2 and 4 ranks the draft splits as the trunk's sparse layers -- whole heads a
 * rank in q_b, kv_b, the gate and the sinks (rows) and the output projection (columns), the MLP's
 * width (gate_up's rows of each half, down's columns), the correction's gate and up by their rows
 * and its down by columns (one exact reduction of the chain's delta a step, before the residual),
 * everything else whole -- its ops run this rank's heads and width, each layer reduces twice
 * (o_proj, the MLP) exactly before the norm or residual that reads the sum, and each chain step
 * ranks this rank's vocabulary shard (global ids, the pair plane), gathers every rank's pairs and
 * merges; one engine step lint clean on every rank. At one rank none of the three TP ops is
 * declared and the weights are whole and unsharded. */
TEST(dfly2_at_tp_splits_heads_and_width_and_merges_the_vocabulary_shards) {
    struct Want { const char* name; int shard; int dim; };
    const Want wants[] = {
        { "dfly.blk.0.attn_q_b.weight", RAD_SHARD_ROW, 0 },
        { "dfly.blk.0.attn_kv_b.weight", RAD_SHARD_ROW, 0 },
        { "dfly.blk.0.attn_gate.weight", RAD_SHARD_ROW, 0 },
        { "dfly.blk.0.attn_sinks.weight", RAD_SHARD_ROW, 0 },
        { "dfly.blk.0.attn_output.weight", RAD_SHARD_COL, 1 },
        { "dfly.blk.0.ffn_gate_up.weight", RAD_SHARD_ROW, 0 },
        { "dfly.blk.0.ffn_down.weight", RAD_SHARD_COL, 1 },
        { "dfly.blk.0.attn_q_a.weight", RAD_SHARD_NONE, -1 },
        { "dfly.blk.0.attn_kv_a.weight", RAD_SHARD_NONE, -1 },
        { "dfly.blk.0.attn_norm.weight", RAD_SHARD_NONE, -1 },
        { "dfly.fusion.weight", RAD_SHARD_NONE, -1 },
        { "dfly.correct_gate.weight", RAD_SHARD_ROW, 0 },
        { "dfly.correct_up.weight", RAD_SHARD_ROW, 0 },
        { "dfly.correct_down.weight", RAD_SHARD_COL, 1 },
    };
    for (const bool wide : { false, true }) {
        DeclDfly one(5, dfly_meta(1, wide));
        REQUIRE_EQ(one.rc, RAD_OK);
        REQUIRE_EQ(one.b.drafter.kind, (int)RAD_DRAFT_BLOCK);
        CHECK_EQ(count_op(one.b, "all_gather"), 0);
        CHECK_EQ(count_op(one.b, "row_topk_merge"), 0);
        std::map<std::string, RadWeightDecl> whole;
        for (const auto& w : one.b.weights)
            if (w.name.rfind("dfly.", 0) == 0) {
                whole[w.name] = w.d;
                CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                CHECK_EQ(w.d.n_row_parts, 0);
            }
        const int64_t H = wide ? 4 : 2, ff = one.df().ff;
        CHECK(one.df().op_ar_o == 0 && one.df().op_ar_y == 0 && one.df().op_ar_c == 0);
        for (int world : { 2, 4 }) {
            if (!wide && world == 4) continue;   /* mini's 2 sparse heads */
            for (int rank = 0; rank < world; ++rank) {
                DeclDfly d(5, dfly_meta(1, wide), world, rank);
                REQUIRE_EQ(d.rc, RAD_OK);
                if (!d.df().served) fprintf(stderr, "world %d: %s\n", world, d.df().why.c_str());
                REQUIRE_EQ(d.b.drafter.kind, (int)RAD_DRAFT_BLOCK);
                RadBuilder& b = d.b;
                for (const Want& wt : wants) {
                    const RecWeight* w = find_w(b, wt.name);
                    REQUIRE(w != nullptr);
                    const RadWeightDecl& o = whole[wt.name];
                    CHECK_EQ(w->d.shard, wt.shard);
                    CHECK_EQ(w->d.access, (int)RAD_ACCESS_PER_TOKEN);
                    for (uint32_t k = 0; k < o.rank; ++k)
                        CHECK_EQ(w->d.shape[k], (int)k == wt.dim ? o.shape[k] / world : o.shape[k]);
                }
                const RecWeight* gu = find_w(b, "dfly.blk.0.ffn_gate_up.weight");
                CHECK_EQ(gu->d.n_row_parts, 2);
                CHECK_EQ(gu->d.row_parts[0], ff / world);
                CHECK_EQ(gu->d.row_parts[1], ff / world);
                const auto& df = d.df();
                const auto& L = df.lay[0];
                CHECK_EQ(pint(b.op_of(L.op_attn), "heads"), H / world);
                CHECK_EQ(pint(b.op_of(L.p_qb.op), "N"), H / world * 32);
                CHECK_EQ(pint(b.op_of(L.p_gu.op), "N"), 2 * ff / world);
                CHECK_EQ(pint(b.op_of(L.p_down.op), "K"), ff / world);
                CHECK_EQ(pint(b.op_of(df.steps[0].op_head), "n_vocab"), 320 / world);
                CHECK_EQ(pint(b.op_of(df.steps[0].op_ctopk), "vocab_off"), 320 / world * rank);
                /* The correction's three linears are this rank's width too, and its down's partial
                 * sum is reduced exactly before the residual and the proposal law read it. */
                CHECK_EQ(pint(b.op_of(df.c_g.op), "N"), df.E / world);
                CHECK_EQ(pint(b.op_of(df.c_g.op), "K"), 2 * df.E);
                CHECK_EQ(pint(b.op_of(df.c_u.op), "N"), df.E / world);
                CHECK_EQ(pint(b.op_of(df.c_u.op), "K"), 2 * df.E);
                CHECK_EQ(pint(b.op_of(df.c_d.op), "N"), df.E);
                CHECK_EQ(pint(b.op_of(df.c_d.op), "K"), df.E / world);
                CHECK_EQ(pint(b.op_of(df.steps[0].op_silu), "n"), df.E / world);
                /* The chain's buffers are this rank's slice too: gate and up rows, the down's K. */
                const RecBuf* bg = find_b(b, "dfly.chain_gate");
                const RecBuf* bu = find_b(b, "dfly.chain_up");
                const RecBuf* bgu = find_b(b, "dfly.chain_gate_up");
                const RecBuf* ba = find_b(b, "dfly.chain_act");
                REQUIRE(bg && bu && bgu && ba);
                CHECK_EQ(bg->d.shape[1], df.E / world);
                CHECK_EQ(bu->d.shape[1], df.E / world);
                CHECK_EQ(bgu->d.shape[1], 2 * df.E / world);
                CHECK_EQ(ba->d.shape[1], df.E / world);
                CHECK(df.op_ar_c != 0);
                CHECK_EQ(pint(b.op_of(df.op_ar_c), "exact"), 1);
                for (const auto& st : df.steps) CHECK(st.op_gather != 0 && st.op_merge != 0);
                CHECK(df.op_ar_o != 0 && df.op_ar_y != 0 && df.op_ar_o != df.op_ar_y);
                /* One engine step: the trunk step, the empty context pass, the query pass. */
                auto trunk = kit(b, std::vector<int>(2, 6), {});
                trunk->b.positions_h = trunk->pos.data();
                auto ctxp = context_pass(b, *trunk);
                Query qp(b, 2, 6, 5);
                auto ps = run_passes(b, hyv4flash::step, { trunk.get(), ctxp.get(), qp.k.get() }, rank,
                                     world);
                CHECK_PASSES(b, ps);
                CHECK_EQ(ps[1]->issues.size(), (size_t)0);
                int ar = 0, ga = 0, me = 0, tk = 0, arc = 0;
                size_t i_out = SIZE_MAX, i_ar = SIZE_MAX, i_post = SIZE_MAX, i_down = SIZE_MAX,
                       i_ar2 = SIZE_MAX, i_add2 = SIZE_MAX;
                std::vector<size_t> chain;
                const auto& is = ps[2]->issues;
                for (size_t i = 0; i < is.size(); ++i) {
                    const rad_op op = is[i].op;
                    if (op == df.op_ar_o || op == df.op_ar_y) ++ar;
                    if (op == df.op_ar_c) ++arc;
                    bool add = false;
                    for (const auto& st : df.steps) {
                        ga += op == st.op_gather;
                        me += op == st.op_merge;
                        add = add || op == st.op_add;
                    }
                    if (op == df.c_d.op || op == df.op_ar_c || add) chain.push_back(i);
                    if (op == df.steps[0].op_ctopk) ++tk;
                    if (op == L.p_out.op) i_out = i;
                    if (op == df.op_ar_o) i_ar = i;
                    if (op == L.op_post || (op == L.op_add1 && i_post == SIZE_MAX)) i_post = std::min(i_post, i);
                    if (op == L.p_down.op) i_down = i;
                    if (op == df.op_ar_y) i_ar2 = i;
                    if (op == L.op_add2) i_add2 = i;
                }
                CHECK_EQ(ar, 2);
                CHECK_EQ(arc, 5);
                REQUIRE_EQ(chain.size(), (size_t)15);
                for (int r = 0; r < 5; ++r) {
                    CHECK_EQ(is[chain[3 * r]].op, df.c_d.op);
                    CHECK_EQ(is[chain[3 * r + 1]].op, df.op_ar_c);
                    CHECK_EQ(is[chain[3 * r + 2]].op, df.steps[r].op_add);
                    CHECK_EQ(is[chain[3 * r + 1]].n, 2 * df.E);
                }
                CHECK_EQ(ga, 5);
                CHECK_EQ(me, 5);
                CHECK_EQ(tk, 1);
                CHECK(i_out < i_ar && i_ar < i_post);
                CHECK(i_down < i_ar2 && i_ar2 < i_add2);
                /* Exact reductions, in place over the draft's own buffers. */
                for (rad_op op : { df.op_ar_o, df.op_ar_y, df.op_ar_c })
                    CHECK_EQ(pint(b.op_of(op), "exact"), 1);
            }
        }
    }
}

/* The core records draft passes too: their ops do not depend on the context, so the key is fixed
 * a kind (the context pass and the query pass apart). */
TEST(the_draft_passes_carry_their_own_pass_keys) {
    DeclDfly d;
    REQUIRE_EQ(d.rc, RAD_OK);
    auto trunk = kit(d.b, { 1 }, {});
    auto ctxp = context_pass(d.b, *trunk);
    Query qp(d.b, 1, 6, 5);
    RadCtx c1{ .b = &d.b, .batch = &ctxp->b }, c2{ .b = &d.b, .batch = &qp.k->b };
    const uint64_t kc = hyv4flash::pass_key(&c1, &ctxp->b, nullptr);
    const uint64_t kq = hyv4flash::pass_key(&c2, &qp.k->b, nullptr);
    CHECK(kc != 0 && kq != 0 && kc != kq);
    qp.k->b.max_ctx_len = 4000;
    CHECK_EQ(hyv4flash::pass_key(&c2, &qp.k->b, nullptr), kq);
}

/* The debug taps of a query pass: the reference's dump keys (ref/dfly_ref.py), PERSIST, and the
 * trunk's rotated key part (dbg.attn_kv_rope.<l>, every layer). */
TEST(the_dfly2_taps_are_the_references_keys) {
    setenv("RADIANCE_HY4_TAPS", "1", 1);
    DeclDfly d;
    unsetenv("RADIANCE_HY4_TAPS");
    REQUIRE_EQ(d.rc, RAD_OK);
    const char* names[] = { "dbg.dfly.embed", "dbg.dfly.fused", "dbg.dfly.final", "dbg.dfly.tokens",
                            "dbg.dfly.attn_in_norm.0", "dbg.dfly.attn_q_resid.0",
                            "dbg.dfly.attn_kv_row.0", "dbg.dfly.attn_gate_logits.0",
                            "dbg.dfly.attn_o_proj.0", "dbg.dfly.attn_out.0", "dbg.dfly.resid_mid.0",
                            "dbg.dfly.ffn_in_norm.0", "dbg.dfly.mlp_out.0", "dbg.dfly.resid.0",
                            "dbg.dfly.sel_ids.0", "dbg.dfly.len.0", "dbg.dfly.corrected.4",
                            "dbg.dfly.logits.0", "dbg.dfly.cand_idx.4", "dbg.dfly.cand_val.0",
                            "dbg.dfly.slot", "dbg.dfly.pos", "dbg.dfly.anchor",
                            "dbg.attn_kv_rope.0", "dbg.attn_kv_rope.1", "dbg.attn_kv_rope.2" };
    for (const char* n : names) {
        const RecBuf* bb = find_b(d.b, n);
        if (!bb) fprintf(stderr, "missing %s\n", n);
        REQUIRE(bb != nullptr);
        CHECK_EQ(bb->d.kind, (int)RAD_BUF_PERSIST);
    }
    auto trunk = kit(d.b, { 6, 6 }, {});
    trunk->b.positions_h = trunk->pos.data();
    auto ctxp = context_pass(d.b, *trunk);
    Query qp(d.b, 2, 6, 5);
    auto ps = run_passes(d.b, hyv4flash::step, { trunk.get(), ctxp.get(), qp.k.get() });
    for (const auto& c : ps) CHECK(c->step_fail.empty());
    CHECK_LINT(d.b, ps[0].get(), ps[1].get(), ps[2].get());
}

RAD_TEST_MAIN()

/* P-11b. The buffer plan charges a transient the whole program when no op of the declared list
 * names it (core/build/rad_bufplan.cpp; `radiance --debug-graph` prints the ones it counts, with
 * the bytes), so each of them is arena the engine holds and never reads. The merge base's plan
 * charged fifteen of them at TP2/2048; five are gone with this change -- the dense MLP's bf16
 * product plane and the shared expert's, both declared now by the first layer that takes the
 * unfused pair, and the Engram round trip's three, declared now by the first layer whose table is
 * bf16 -- and the list below is what is left, a reason each, so a new plane no op names fails this
 * test by its name.
 *   moe.expert_ff.q / .s -- the routed arm's E4M3 product codes. An int8 arm's fused SwiGLU writes
 *       the rotated int8 pair the down projection reads, so no op names them; MoeFP8's own rule
 *       does ask for them (down_codebook_fp8 / down_supported,
 *       arch/common/rad_block_moe_fp8.h), the mixed IQR-gate_up-behind-a-w6-down recipe with them.
 *   moe.expert_ff -- the routed arm's bf16 product. The rig's dump names it (48 MiB at TP2/2048, 96
 *       at TP4/8192): there the fused gated quantiser serves the expert gate and nothing reads the
 *       plane. No plan of this fixture reaches that form -- at this geometry `silu_mul` is still
 *       declared for the arm -- so the product is in none of the lists below. It stays in the arena
 *       either way: MoeFP8::declare refuses a wire without it (the two tests of
 *       quantised_experts_are_served_clamped), which is why this PR hands over the planes the arch
 *       can place and not this one.
 *   moe.latent.q / .s -- the same for the latent linear: the gather's output is read as the rotated
 *       int8 pair, and MoeFP8::declare refuses a wire whose latent carries no codes at all.
 *   ix.stage -- the indexer stages a closing group's raw keys through it, and the step issues that
 *       path only where the library does not serve the fused key side (qsa_work_pool_tail).
 * The sampler's four candidate planes are arena for the whole program for the same reason, but the
 * sampler declares its ops with no operand lists at all (core/sample/sampler.cpp), so this builder
 * never sees them; making the plan name them is a core change. */
namespace {

std::string dead_join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& n : v) s += n + " ";
    return s;
}

/* The plan's own rule: a transient no op of the declared list reads or writes. */
std::vector<std::string> unused_transients(const RadBuilder& b) {
    std::vector<std::string> dead;
    for (size_t i = 0; i < b.bufs.size(); ++i) {
        if ((int)b.bufs[i].d.kind != (int)RAD_BUF_TRANSIENT) continue;
        const rad_buf h = (rad_buf)(i + 1);
        bool used = false;
        for (const auto& o : b.ops)
            if (in(o.reads, h) || in(o.writes, h)) { used = true; break; }
        if (!used) dead.push_back(b.bufs[i].name);
    }
    std::sort(dead.begin(), dead.end());
    return dead;
}

/* How many buffers of the plan carry this name. The builder refuses a duplicate, so the answer is
 * 0 or 1: the count is how the Engram test says two layers share one trio instead of each
 * declaring its own, and how the P-11b test says a plane is not in the plan at all. */
int count_buf(const RadBuilder& b, const char* name) {
    int n = 0;
    for (const auto& r : b.bufs) n += r.name == name;
    return n;
}

/* Whether some declared op reads or writes the buffer of this name: charged and used is a plane the
 * step runs through, charged and unnamed is the arena this card is about. */
bool named_by_op(const RadBuilder& b, const char* name) {
    for (size_t i = 0; i < b.bufs.size(); ++i) {
        if (b.bufs[i].name != name) continue;
        const rad_buf h = (rad_buf)(i + 1);
        for (const auto& o : b.ops)
            if (in(o.reads, h) || in(o.writes, h)) return true;
        return false;
    }
    return false;
}

/* The bytes the plan of this test charges for nothing: a plane the list allows must not grow into a
 * wider one behind the same name, so the lint reads the bytes too. */
int64_t dead_bytes(const RadBuilder& b) {
    int64_t n = 0;
    for (size_t i = 0; i < b.bufs.size(); ++i) {
        const RadBufDecl& d = b.bufs[i].d;
        if ((int)d.kind != (int)RAD_BUF_TRANSIENT) continue;
        const rad_buf h = (rad_buf)(i + 1);
        bool used = false;
        for (const auto& o : b.ops)
            if (in(o.reads, h) || in(o.writes, h)) { used = true; break; }
        if (used) continue;
        int64_t numel = 1;
        for (uint32_t r = 0; r < d.rank; ++r) numel *= d.shape[r];
        n += rad_dtype_bytes(d.dtype, numel);
    }
    return n;
}

/* The served u3's shape (the recipe of /models/hy4-flash-iqr-v4-u3.rad): the trunk's linears and both
 * experts' under the rotated computed trellis, and the Engram table stored as E4M3 rows so its rows
 * take no round trip. This is the plan the card-less dump of the served model was read from. */
void served_u3_encs(RadBuilder* b) {
    int8_trunk_encs(b);
    const RadEncoding iqr = enc_trellis(RAD_U4, true);
    for (auto& e : b->encs)
        if (e.first == "ffn_gate_up_exps" || e.first == "ffn_down_exps" ||
            e.first == "ffn_gate_up." || e.first == "ffn_down." ||
            e.first == "ffn_gate_up_shexp" || e.first == "ffn_down_shexp" ||
            e.first == "ffn_latent_in" || e.first == "ffn_latent_out")
            e.second = iqr;
    b->encs.insert(b->encs.begin(), { { "engram_table", rad_enc_affine(RAD_F8E4M3, RAD_F32, 1, 0) },
                                      { "engram_mult", rad_enc_plain(RAD_I64) } });
}

}  // namespace

