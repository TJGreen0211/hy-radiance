/* helper_alone_test.cpp -- E-01h: a pass the expert helper does not serve, on a layer whose band
 * the rank keeps no copy of, fails its step.
 *
 * With MoveUnit::helper_only units the rank's weights for them point at a zeroed region, so a pass
 * that kept the band (no drop mask: more rows than the links serve, or lane 1) would compute zeros
 * in their place. rad_helper_mask refuses it instead (Ctx::helper_mask_or_fail). A pass the link
 * serves takes the mask as before, and a layer with every band unit copied keeps the old rule (no
 * mask, no failure). The Program is built by hand with no ops, as issue_div_test builds its own.
 */
#include "rad_test.h"

#include "device/device.h"
#include "runtime/ctx.h"

#include <functional>
#include <string>
#include <vector>

using rad::Ctx;
using rad::CtxDesc;
using rad::Program;

namespace {

std::function<void(Ctx&)> g_body;
void trampoline(RadCtx* c, const RadBatch*) { if (g_body) g_body(*static_cast<Ctx*>(c)); }

struct Fixture {
    Program  P;
    Ctx      ctx;
    RadBatch batch{};
    uint32_t mask[2 * 2 * 16] = {};   /* [band | tall][2 layers][16 words] */

    int start() {
        P.meta.n_layers = 2;
        P.arena_bytes = 8192;
        P.scratch_bytes = 0;
        P.weights.resize(1);
        P.buffers.resize(1);
        P.ops.resize(1);
        CtxDesc d;
        d.program = &P;
        d.rank = 0;
        d.world_size = 1;
        d.arch_step = trampoline;
        const int rc = ctx.init(d);
        if (rc < 0) return rc;
        ctx.helper_band(mask, 2, 16);
        return RAD_OK;
    }
    int step(const std::function<void(Ctx&)>& body) {
        batch.phase = RAD_PHASE_DECODE;
        batch.n_tok = 1;
        batch.n_seq = 1;
        g_body = body;
        const int s = ctx.run_step(&batch);
        g_body = nullptr;
        return s;
    }
};

}  /* namespace */

TEST(an_unserved_pass_on_a_layer_the_helper_holds_alone_fails_its_step) {
    Fixture f;
    REQUIRE_EQ(f.start(), RAD_OK);
    f.ctx.helper_alone({ 1, 0 });   /* layer 0 has helper-only units, layer 1 none */

    /* Served passes take the mask; on layer 1 an unserved one keeps the band, as before E-01h. */
    CHECK_OK(f.step([&](Ctx& c) {
        CHECK(rad_helper_mask(&c, 0, 8) == f.mask);
        CHECK(rad_helper_mask(&c, 0, 64) == f.mask);
        CHECK(rad_helper_mask(&c, 1, 100) == nullptr);
    }));

    /* No tall link (helper_tall 0): 100 rows on layer 0 is unserved, and refused. */
    int st = RAD_OK;
    const std::string log = stderr_of([&] {
        st = f.step([&](Ctx& c) { CHECK(rad_helper_mask(&c, 0, 100) == nullptr); });
    });
    CHECK_EQ(st, RAD_E_STATE);
    CHECK(has(f.ctx.step_error(), "keeps no copy"));
    CHECK(has(log, "layer 0"));

    /* With the tall link (mode 2, 4096 rows) the same pass takes the tall half of the mask; past
     * its rows it is refused again. */
    f.ctx.helper_tall(2, 4096);
    CHECK_OK(f.step([&](Ctx& c) { CHECK(rad_helper_mask(&c, 0, 100) == f.mask + 2 * 16); }));
    st = f.step([&](Ctx& c) { (void)rad_helper_mask(&c, 0, 5000); });
    CHECK_EQ(st, RAD_E_STATE);

    /* Lane 1 is never served. */
    REQUIRE_EQ(f.ctx.lane_init(), RAD_OK);
    st = f.step([&](Ctx& c) {
        if (c.set_lane(1) != RAD_OK) return;
        (void)rad_helper_mask(&c, 0, 8);
        (void)c.set_lane(0);
    });
    CHECK_EQ(st, RAD_E_STATE);
}

RAD_TEST_MAIN()
