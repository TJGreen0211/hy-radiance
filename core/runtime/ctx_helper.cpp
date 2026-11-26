/* ctx_helper.cpp -- Ctx's side of the expert-helper link (helper.h): rad_helper_send and
 * rad_helper_recv. Everything they issue is fixed for a pass (constant flags, the handshake count on
 * the card), so the same calls serve live issue and recording, and a play replays the recorded
 * dispatch and queue wait without them. */
#include "ctx.h"
#include "helper.h"
#include "rad_internal.h"

namespace rad {

/* Lane 0 only: a pipelined pass issues one piece on lane 1 while lane 0 runs the other
 * (arch/hyv4flash, pipe_on1), and two queues making handshakes through one link break its
 * set / wait / re-arm order (the rank read other handshakes' partials: E-01a, v4). A piece on lane 1
 * makes none, for its send and its wait alike; prefill is E-01f's. */
int Ctx::helper_send(int layer, const RadHelperPart* parts, int n_parts, int64_t rows, int64_t out_row) {
    if (!helper_ || !helper_->on() || lane_ != 0 || rows <= 0 || rows > kHelperMaxRows || n_parts <= 0 ||
        n_parts > kHelperParts || !parts)
        return RAD_OK;
    HelperSeg seg[kHelperParts];
    for (int i = 0; i < n_parts; ++i) {
        uint8_t* base = static_cast<uint8_t*>(buf_ptr(parts[i].buf));
        if (!base) return abort_step_msg(0, RAD_E_INVAL, fmt("rad_helper_send: part %d names no buffer", i));
        seg[i].src = base + parts[i].r0 * parts[i].row_bytes;
        seg[i].row_bytes = parts[i].row_bytes;
    }
    /* The layer's drop mask goes with the rows, so the helper computes exactly what the ranks dropped. */
    const uint32_t* m = hband_ && layer >= 0 && layer < hband_layers_ ? hband_ + (size_t)layer * hband_words_ : nullptr;
    const int rc = helper_->send(cur_stream(), layer, seg, n_parts, rows, out_row, m,
                                 m ? (uint32_t)hband_words_ : 0u);
    if (rc < 0) return abort_step_msg(0, rc, fmt("the expert helper's copy-out at layer %d failed", layer));
    return RAD_OK;
}

/* The same passes helper_send serves, on every rank: lane 0, 1..kHelperMaxRows rows. */
const void* Ctx::helper_mask(int layer, int64_t rows) const {
    if (!hband_ || layer < 0 || layer >= hband_layers_) return nullptr;
    if (lane_ != 0) { ++hmask_stats_.lane1; return nullptr; }
    if (rows <= 0 || rows > kHelperMaxRows) { ++hmask_stats_.tall; return nullptr; }
    ++hmask_stats_.masked;
    return hband_ + (size_t)layer * (size_t)hband_words_;
}

/* The outbox, where the paired helper's ops write their partial; the same passes as the mask. */
const void* Ctx::helper_partial(int layer, int64_t rows) const {
    (void)layer;
    if (!helper_ || !helper_->on() || !helper_->computes() || lane_ != 0 || rows <= 0 ||
        rows > kHelperMaxRows)
        return nullptr;
    return helper_->partial();
}

int Ctx::helper_recv(int layer) {
    if (!helper_ || !helper_->on() || lane_ != 0) return RAD_OK;
    const int rc = helper_->recv(cur_stream(), layer);
    if (rc < 0) return abort_step_msg(0, rc, fmt("the expert helper's wait at layer %d failed", layer));
    return RAD_OK;
}

}  /* namespace rad */
