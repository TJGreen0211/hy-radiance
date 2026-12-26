/* ctx_helper.cpp -- Ctx's side of the expert-helper link (helper.h): rad_helper_send and
 * rad_helper_recv. Everything they issue is fixed for a pass (constant flags, the handshake count on
 * the card), so the same calls serve live issue and recording, and a play replays the recorded
 * dispatch and queue wait without them. */
#include "ctx.h"
#include "helper.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdint>

namespace rad {

/* Lane 0 only: a pipelined pass issues one piece on lane 1 while lane 0 runs the other
 * (arch/hyv4flash, pipe_on1), and two queues making handshakes through one link break its
 * set / wait / re-arm order (the rank read other handshakes' partials: E-01a, v4). A piece on lane 1
 * makes none, for its send and its wait alike; prefill is E-01f's. */
HelperLink* Ctx::helper_for(int64_t rows) const {
    if (lane_ != 0 || rows <= 0) return nullptr;
    HelperLink* l = rows <= kHelperMaxRows ? helper_ : htall_ == 2 && rows <= htall_rows_ ? helper_tall_ : nullptr;
    return l && l->on() ? l : nullptr;
}

int Ctx::helper_send(int layer, const RadHelperPart* parts, int n_parts, int64_t rows, int64_t out_row) {
    HelperLink* const link = helper_for(rows);
    if (!link || n_parts <= 0 || n_parts > kHelperParts || !parts) return RAD_OK;
    HelperSeg seg[kHelperParts];
    for (int i = 0; i < n_parts; ++i) {
        uint8_t* base = static_cast<uint8_t*>(buf_ptr(parts[i].buf));
        if (!base) return abort_step_msg(0, RAD_E_INVAL, fmt("rad_helper_send: part %d names no buffer", i));
        seg[i].src = base + parts[i].r0 * parts[i].row_bytes;
        seg[i].row_bytes = parts[i].row_bytes;
    }
    /* The layer's drop mask goes with the rows, so the helper computes exactly what the ranks dropped. */
    /* A tall pass carries the prefill share's mask (the buffer's second half; E-01f). */
    const size_t row = (size_t)layer + (rows > kHelperMaxRows ? (size_t)hband_layers_ : 0u);
    const uint32_t* m = hband_ && layer >= 0 && layer < hband_layers_ ? hband_ + row * hband_words_ : nullptr;
    const uint64_t sent0 = link->sent();
    const int rc = link->send(cur_stream(), layer, seg, n_parts, rows, out_row, m,
                                 m ? (uint32_t)hband_words_ : 0u);
    if (rec_) rec_->hl_sends[link == helper_ ? 0 : 1] += link->sent() - sent0;
    if (rc < 0) return abort_step_msg(0, rc, fmt("the expert helper's copy-out at layer %d failed", layer));
    return RAD_OK;
}

/* The same passes helper_send serves, on every rank (the rule names no link, since only the paired
 * rank has one): lane 0, 1..kHelperMaxRows rows, and with the tall link (E-01f) up to its rows. */
const void* Ctx::helper_mask(int layer, int64_t rows) const {
    if (!hband_ || layer < 0 || layer >= hband_layers_) return nullptr;
    if (lane_ != 0 && htall_ != 1) { ++hmask_stats_.lane1; return nullptr; }
    const int64_t top = htall_ == 1 ? INT64_MAX : htall_ == 2 ? std::max<int64_t>(htall_rows_, kHelperMaxRows)
                                                              : kHelperMaxRows;
    if (rows <= 0 || rows > top) { ++hmask_stats_.tall; return nullptr; }
    if (rows > kHelperMaxRows) ++hmask_stats_.tall_masked;
    ++hmask_stats_.masked;
    /* A tall pass drops the prefill share only, except under the bound (htall_ 1: the whole band). */
    const size_t row = (size_t)layer + (rows > kHelperMaxRows && htall_ == 2 ? (size_t)hband_layers_ : 0u);
    return hband_ + row * (size_t)hband_words_;
}

/* E-01h: with no copy of some of the layer's band on this rank, a pass without the mask would
 * read the zeroed region in their place. Refused instead: loud, and never wrong output. */
const void* Ctx::helper_mask_or_fail(int layer, int64_t rows) {
    const void* m = helper_mask(layer, rows);
    if (!m && layer >= 0 && (size_t)layer < halone_.size() && halone_[(size_t)layer] && rows > 0)
        (void)abort_step_msg(0, RAD_E_STATE,
                             fmt("expert helper: layer %d's band has experts this rank keeps no copy "
                                 "of, and this pass (%lld rows, lane %d) is not one the helper serves; "
                                 "RADIANCE_HELPER_HOST_KEEP=all keeps the copies", layer,
                                 (long long)rows, lane_));
    return m;
}

/* The outbox, where the paired helper's ops write their partial; the same passes as the mask. */
const void* Ctx::helper_partial(int layer, int64_t rows) const {
    (void)layer;
    HelperLink* const link = helper_for(rows);
    return link && link->computes() ? link->partial() : nullptr;
}

/* Whichever link the pass sent on: a link with no send outstanding waits for nothing. */
int Ctx::helper_recv(int layer) {
    if (lane_ != 0) return RAD_OK;
    for (HelperLink* l : { helper_, helper_tall_ }) {
        if (!l || !l->on()) continue;
        const int rc = l->recv(cur_stream(), layer);
        if (rc < 0) return abort_step_msg(0, rc, fmt("the expert helper's wait at layer %d failed", layer));
    }
    return RAD_OK;
}

}  /* namespace rad */
