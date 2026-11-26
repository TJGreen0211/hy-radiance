/* ctx_helper.cpp -- Ctx's side of the expert-helper link (helper.h): rad_helper_send and
 * rad_helper_recv. While recording, each call becomes a tape host step re-run at every play, so the
 * handshake number, the copy-out and both marks are issued afresh, never replayed. */
#include "ctx.h"
#include "helper.h"
#include "rad_internal.h"

namespace rad {

int Ctx::helper_send_run(int layer, const RadHelperPart* parts, int n_parts, int64_t rows, int64_t out_row) {
    HelperSeg seg[kHelperParts];
    for (int i = 0; i < n_parts; ++i) {
        uint8_t* base = static_cast<uint8_t*>(buf_ptr(parts[i].buf));
        if (!base) return abort_step_msg(0, RAD_E_INVAL, fmt("rad_helper_send: part %d names no buffer", i));
        seg[i].src = base + parts[i].r0 * parts[i].row_bytes;
        seg[i].row_bytes = parts[i].row_bytes;
    }
    const int rc = helper_->send(cur_stream(), layer, seg, n_parts, rows, out_row);
    if (rc < 0) return abort_step_msg(0, rc, fmt("the expert helper's copy-out at layer %d failed", layer));
    return RAD_OK;
}

int Ctx::helper_send(int layer, const RadHelperPart* parts, int n_parts, int64_t rows, int64_t out_row) {
    /* What the link would skip makes no tape step either. */
    if (!helper_ || !helper_->on() || rows <= 0 || rows > kHelperMaxRows || n_parts <= 0 ||
        n_parts > kHelperParts || !parts)
        return RAD_OK;
    if (!rec_) return helper_send_run(layer, parts, n_parts, rows, out_row);
    TapeHelper h;
    h.layer = layer;
    h.n_parts = n_parts;
    for (int i = 0; i < n_parts; ++i) h.parts[i] = parts[i];
    h.rows = rows;
    h.out_row = out_row;
    TapeStep st;
    st.kind = kTapeHelperSend;
    st.a = (int32_t)rec_->hl.size();
    rec_->hl.push_back(h);
    return tape_host(st, [&] { return helper_send_run(layer, parts, n_parts, rows, out_row); });
}

int Ctx::helper_recv(int layer) {
    if (!helper_ || !helper_->on()) return RAD_OK;
    auto run = [&] {
        const int rc = helper_->recv(cur_stream(), layer);
        return rc < 0 ? abort_step_msg(0, rc, fmt("the expert helper's wait at layer %d failed", layer)) : RAD_OK;
    };
    if (!rec_) return run();
    TapeStep st;
    st.kind = kTapeHelperRecv;
    st.a = layer;
    return tape_host(st, run);
}

}  /* namespace rad */
