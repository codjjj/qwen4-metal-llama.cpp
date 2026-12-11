#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// [SCALE +] UNARY(sigmoid) + SCALE + DSV4_HC_POST (qwen4exp hc_combine)
static bool ggml_metal_fusion_check_hc_post_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops == 3 || n_ops == 4);

    const ggml_tensor * post_in   = nullptr;
    const ggml_tensor * sigmoid   = nullptr;
    const ggml_tensor * scale_out = nullptr;
    const ggml_tensor * hc_post   = nullptr;

    if (n_ops == 4) {
        const ggml_tensor * scale_in = nodes[0];
        sigmoid   = nodes[1];
        scale_out = nodes[2];
        hc_post   = nodes[3];

        if (scale_in->op != GGML_OP_SCALE ||
            sigmoid->src[0] != scale_in || sigmoid->src[1] != nullptr ||
            scale_out->src[0] != sigmoid || scale_out->src[1] != nullptr ||
            hc_post->src[2] != scale_out ||
            ggml_get_op_params_f32(scale_in, 1) != 0.0f) {
            return false;
        }
        post_in = scale_in->src[0];
    } else {
        sigmoid   = nodes[0];
        scale_out = nodes[1];
        hc_post   = nodes[2];

        if (sigmoid->src[1] != nullptr ||
            scale_out->src[0] != sigmoid || scale_out->src[1] != nullptr ||
            hc_post->src[2] != scale_out) {
            return false;
        }
        post_in = sigmoid->src[0];
    }

    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_op_params_f32(scale_out, 1) != 0.0f) {
        return false;
    }

    if (post_in->type != GGML_TYPE_F32 ||
        scale_out->type != GGML_TYPE_F32 ||
        hc_post->type != GGML_TYPE_F32 ||
        hc_post->src[0]->type != GGML_TYPE_F32 ||
        hc_post->src[1]->type != GGML_TYPE_F32 ||
        hc_post->src[1]->ne[1] != 4 ||
        (hc_post->src[3] && hc_post->src[3]->type != GGML_TYPE_F32)) {
        return false;
    }

    if (!ggml_are_same_shape(post_in, scale_out)) {
        return false;
    }

    // structural subgraph check: only the trailing DSV4_HC_POST is an output; intermediates must be elidable
    int outputs_buf[1] = { node_idxs[idx + n_ops - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), outputs_buf, 1)) {
        return false;
    }
    for (int j = 0; j < n_ops - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    return true;
}

// [SCALE +] UNARY(sigmoid) + SCALE + DSV4_HC_POST (nocomb) + RMS_NORM + MUL(w_norm)
static bool ggml_metal_fusion_check_hc_post_gate_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops == 5 || n_ops == 6);
    const int hc_pos = n_ops - 3;

    const ggml_tensor * post_in   = nullptr;
    const ggml_tensor * sigmoid   = nullptr;
    const ggml_tensor * scale_out = nullptr;
    const ggml_tensor * hc_post   = nodes[hc_pos];
    const ggml_tensor * rms       = nodes[hc_pos + 1];
    const ggml_tensor * mul       = nodes[hc_pos + 2];

    if (hc_pos == 3) {
        const ggml_tensor * scale_in = nodes[0];
        sigmoid   = nodes[1];
        scale_out = nodes[2];
        if (scale_in->op != GGML_OP_SCALE ||
            sigmoid->src[0] != scale_in || sigmoid->src[1] != nullptr ||
            scale_out->src[0] != sigmoid || scale_out->src[1] != nullptr ||
            hc_post->src[2] != scale_out ||
            ggml_get_op_params_f32(scale_in, 1) != 0.0f) {
            return false;
        }
        post_in = scale_in->src[0];
    } else {
        sigmoid   = nodes[0];
        scale_out = nodes[1];
        if (sigmoid->src[1] != nullptr ||
            scale_out->src[0] != sigmoid || scale_out->src[1] != nullptr ||
            hc_post->src[2] != scale_out) {
            return false;
        }
        post_in = sigmoid->src[0];
    }

    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_op_params_f32(scale_out, 1) != 0.0f ||
        hc_post->src[3] != nullptr) {
        return false;
    }

    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != hc_post || rms->type != GGML_TYPE_F32 ||
        mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * w_norm = mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    if (!w_norm || w_norm->type != GGML_TYPE_F32 || w_norm->ne[0] != hc_post->ne[0] ||
        !ggml_is_contiguous_rows(w_norm) || w_norm->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    if (post_in->type != GGML_TYPE_F32 || scale_out->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(post_in, scale_out) ||
        !ggml_are_same_shape(hc_post, mul) ||
        residual->ne[1] != 4 || hc_post->ne[3] != 1 || hc_post->ne[0] % 4 != 0 ||
        !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(residual) ||
        !ggml_is_contiguous_rows(hc_post) || !ggml_is_contiguous_rows(mul)) {
        return false;
    }

    // both DSV4_HC_POST (res_hc) and the trailing MUL (xn) are outputs
    const int outputs_buf[2] = { node_idxs[idx + hc_pos], node_idxs[idx + n_ops - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), outputs_buf, 2)) {
        return false;
    }
    for (int j = 0; j < n_ops - 1; ++j) {
        if (j == hc_pos) {
            continue; // res_hc is an output (consumed by next hc_combine as well as rms_norm)
        }
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    return true;
}

// RMS_NORM + MUL(w) + UNARY(sigmoid/silu, z) + MUL (GDN build_norm_gated)
static bool ggml_metal_fusion_check_rms_norm_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * rms  = nodes[0];
    const ggml_tensor * mul0 = nodes[1];
    const ggml_tensor * un   = nodes[2];
    const ggml_tensor * mul1 = nodes[3];

    if (rms->op != GGML_OP_RMS_NORM || mul0->op != GGML_OP_MUL ||
        un->op != GGML_OP_UNARY || un->src[1] != nullptr || mul1->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_unary_op uop = ggml_get_unary_op(un);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return false;
    }

    const ggml_tensor * w = mul0->src[0] == rms ? mul0->src[1] : (mul0->src[1] == rms ? mul0->src[0] : nullptr);
    if (!w) {
        return false;
    }
    if (!((mul1->src[0] == mul0 && mul1->src[1] == un) || (mul1->src[1] == mul0 && mul1->src[0] == un))) {
        return false;
    }

    const ggml_tensor * x    = rms->src[0];
    const ggml_tensor * gate = un->src[0];
    if (!x || !gate ||
        x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        rms->type != GGML_TYPE_F32 || mul0->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || mul1->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(w) ||
        !ggml_is_contiguous_rows(gate) || !ggml_is_contiguous_rows(mul1) ||
        w->ne[0] != rms->ne[0] || gate->ne[0] != rms->ne[0] ||
        !ggml_are_same_shape(rms, mul0) || !ggml_are_same_shape(mul0, mul1)) {
        return false;
    }

    const int outputs_buf[1] = { node_idxs[idx + 3] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs_buf, 1)) {
        return false;
    }
    for (int j = 0; j < 3; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    return true;
}

// UNARY(sigmoid) + MUL [+ ADD] (shared expert gate & QSA attention gate)
static bool ggml_metal_fusion_check_sigmoid_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops == 2 || n_ops == 3);

    const ggml_tensor * sig = nodes[0];
    const ggml_tensor * mul = nodes[1];
    const ggml_tensor * add = n_ops == 3 ? nodes[2] : nullptr;

    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[1] != nullptr ||
        mul->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_tensor * gate = sig->src[0];
    const ggml_tensor * x    = mul->src[0] == sig ? mul->src[1] : (mul->src[1] == sig ? mul->src[0] : nullptr);
    if (!gate || !x || gate->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(x, mul) ||
        !ggml_is_contiguous_rows(gate) || !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(mul)) {
        return false;
    }

    const bool gate_same   = ggml_are_same_shape(gate, x);
    const bool gate_scalar = (gate->ne[0] == 1 && gate->ne[1] == x->ne[1] && gate->ne[2] == x->ne[2] && gate->ne[3] == x->ne[3]);
    if (!gate_same && !gate_scalar) {
        return false;
    }

    if (add) {
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * res = add->src[0] == mul ? add->src[1] : (add->src[1] == mul ? add->src[0] : nullptr);
        if (!res || res->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(res, add) || !ggml_are_same_shape(mul, add) ||
            !ggml_is_contiguous_rows(res) || !ggml_is_contiguous_rows(add)) {
            return false;
        }
    }

    const int outputs_buf[1] = { node_idxs[idx + n_ops - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), outputs_buf, 1)) {
        return false;
    }
    for (int j = 0; j < n_ops - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    return true;
}

// SCALE + UNARY (fuses scale+bias prescale into kernel_unary_impl)
static bool ggml_metal_fusion_check_scale_unary(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * scale = nodes[0];
    const ggml_tensor * un    = nodes[1];

    if (ggml_node_get_use_count(gf, node_idxs[idx]) != 1) {
        return false;
    }

    if (scale->op != GGML_OP_SCALE || un->op != GGML_OP_UNARY ||
        un->src[0] != scale || un->src[1] != nullptr) {
        return false;
    }

    // xielu uses args.scale/args.bias for its own parameters
    if (ggml_get_unary_op(un) == GGML_UNARY_OP_XIELU) {
        return false;
    }

    const ggml_tensor * src0 = scale->src[0];
    if (src0->type != un->type) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
static bool ggml_metal_fusion_check_gdn_cache_pair(
        const ggml_tensor      * gdn,
        const ggml_tensor      * cpy,
        ggml_metal_fusion_mode   mode) {
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if ((dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(dst->type) ||
        dst->nb[1] != ggml_row_size(dst->type, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// rs_replay: 4 trailing CPYs storing the k, v, g, beta inputs of the new tokens into pending rows
static bool ggml_metal_fusion_check_gdn_pending_stores(
        const ggml_tensor             * gdn,
        const ggml_tensor * const     * cpy_nodes,
        ggml_metal_fusion_mode          mode) {
    if (gdn->src[6] == nullptr || gdn->src[3]->ne[0] != 1) {
        return false;
    }

    int64_t n_st = -1;
    for (int c = 0; c < 4; ++c) {
        const ggml_tensor * in  = gdn->src[1 + c];
        const ggml_tensor * cpy = cpy_nodes[c];
        if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        const ggml_tensor * s0 = cpy->src[0];
        const ggml_tensor * d  = cpy->src[1];
        if (!s0 || !d) {
            return false;
        }
        const bool src_match = (s0 == in) ||
            (s0->op == GGML_OP_VIEW && s0->src[0] == in && s0->view_offs == in->view_offs);
        if (!src_match ||
            s0->ne[0] != in->ne[0] || s0->ne[1] != in->ne[1] || s0->ne[3] != in->ne[3] ||
            s0->ne[2] < 1 || s0->ne[2] > in->ne[2] ||
            s0->nb[0] != in->nb[0] || s0->nb[1] != in->nb[1] ||
            s0->nb[2] != in->nb[2] || s0->nb[3] != in->nb[3]) {
            return false;
        }
        if (n_st < 0) {
            n_st = s0->ne[2];
        } else if (s0->ne[2] != n_st) {
            return false;
        }
        if (d->type != GGML_TYPE_F32 || !ggml_are_same_shape(d, s0) ||
            d->nb[0] != sizeof(float) ||
            d->nb[1] != (size_t) d->ne[0]*sizeof(float) ||
            d->nb[2] != (size_t) d->ne[0]*d->ne[1]*sizeof(float)) {
            return false;
        }
        if (mode == GGML_METAL_FUSION_FULL) {
            if (d->data == nullptr || s0->data != in->data) {
                return false;
            }
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    if (!ggml_metal_fusion_check_gdn_cache_pair(nodes[0], nodes[1], mode)) {
        return false;
    }

    if (fusion->id == GGML_METAL_FUSION_GDN_CACHE_REPLAY) {
        return ggml_metal_fusion_check_gdn_pending_stores(nodes[0], nodes + 2, mode);
    }

    return true;
}

// GDN gate: [UNARY(sigmoid, beta) +] ADD(alpha, dt) + UNARY(softplus) + MUL(a_log) [+ UNARY(sigmoid, beta)]
static bool ggml_metal_fusion_check_gdn_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops == 3 || n_ops == 4);

    const bool beta_pre  = (n_ops == 4 && nodes[0]->op == GGML_OP_UNARY);
    const bool beta_post = (n_ops == 4 && nodes[3]->op == GGML_OP_UNARY);

    const ggml_tensor * sig_b = beta_pre ? nodes[0] : (beta_post ? nodes[3] : nullptr);
    const ggml_tensor * add   = beta_pre ? nodes[1] : nodes[0];
    const ggml_tensor * sp    = beta_pre ? nodes[2] : nodes[1];
    const ggml_tensor * mul   = beta_pre ? nodes[3] : nodes[2];

    if (add->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY || mul->op != GGML_OP_MUL ||
        ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add || sp->src[1] != nullptr) {
        return false;
    }

    const ggml_tensor * a_log = (mul->src[0] == sp) ? mul->src[1] : (mul->src[1] == sp ? mul->src[0] : nullptr);
    if (!a_log) {
        return false;
    }

    const int64_t H   = add->ne[0];
    const int64_t n_t = add->ne[1];
    const int64_t S   = add->ne[2];
    if (add->ne[3] != 1 || H < 1) {
        return false;
    }

    // identify alpha [H, n_t, S, 1] and 1D dt [H, 1, 1, 1]
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    if (!alpha || !dt) {
        return false;
    }
    auto is_1d_h = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == H && ggml_nelements(t) == H && ggml_is_contiguous(t);
    };
    if (!ggml_are_same_shape(alpha, add) || !is_1d_h(dt)) {
        alpha = add->src[1];
        dt    = add->src[0];
        if (!ggml_are_same_shape(alpha, add) || !is_1d_h(dt)) {
            return false;
        }
    }

    if (alpha->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        sp->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !is_1d_h(a_log) ||
        alpha->nb[0] != sizeof(float) || mul->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(alpha, mul)) {
        return false;
    }

    if (sig_b) {
        if (sig_b->op != GGML_OP_UNARY || ggml_get_unary_op(sig_b) != GGML_UNARY_OP_SIGMOID ||
            sig_b->src[1] != nullptr || sig_b->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * beta_in = sig_b->src[0];
        if (!beta_in || beta_in->type != GGML_TYPE_F32 || !ggml_are_same_shape(beta_in, sig_b)) {
            return false;
        }
        const bool shape_4d = (beta_in->ne[0] == 1 && beta_in->ne[1] == H && beta_in->ne[2] == n_t && beta_in->ne[3] == S);
        const bool shape_3d = (beta_in->ne[0] == H && beta_in->ne[1] == n_t && beta_in->ne[2] == S && beta_in->ne[3] == 1);
        if (!shape_4d && !shape_3d) {
            return false;
        }
    }

    int outputs_buf[2];
    int n_out = 1;
    if (beta_pre) {
        outputs_buf[0] = node_idxs[idx + 0];
        outputs_buf[1] = node_idxs[idx + 3];
        n_out = 2;
    } else if (beta_post) {
        outputs_buf[0] = node_idxs[idx + 2];
        outputs_buf[1] = node_idxs[idx + 3];
        n_out = 2;
    } else {
        outputs_buf[0] = node_idxs[idx + 2];
        n_out = 1;
    }

    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), outputs_buf, n_out)) {
        return false;
    }

    const int add_off = beta_pre ? 1 : 0;
    if (ggml_node_get_use_count(gf, node_idxs[idx + add_off]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + add_off + 1]) != 1) {
        return false;
    }

    return true;
}

// conv state without rollback: CONCAT(state, x^T) -> CPY(tail, cell) -> SSM_CONV -> SILU
static bool ggml_metal_fusion_check_ssm_conv_state(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * cat  = nodes[0];
    const ggml_tensor * cpy  = nodes[1];
    const ggml_tensor * conv = nodes[2];
    const ggml_tensor * silu = nodes[3];

    const ggml_tensor * tail  = cpy->src[0];
    const ggml_tensor * store = cpy->src[1];
    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 ||
        !xt || xt->op != GGML_OP_TRANSPOSE || !xt->src[0] ||
        !tail || tail->op != GGML_OP_VIEW || tail->src[0] != cat || tail->view_src != cat ||
        !store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }

    const ggml_tensor * x = xt->src[0];
    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
    }

    // cap n_t <= 32 so large prefills use the token-batched SSM_CONV kernel instead of a long serial loop
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || state->nb[1] != (size_t) n_conv*sizeof(float) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return false;
    }

    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S ||
        tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) ||
        store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 3];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int     sub_idxs[GGML_METAL_FUSION_MAX];
    ggml_op sub_ops [GGML_METAL_FUSION_MAX];
    int     n_sub = 0;
    int     k_ne  = 0;
    for (int raw = raw_start; raw <= raw_end; ++raw) {
        const ggml_tensor * t = gf->nodes[raw];
        const bool is_ne = (k_ne < 4 && node_idxs[idx + k_ne] == raw);
        if (is_ne) {
            ++k_ne;
        }
        if (is_ne || t == tail) {
            sub_idxs[n_sub]  = raw;
            sub_ops[n_sub++] = t->op;
        }
    }
    const int sub_outs[2] = { node_idxs[idx + 1], node_idxs[idx + 3] };
    if (k_ne != 4 || !ggml_can_fuse_subgraph_ext(gf, sub_idxs, n_sub, sub_ops, sub_outs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (store->data == nullptr) {
            return false;
        }
    }

    return true;
}

// conv history with rollback (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x, 1) -> CPY(tail, hist_dst) -> CONT(TRANSPOSE(cat)) -> SSM_CONV -> SILU
static bool ggml_metal_fusion_check_ssm_conv_hist(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * win  = nodes[0];
    const ggml_tensor * cat  = nodes[1];
    const ggml_tensor * cpy  = nodes[2];
    const ggml_tensor * cont = nodes[3];
    const ggml_tensor * conv = nodes[4];
    const ggml_tensor * silu = nodes[5];

    const ggml_tensor * tail  = cpy->src[0];
    const ggml_tensor * store = cpy->src[1];
    const ggml_tensor * cat_t = cont->src[0];
    const ggml_tensor * hist  = win->src[0];
    const ggml_tensor * cols  = win->src[1];
    const ggml_tensor * x     = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 ||
        !tail || tail->op != GGML_OP_VIEW || tail->src[0] != cat || tail->view_src != cat ||
        !store || !cat_t || cat_t->op != GGML_OP_TRANSPOSE || cat_t->src[0] != cat ||
        conv->src[0] != cont || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
    }

    // cap n_t <= 32 so large prefills use the token-batched SSM_CONV kernel instead of a long serial loop
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S ||
        cols->type != GGML_TYPE_I32 || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return false;
    }

    if (n_dst < 1 || n_dst > n_conv + n_t ||
        tail->ne[0] != C || tail->ne[2] != S ||
        tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] ||
        !ggml_are_same_shape(tail, store)) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 5];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int     sub_idxs[GGML_METAL_FUSION_MAX];
    ggml_op sub_ops [GGML_METAL_FUSION_MAX];
    int     n_sub = 0;
    int     k_ne  = 0;
    for (int raw = raw_start; raw <= raw_end; ++raw) {
        const ggml_tensor * t = gf->nodes[raw];
        const bool is_ne = (k_ne < 6 && node_idxs[idx + k_ne] == raw);
        if (is_ne) {
            ++k_ne;
        }
        if (is_ne || t == tail || t == cat_t) {
            sub_idxs[n_sub]  = raw;
            sub_ops[n_sub++] = t->op;
        }
    }
    const int sub_outs[2] = { node_idxs[idx + 2], node_idxs[idx + 5] };
    if (k_ne != 6 || !ggml_can_fuse_subgraph_ext(gf, sub_idxs, n_sub, sub_ops, sub_outs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (store->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// MUL_MAT_ID (gate) + MUL_MAT_ID (up) + GLU (swiglu) for IQ2_XS / IQ2_S / IQ3_XXS small batches
static bool ggml_metal_fusion_check_mul_mat_id_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * mm0 = nodes[0];
    const ggml_tensor * mm1 = nodes[1];
    const ggml_tensor * glu = nodes[2];

    if (mm0->op != GGML_OP_MUL_MAT_ID || mm1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }

    if ((mm0->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }

    if (!((glu->src[0] == mm0 && glu->src[1] == mm1) ||
          (glu->src[0] == mm1 && glu->src[1] == mm0))) {
        return false;
    }

    if (mm0->type != GGML_TYPE_F32 || mm1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous(mm0) || !ggml_is_contiguous(mm1) || !ggml_is_contiguous(glu)) {
        return false;
    }

    if (!ggml_are_same_shape(mm0, mm1) || !ggml_are_same_shape(mm0, glu)) {
        return false;
    }

    if (mm0->src[1] != mm1->src[1] || mm0->src[2] != mm1->src[2]) {
        return false;
    }

    if (mm0->src[1]->type != GGML_TYPE_F32 || mm0->src[2]->type != GGML_TYPE_I32) {
        return false;
    }

    const ggml_type t0 = mm0->src[0]->type;
    if (t0 != mm1->src[0]->type ||
        (t0 != GGML_TYPE_IQ2_XS && t0 != GGML_TYPE_IQ2_S && t0 != GGML_TYPE_IQ3_XXS)) {
        return false;
    }

    if (!ggml_are_same_shape(mm0->src[0], mm1->src[0]) ||
        mm0->src[0]->nb[1] != mm1->src[0]->nb[1] ||
        mm0->src[0]->nb[2] != mm1->src[0]->nb[2] ||
        mm0->src[0]->ne[3] != 1 || mm0->src[1]->ne[3] != 1 ||
        ggml_is_transposed(mm0->src[0]) || ggml_is_transposed(mm1->src[0]) ||
        ggml_is_transposed(mm0->src[1])) {
        return false;
    }

    if (ggml_get_src_scale(mm0, 0) != nullptr || ggml_get_src_scale(mm1, 0) != nullptr) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_op_mul_mat_id_use_mm(mm0, true)) {
            return false;
        }
    }

    return true;
}

// MUL_MAT (gate) + MUL_MAT (up) + GLU (swiglu) for Q4_K / Q5_K / Q6_K small batches (ne11 in 1..16)
static bool ggml_metal_fusion_check_mul_mat_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * mm0 = nodes[0];
    const ggml_tensor * mm1 = nodes[1];
    const ggml_tensor * glu = nodes[2];

    if (mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }

    if ((mm0->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }

    if (!((glu->src[0] == mm0 && glu->src[1] == mm1) ||
          (glu->src[0] == mm1 && glu->src[1] == mm0))) {
        return false;
    }

    if (mm0->type != GGML_TYPE_F32 || mm1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous(mm0) || !ggml_is_contiguous(mm1) || !ggml_is_contiguous(glu)) {
        return false;
    }

    if (!ggml_are_same_shape(mm0, mm1) || !ggml_are_same_shape(mm0, glu)) {
        return false;
    }

    const ggml_tensor * src1 = mm0->src[1];
    if (src1 == nullptr || src1 != mm1->src[1] || src1->type != GGML_TYPE_F32 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || ggml_is_transposed(src1) ||
        src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0) {
        return false;
    }

    const ggml_tensor * w0 = mm0->src[0];
    const ggml_tensor * w1 = mm1->src[0];
    if (!w0 || !w1) {
        return false;
    }

    const ggml_type t0 = w0->type;
    if (t0 != w1->type ||
        (t0 != GGML_TYPE_Q4_K && t0 != GGML_TYPE_Q5_K && t0 != GGML_TYPE_Q6_K)) {
        return false;
    }

    if (!ggml_are_same_shape(w0, w1) ||
        w0->ne[0] % 256 != 0 ||
        w0->ne[2] != 1 || w0->ne[3] != 1 ||
        w0->nb[0] != ggml_type_size(t0) || w1->nb[0] != ggml_type_size(t0) ||
        w0->nb[1] != w1->nb[1] ||
        ggml_is_transposed(w0) || ggml_is_transposed(w1)) {
        return false;
    }

    if (ggml_get_src_scale(mm0, 0) != nullptr || ggml_get_src_scale(mm1, 0) != nullptr) {
        return false;
    }

    const int outputs_buf[1] = { node_idxs[idx + 2] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs_buf, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (src1->ne[1] < 1 || src1->ne[1] > 16) {
            return false;
        }
        if (((uintptr_t) w0->data) % 2 != 0 || ((uintptr_t) w1->data) % 2 != 0) {
            return false;
        }
    }

    return true;
}

// MUL_MAT (down_shexp) + MUL_MAT (1-row shared_gate) + UNARY(sigmoid) + MUL
// Deliberately leaves ADD(moe_out, ...) unfused so the shared expert stays concurrent with routed MoE.
static bool ggml_metal_fusion_check_mul_mat_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * mm_down = nodes[0];
    const ggml_tensor * mm_gate = nodes[1];
    const ggml_tensor * sig     = nodes[2];
    const ggml_tensor * mul     = nodes[3];

    if (mm_down->op != GGML_OP_MUL_MAT || mm_gate->op != GGML_OP_MUL_MAT ||
        sig->op != GGML_OP_UNARY || mul->op != GGML_OP_MUL) {
        return false;
    }

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm_gate || sig->src[1] != nullptr) {
        return false;
    }

    if (!((mul->src[0] == mm_down && mul->src[1] == sig) ||
          (mul->src[0] == sig     && mul->src[1] == mm_down))) {
        return false;
    }

    if ((mm_down->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (mm_gate->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (sig->flags     & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    for (int j = 0; j < 3; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    const ggml_tensor * w_down = mm_down->src[0];
    const ggml_tensor * x_down = mm_down->src[1];
    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * x_gate = mm_gate->src[1];
    if (!w_down || !x_down || !w_gate || !x_gate) {
        return false;
    }

    if (ggml_get_src_scale(mm_down, 0) != nullptr || ggml_get_src_scale(mm_gate, 0) != nullptr) {
        return false;
    }

    const ggml_type wt = w_down->type;
    if (wt != GGML_TYPE_Q4_K && wt != GGML_TYPE_Q5_K && wt != GGML_TYPE_Q6_K) {
        return false;
    }
    if (w_down->ne[0] % 256 != 0 || w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
        w_down->nb[0] != ggml_type_size(wt) || ggml_is_transposed(w_down)) {
        return false;
    }

    const ggml_type wgt = w_gate->type;
    const bool wg_k = (wgt == GGML_TYPE_Q4_K || wgt == GGML_TYPE_Q5_K || wgt == GGML_TYPE_Q6_K);
    const bool wg_f = (wgt == GGML_TYPE_F32  || wgt == GGML_TYPE_F16);
    if (!wg_k && !wg_f) {
        return false;
    }
    if (w_gate->ne[1] != 1 || w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
        w_gate->nb[0] != ggml_type_size(wgt) || ggml_is_transposed(w_gate) ||
        (wg_k && (w_gate->ne[0] % 256 != 0)) ||
        (wg_f && (w_gate->ne[0] % 4   != 0))) {
        return false;
    }

    const int64_t nt = x_down->ne[1];
    // Only fuse for MMA batches (nt in 2..16): at nt==1, stock down_shexp + 1-TG shared_gate +
    // SIGMOID_MUL_ADD avoids redundant per-TG gate reads and keeps full concurrency with routed MoE.
    if (nt < 2 || nt > 16) {
        return false;
    }
    if (x_down->type != GGML_TYPE_F32 || x_gate->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || mm_down->type != GGML_TYPE_F32 || mm_gate->type != GGML_TYPE_F32 ||
        x_down->ne[2] != 1 || x_down->ne[3] != 1 ||
        x_gate->ne[1] != nt || x_gate->ne[2] != 1 || x_gate->ne[3] != 1 ||
        x_down->nb[0] != sizeof(float) || x_down->nb[1] % 16 != 0 ||
        x_gate->nb[0] != sizeof(float) || x_gate->nb[1] % 16 != 0 ||
        ggml_is_transposed(x_down) || ggml_is_transposed(x_gate) ||
        !ggml_are_same_shape(mm_down, mul) || !ggml_is_contiguous_rows(mul)) {
        return false;
    }

    const int outputs_buf[1] = { node_idxs[idx + 3] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs_buf, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (((uintptr_t) w_down->data) % 2 != 0 || ((uintptr_t) w_gate->data) % 2 != 0) {
            return false;
        }
    }

    return true;
}

// SCALE + UNARY(silu) + MUL_MAT(w_up) + DSV4_HC_PRE (qwen4exp hc_mix)
static bool ggml_metal_fusion_check_hc_up_pre(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * scale  = nodes[0];
    const ggml_tensor * silu   = nodes[1];
    const ggml_tensor * mm     = nodes[2];
    const ggml_tensor * hc_pre = nodes[3];

    if (scale->op != GGML_OP_SCALE || silu->op != GGML_OP_UNARY ||
        mm->op != GGML_OP_MUL_MAT || hc_pre->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }

    if (ggml_get_op_params_f32(scale, 1) != 0.0f ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->src[0] != scale || silu->src[1] != nullptr ||
        mm->src[1] != silu || ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    const ggml_tensor * lo_in = scale->src[0];
    const ggml_tensor * w_up  = mm->src[0];
    const ggml_tensor * xn    = hc_pre->src[0];
    const ggml_tensor * gate  = hc_pre->src[1];

    if (!lo_in || !w_up || !xn || !gate) {
        return false;
    }

    const bool gate_reshaped = (gate != mm);
    if (gate_reshaped) {
        if (gate->op != GGML_OP_RESHAPE || gate->src[0] != mm || !ggml_is_contiguous(gate)) {
            return false;
        }
    }

    const ggml_type wt = w_up->type;
    if (wt != GGML_TYPE_Q4_K && wt != GGML_TYPE_Q5_K && wt != GGML_TYPE_Q6_K) {
        return false;
    }

    if (w_up->ne[0] % 256 != 0 || w_up->ne[0] > 4096 ||
        w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        w_up->nb[0] != ggml_type_size(wt) || ggml_is_transposed(w_up)) {
        return false;
    }

    if (lo_in->type != GGML_TYPE_F32 || lo_in->nb[0] != sizeof(float) ||
        lo_in->nb[1] % 16 != 0 ||
        lo_in->ne[0] != w_up->ne[0] || lo_in->ne[2] != 1 || lo_in->ne[3] != 1 ||
        ggml_is_transposed(lo_in)) {
        return false;
    }

    const int64_t n_embd = xn->ne[0];
    const int64_t nt     = xn->ne[2];
    if (xn->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(xn) ||
        xn->ne[1] != 4 || xn->ne[3] != 1 ||
        gate->type != GGML_TYPE_F32 ||
        gate->ne[0] != n_embd || gate->ne[1] != 4 || gate->ne[2] != nt || gate->ne[3] != 1 ||
        mm->type != GGML_TYPE_F32 || mm->ne[0] != 4*n_embd || mm->ne[1] != nt ||
        mm->ne[2] != 1 || mm->ne[3] != 1 ||
        lo_in->ne[1] != nt ||
        hc_pre->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(hc_pre) ||
        hc_pre->ne[0] != n_embd || hc_pre->ne[1] != nt || hc_pre->ne[2] != 1 || hc_pre->ne[3] != 1) {
        return false;
    }

    if ((scale->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (silu->flags  & GGML_TENSOR_FLAG_OUTPUT) ||
        (mm->flags    & GGML_TENSOR_FLAG_OUTPUT) ||
        (gate_reshaped && (gate->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 3];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int     sub_idxs[GGML_METAL_FUSION_MAX];
    ggml_op sub_ops [GGML_METAL_FUSION_MAX];
    int     n_sub = 0;
    int     k_ne  = 0;
    for (int raw = raw_start; raw <= raw_end; ++raw) {
        const ggml_tensor * t = gf->nodes[raw];
        const bool is_ne = (k_ne < 4 && node_idxs[idx + k_ne] == raw);
        if (is_ne) {
            ++k_ne;
        }
        if (is_ne || (gate_reshaped && t == gate)) {
            sub_idxs[n_sub]  = raw;
            sub_ops[n_sub++] = t->op;
        }
    }
    const int outputs_buf[1] = { node_idxs[idx + 3] };
    if (k_ne != 4 || !ggml_can_fuse_subgraph_ext(gf, sub_idxs, n_sub, sub_ops, outputs_buf, 1)) {
        return false;
    }
    for (int j = 0; j < n_sub - 1; ++j) {
        if (ggml_node_get_use_count(gf, sub_idxs[j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (nt < 1 || nt > 16) {
            return false;
        }
        if (((uintptr_t) w_up->data) % 2 != 0) {
            return false;
        }
    }

    return true;
}

// CUSTOM(ggml_internal_top_k_rows I32) + CUSTOM(ggml_internal_top_k_rows F16/F32)
static bool ggml_metal_fusion_check_top_k_rows_pair(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * n0 = nodes[0];
    const ggml_tensor * n1 = nodes[1];

    if (n0->op != GGML_OP_CUSTOM || n1->op != GGML_OP_CUSTOM) {
        return false;
    }

    const char * id0 = ggml_internal_op_id(n0);
    const char * id1 = ggml_internal_op_id(n1);
    if (!id0 || !id1 ||
        strcmp(id0, "ggml_internal_top_k_rows") != 0 ||
        strcmp(id1, "ggml_internal_top_k_rows") != 0) {
        return false;
    }

    const bool ord01 = (n0->type == GGML_TYPE_I32 && (n1->type == GGML_TYPE_F16 || n1->type == GGML_TYPE_F32));
    const bool ord10 = (n1->type == GGML_TYPE_I32 && (n0->type == GGML_TYPE_F16 || n0->type == GGML_TYPE_F32));
    if (!ord01 && !ord10) {
        return false;
    }

    if (n0->nb[0] != ggml_type_size(n0->type) || n1->nb[0] != ggml_type_size(n1->type)) {
        return false;
    }

    for (int s = 0; s < 4; ++s) {
        if (n0->src[s] != n1->src[s]) {
            return false;
        }
    }

    const int32_t n_kv0    = ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t n_group0 = ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t n_kv1    = ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t n_group1 = ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 1);

    if (n_kv0 != n_kv1 || n_group0 != n_group1 ||
        n0->ne[0] != n1->ne[0] || n0->ne[2] != n1->ne[2] || n0->ne[3] != n1->ne[3]) {
        return false;
    }

    const int outputs_buf[2] = { node_idxs[idx + 0], node_idxs[idx + 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), outputs_buf, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(n0, n1)) {
            return false;
        }
    }

    return true;
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };
static const std::vector<ggml_op> ops_gdn_cache_replay = {
    GGML_OP_GATED_DELTA_NET, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY
};
static const std::vector<ggml_op> ops_gdn_gate_4_pre = {
    GGML_OP_UNARY, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_gdn_gate_4_post = {
    GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_gdn_gate_3 = {
    GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL
};

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_ssm_conv_state = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_ssm_conv_hist = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
    GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY
};

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_swiglu = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
static const std::vector<ggml_op> ops_mul_mat_gated = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_mat_id_swiglu = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
static const std::vector<ggml_op> ops_hc_up_pre = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_top_k_rows_pair = { GGML_OP_CUSTOM, GGML_OP_CUSTOM };

static const std::vector<ggml_op> ops_hc_post_gate_4 = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST
};
static const std::vector<ggml_op> ops_hc_post_gate_3 = {
    GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST
};
static const std::vector<ggml_op> ops_hc_post_gate_norm_mul_6 = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_hc_post_gate_norm_mul_5 = {
    GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_rms_norm_gated = {
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_sigmoid_mul = {
    GGML_OP_UNARY, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_sigmoid_mul_add = {
    GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_scale_unary = {
    GGML_OP_SCALE, GGML_OP_UNARY
};

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE,        ops_gdn_cache,           {0},           true, ggml_metal_fusion_check_gdn_cache    },
    { GGML_METAL_FUSION_GDN_CACHE_REPLAY, ops_gdn_cache_replay,    {0,1,2,3,4},   true, ggml_metal_fusion_check_gdn_cache    },
    { GGML_METAL_FUSION_GDN_GATE,         ops_gdn_gate_4_pre,      {0},           true, ggml_metal_fusion_check_gdn_gate     },
    { GGML_METAL_FUSION_GDN_GATE,         ops_gdn_gate_4_post,     {2},           true, ggml_metal_fusion_check_gdn_gate     },
    { GGML_METAL_FUSION_GDN_GATE,         ops_gdn_gate_3,          {},            true, ggml_metal_fusion_check_gdn_gate     },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU,  ops_ssm_conv_silu,  {},  false, ggml_metal_fusion_check_ssm_conv_silu  },
    { GGML_METAL_FUSION_SSM_CONV_STATE, ops_ssm_conv_state, {1}, true,  ggml_metal_fusion_check_ssm_conv_state },
    { GGML_METAL_FUSION_SSM_CONV_HIST,  ops_ssm_conv_hist,  {2}, true,  ggml_metal_fusion_check_ssm_conv_hist  },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_MUL_MAT_SWIGLU,        ops_mul_mat_swiglu,          {},  true,  ggml_metal_fusion_check_mul_mat_swiglu        },
    { GGML_METAL_FUSION_MUL_MAT_GATED,         ops_mul_mat_gated,           {},  true,  ggml_metal_fusion_check_mul_mat_gated         },
    { GGML_METAL_FUSION_MUL_MAT_ID_SWIGLU,     ops_mul_mat_id_swiglu,       {},  true,  ggml_metal_fusion_check_mul_mat_id_swiglu     },
    { GGML_METAL_FUSION_HC_UP_PRE,             ops_hc_up_pre,               {},  true,  ggml_metal_fusion_check_hc_up_pre             },
    { GGML_METAL_FUSION_TOP_K_ROWS_PAIR,       ops_top_k_rows_pair,         {0}, true,  ggml_metal_fusion_check_top_k_rows_pair       },
    { GGML_METAL_FUSION_HC_POST_GATE,          ops_hc_post_gate_4,          {},  true,  ggml_metal_fusion_check_hc_post_gate          },
    { GGML_METAL_FUSION_HC_POST_GATE,          ops_hc_post_gate_3,          {},  true,  ggml_metal_fusion_check_hc_post_gate          },
    { GGML_METAL_FUSION_HC_POST_GATE_NORM_MUL, ops_hc_post_gate_norm_mul_6, {3}, true,  ggml_metal_fusion_check_hc_post_gate_norm_mul },
    { GGML_METAL_FUSION_HC_POST_GATE_NORM_MUL, ops_hc_post_gate_norm_mul_5, {2}, true,  ggml_metal_fusion_check_hc_post_gate_norm_mul },
    { GGML_METAL_FUSION_RMS_NORM_GATED,        ops_rms_norm_gated,          {},  true,  ggml_metal_fusion_check_rms_norm_gated        },
    { GGML_METAL_FUSION_SIGMOID_MUL,           ops_sigmoid_mul,             {},  true,  ggml_metal_fusion_check_sigmoid_mul           },
    { GGML_METAL_FUSION_SIGMOID_MUL_ADD,       ops_sigmoid_mul_add,         {},  true,  ggml_metal_fusion_check_sigmoid_mul           },
    { GGML_METAL_FUSION_SCALE_UNARY,           ops_scale_unary,             {},  false, ggml_metal_fusion_check_scale_unary           },
};

// ---- graph gather pass ----------------------------------------------------

static const ggml_tensor * ggml_metal_view_root(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static int ggml_metal_node_idx(const ggml_cgraph * gf, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, gf->n_nodes); ++j) {
        if (gf->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes in `moved_order` (desired final order right before `end`, all at indices < end)
// while keeping all other nodes in their original relative order; `state` (if non-null) is written
// in place by the moved nodes, so no node left in between may read or write it.
static bool ggml_metal_gather_nodes_ordered(
        ggml_cgraph * gf, const std::vector<int> & moved_order, int end, const ggml_tensor * state) {
    if (moved_order.empty()) {
        return false;
    }

    int start = end;
    for (int idx : moved_order) {
        if (idx < 0 || idx >= end) {
            return false;
        }
        start = std::min(start, idx);
    }

    std::vector<ggml_tensor *> run;
    run.reserve(moved_order.size());
    for (int idx : moved_order) {
        run.push_back(gf->nodes[idx]);
    }

    auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };

    std::vector<ggml_tensor *> kept;
    for (int j = start; j < end; ++j) {
        if (!is_moved(gf->nodes[j])) {
            kept.push_back(gf->nodes[j]);
        }
    }
    if ((int) (kept.size() + run.size()) != end - start) {
        return false; // duplicate index in moved_order
    }

    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_metal_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_metal_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), gf->nodes + start);
    std::copy(run.begin(),  run.end(),  gf->nodes + start + kept.size());
    return true;
}

static void ggml_metal_gather_ssm_conv_state(
        ggml_cgraph * gf, int silu_idx,
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *)) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = gf->nodes[silu_idx];
    const ggml_tensor * conv = gf->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE &&
        gf->nodes[silu_idx - 2] == cat && gf->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = (end == silu_idx - 3);
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : (cat->src[1] ? cat->src[1]->src[0] : nullptr);
    if (!x || x->ne[1] > 32 || (hist ? win->op != GGML_OP_GET_ROWS : (!cat->src[1] || cat->src[1]->op != GGML_OP_TRANSPOSE))) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_metal_node_idx(gf, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = gf->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }

    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int pos = ggml_metal_node_idx(gf, t, moved.empty() ? lo : moved.back() + 1, end);
        if (pos < 0) {
            return;
        }
        moved.push_back(pos);
    }

    if (ggml_metal_gather_nodes_ordered(gf, moved, end, ggml_metal_view_root(cpy->src[1]))) {
        add_alloc_dep(user_data, const_cast<ggml_tensor *>(x), silu);
        add_alloc_dep(user_data, const_cast<ggml_tensor *>(hist ? win->src[0] : cat->src[0]), silu);
        if (hist && win->src[1]) {
            add_alloc_dep(user_data, const_cast<ggml_tensor *>(win->src[1]), silu);
        }
    }
}

void ggml_metal_fusion_gather(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_UNARY) {
            ggml_metal_gather_ssm_conv_state(gf, i, user_data, add_alloc_dep);
        }
    }

    // pin external inputs for view-tolerant fusions (RMS_NORM_GATED, HC_POST_GATE_NORM_MUL, SIGMOID_MUL[_ADD], GDN_GATE)
    auto next_ne = [&](int pos) -> int {
        for (int j = pos + 1; j < gf->n_nodes; ++j) {
            if (!ggml_op_is_empty(gf->nodes[j]->op)) {
                return j;
            }
        }
        return -1;
    };
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n0 = gf->nodes[i];
        if (n0->op == GGML_OP_RMS_NORM) {
            int i1 = next_ne(i);
            int i2 = i1 >= 0 ? next_ne(i1) : -1;
            int i3 = i2 >= 0 ? next_ne(i2) : -1;
            if (i3 >= 0 && gf->nodes[i1]->op == GGML_OP_MUL &&
                gf->nodes[i2]->op == GGML_OP_UNARY && gf->nodes[i3]->op == GGML_OP_MUL) {
                ggml_tensor * last = gf->nodes[i3];
                if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                if (gf->nodes[i1]->src[0] && gf->nodes[i1]->src[0] != n0) add_alloc_dep(user_data, gf->nodes[i1]->src[0], last);
                if (gf->nodes[i1]->src[1] && gf->nodes[i1]->src[1] != n0) add_alloc_dep(user_data, gf->nodes[i1]->src[1], last);
                if (gf->nodes[i2]->src[0]) add_alloc_dep(user_data, gf->nodes[i2]->src[0], last);
            }
        } else if (n0->op == GGML_OP_UNARY && ggml_get_unary_op(n0) == GGML_UNARY_OP_SIGMOID) {
            int i1 = next_ne(i);
            if (i1 >= 0 && gf->nodes[i1]->op == GGML_OP_MUL) {
                int i2 = next_ne(i1);
                ggml_tensor * last = (i2 >= 0 && gf->nodes[i2]->op == GGML_OP_ADD) ? gf->nodes[i2] : gf->nodes[i1];
                if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                if (gf->nodes[i1]->src[0] && gf->nodes[i1]->src[0] != n0) add_alloc_dep(user_data, gf->nodes[i1]->src[0], last);
                if (gf->nodes[i1]->src[1] && gf->nodes[i1]->src[1] != n0) add_alloc_dep(user_data, gf->nodes[i1]->src[1], last);
                if (last != gf->nodes[i1]) {
                    if (last->src[0] && last->src[0] != gf->nodes[i1]) add_alloc_dep(user_data, last->src[0], last);
                    if (last->src[1] && last->src[1] != gf->nodes[i1]) add_alloc_dep(user_data, last->src[1], last);
                }
            } else if (i1 >= 0 && gf->nodes[i1]->op == GGML_OP_ADD) {
                int i2 = next_ne(i1);
                int i3 = i2 >= 0 ? next_ne(i2) : -1;
                if (i3 >= 0 && gf->nodes[i2]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(gf->nodes[i2]) == GGML_UNARY_OP_SOFTPLUS &&
                    gf->nodes[i3]->op == GGML_OP_MUL) {
                    ggml_tensor * last = gf->nodes[i3];
                    if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                    if (gf->nodes[i1]->src[0]) add_alloc_dep(user_data, gf->nodes[i1]->src[0], last);
                    if (gf->nodes[i1]->src[1]) add_alloc_dep(user_data, gf->nodes[i1]->src[1], last);
                    if (last->src[0] && last->src[0] != gf->nodes[i2]) add_alloc_dep(user_data, last->src[0], last);
                    if (last->src[1] && last->src[1] != gf->nodes[i2]) add_alloc_dep(user_data, last->src[1], last);
                }
            }
        } else if (n0->op == GGML_OP_ADD) {
            int i1 = next_ne(i);
            int i2 = i1 >= 0 ? next_ne(i1) : -1;
            if (i2 >= 0 && gf->nodes[i1]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(gf->nodes[i1]) == GGML_UNARY_OP_SOFTPLUS &&
                gf->nodes[i2]->op == GGML_OP_MUL) {
                int i3 = next_ne(i2);
                const bool has_post_sig = (i3 >= 0 && gf->nodes[i3]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(gf->nodes[i3]) == GGML_UNARY_OP_SIGMOID);
                ggml_tensor * last = has_post_sig ? gf->nodes[i3] : gf->nodes[i2];
                if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                if (n0->src[1]) add_alloc_dep(user_data, n0->src[1], last);
                if (gf->nodes[i2]->src[0] && gf->nodes[i2]->src[0] != gf->nodes[i1]) add_alloc_dep(user_data, gf->nodes[i2]->src[0], last);
                if (gf->nodes[i2]->src[1] && gf->nodes[i2]->src[1] != gf->nodes[i1]) add_alloc_dep(user_data, gf->nodes[i2]->src[1], last);
                if (has_post_sig && gf->nodes[i3]->src[0]) add_alloc_dep(user_data, gf->nodes[i3]->src[0], last);
            }
        } else if (n0->op == GGML_OP_DSV4_HC_POST) {
            int i1 = next_ne(i);
            int i2 = i1 >= 0 ? next_ne(i1) : -1;
            if (i2 >= 0 && gf->nodes[i1]->op == GGML_OP_RMS_NORM && gf->nodes[i1]->src[0] == n0 &&
                gf->nodes[i2]->op == GGML_OP_MUL) {
                ggml_tensor * last = gf->nodes[i2];
                if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                if (n0->src[1]) add_alloc_dep(user_data, n0->src[1], last);
                if (n0->src[2] && n0->src[2]->op == GGML_OP_SCALE &&
                    n0->src[2]->src[0] && n0->src[2]->src[0]->op == GGML_OP_UNARY) {
                    ggml_tensor * p = n0->src[2]->src[0]->src[0];
                    if (p && p->op == GGML_OP_SCALE && p->src[0]) {
                        p = p->src[0];
                    }
                    if (p) add_alloc_dep(user_data, p, last);
                }
                if (last->src[0] && last->src[0] != gf->nodes[i1]) add_alloc_dep(user_data, last->src[0], last);
                if (last->src[1] && last->src[1] != gf->nodes[i1]) add_alloc_dep(user_data, last->src[1], last);
            }
        } else if (n0->op == GGML_OP_SCALE) {
            int i1 = next_ne(i);
            int i2 = i1 >= 0 ? next_ne(i1) : -1;
            int i3 = i2 >= 0 ? next_ne(i2) : -1;
            if (i3 >= 0 &&
                gf->nodes[i1]->op == GGML_OP_UNARY && ggml_get_unary_op(gf->nodes[i1]) == GGML_UNARY_OP_SILU &&
                gf->nodes[i2]->op == GGML_OP_MUL_MAT && gf->nodes[i3]->op == GGML_OP_DSV4_HC_PRE) {
                ggml_tensor * last = gf->nodes[i3];
                if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                if (gf->nodes[i2]->src[0]) add_alloc_dep(user_data, gf->nodes[i2]->src[0], last);
                if (last->src[0]) add_alloc_dep(user_data, last->src[0], last);
            }
        } else if (n0->op == GGML_OP_MUL_MAT) {
            int i1 = next_ne(i);
            int i2 = i1 >= 0 ? next_ne(i1) : -1;
            if (i2 >= 0 &&
                gf->nodes[i1]->op == GGML_OP_MUL_MAT &&
                gf->nodes[i2]->op == GGML_OP_GLU && ggml_get_glu_op(gf->nodes[i2]) == GGML_GLU_OP_SWIGLU) {
                ggml_tensor * last = gf->nodes[i2];
                if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                if (n0->src[1]) add_alloc_dep(user_data, n0->src[1], last);
                if (gf->nodes[i1]->src[0]) add_alloc_dep(user_data, gf->nodes[i1]->src[0], last);
            } else if (i2 >= 0 &&
                n0->src[1] && n0->src[1]->ne[1] >= 2 && n0->src[1]->ne[1] <= 16 &&
                gf->nodes[i1]->op == GGML_OP_MUL_MAT &&
                gf->nodes[i2]->op == GGML_OP_UNARY && ggml_get_unary_op(gf->nodes[i2]) == GGML_UNARY_OP_SIGMOID) {
                int i3 = next_ne(i2);
                if (i3 >= 0 && gf->nodes[i3]->op == GGML_OP_MUL) {
                    ggml_tensor * last = gf->nodes[i3];
                    if (n0->src[0]) add_alloc_dep(user_data, n0->src[0], last);
                    if (n0->src[1]) add_alloc_dep(user_data, n0->src[1], last);
                    if (gf->nodes[i1]->src[0]) add_alloc_dep(user_data, gf->nodes[i1]->src[0], last);
                    if (gf->nodes[i1]->src[1]) add_alloc_dep(user_data, gf->nodes[i1]->src[1], last);
                }
            }
        } else if (n0->op == GGML_OP_CUSTOM) {
            int i1 = next_ne(i);
            if (i1 >= 0 && gf->nodes[i1]->op == GGML_OP_CUSTOM) {
                const char * id0 = ggml_internal_op_id(n0);
                const char * id1 = ggml_internal_op_id(gf->nodes[i1]);
                if (id0 && id1 &&
                    strcmp(id0, "ggml_internal_top_k_rows") == 0 &&
                    strcmp(id1, "ggml_internal_top_k_rows") == 0) {
                    ggml_tensor * last = gf->nodes[i1];
                    add_alloc_dep(user_data, n0, last);
                    for (int s = 0; s < 4; ++s) {
                        if (n0->src[s]) add_alloc_dep(user_data, n0->src[s], last);
                    }
                }
            }
        }
    }
}

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

struct ggml_metal_fusion_op_index {
    std::vector<const ggml_metal_fusion *> by_op[GGML_OP_COUNT];
    std::vector<const ggml_metal_fusion *> by_raw_op[GGML_OP_COUNT];
    int max_ops[GGML_OP_COUNT] = { 0 };

    ggml_metal_fusion_op_index() {
        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if (!fusion.ops.empty()) {
                const ggml_op op0 = fusion.ops[0];
                by_op[op0].push_back(&fusion);
                const int n = (int) fusion.ops.size();
                if (n > max_ops[op0]) {
                    max_ops[op0] = n;
                }
            }
            if (!fusion.ops_all.empty()) {
                by_raw_op[fusion.ops_all[0]].push_back(&fusion);
            }
        }
    }
};

static const ggml_metal_fusion_op_index & ggml_metal_fusion_get_index() {
    static const ggml_metal_fusion_op_index index;
    return index;
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    const auto & index = ggml_metal_fusion_get_index();

    for (int i = 0; i < gf->n_nodes; ++i) {
        const auto & cands = index.by_raw_op[gf->nodes[i]->op];
        if (cands.empty()) {
            continue;
        }

        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion * fusion : cands) {
            if ((int) fusion->ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion->ops_all)) {
                best = fusion;
                best_raw = (int) fusion->ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (nodes[j]->op == GGML_OP_CPY && s == 1) {
                    continue; // CPY src[1] is the destination view, not a read source
                }
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const auto & cands = ggml_metal_fusion_get_index().by_op[gf->nodes[node_idxs[idx]]->op];
    if (cands.empty()) {
        *n_out = 1;
        return nullptr;
    }

    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion * fp : cands) {
        const ggml_metal_fusion & fusion = *fp;

        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        nodes[0] = gf->nodes[node_idxs[idx]];
        for (int j = 1; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize/chunk phase: raw node span of the single longest fusion starting at idx.
// Returning one fusion per group (rather than chaining independent fusions) keeps each fusion
// indivisible for graph reordering and chunk splitting without blocking concurrency between
// separate fusions.
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    const ggml_op op0 = gf->nodes[idx]->op;
    // a view node or non-starter op cannot start a pattern - return immediately in O(1)
    if (ggml_op_is_empty(op0)) {
        return 1;
    }

    const int max_len = ggml_metal_fusion_get_index().max_ops[op0];
    if (max_len < 2) {
        return 1;
    }

    // collect only up to max_len non-view node indices starting at idx
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < max_len; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs < 2) {
        return 1;
    }

    int len = 1;
    const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, 0, GGML_METAL_FUSION_STRUCTURAL, &len);
    if (!fusion) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (intermediate views are included)
    return idxs[len - 1] - idx + 1;
}
