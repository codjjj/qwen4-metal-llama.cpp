#include "models.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }

    // Fused exact-FP32 depthwise dynamic conv (1 op instead of ~16 ops per call; CPU + Metal)
    if (hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32) {
        ggml_tensor * args[3] = { hidden, dynamic, base };
        ggml_tensor * result = ggml_custom_4d(ctx0, GGML_TYPE_F32,
                hidden_size, n_tokens, 1, 1,
                args, 3, nullptr, GGML_N_TASKS_MAX,
                const_cast<char *>("ggml_internal_dflash2_conv"));
        int32_t conv_params[4] = {
            (int32_t) block_size,
            (int32_t) kernel_size,
            (int32_t) group_size,
            (int32_t) side,
        };
        std::memcpy(&result->op_params[GGML_INTERNAL_OP_PARAMS], conv_params, sizeof(conv_params));
        return result;
    }

    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// Try zero-scatter 2-stage Q1_0 shortlist directly for DFlash2 selector:
// Q1_0 coarse [n_vocab, n_pos] -> top_k(K) -> mul_mv_gather [K, n_pos] -> top_k(16) + map back to global IDs.
// Eliminates both set_rows into 248K and the second 248K top_k!
static bool try_build_dflash2_shortlist_topk(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * cur_pos,
        int64_t top_k,
        ggml_tensor ** out_candidates,
        ggml_tensor ** out_unary) {
    if (model.d2t != nullptr) {
        return false;
    }

    ggml_tensor * output = llama_model_dflash::get_lm_head(g, model);
    const llama_model * shortlist_model = nullptr;
    if (output == model.output && model.output_q1_0 != nullptr && model.output_shortlist_k > 0) {
        shortlist_model = &model;
    } else if (g.cparams.ctx_other != nullptr) {
        const llama_model * other = llama_get_model(g.cparams.ctx_other);
        if (other != nullptr && output == other->output && other->output_q1_0 != nullptr && other->output_shortlist_k > 0) {
            shortlist_model = other;
        }
    }
    if (shortlist_model == nullptr) {
        return false;
    }

    const int64_t n_pos = cur_pos->ne[1];
    static const int64_t shortlist_max_t = []() -> int64_t {
        const char * v = std::getenv("LLAMA_OUTPUT_SHORTLIST_MAX_T");
        return (v != nullptr && v[0] != '\0') ? std::max<int64_t>(1, std::atoll(v)) : 8;
    }();
    static const int64_t dflash_k_override = []() -> int64_t {
        const char * v = std::getenv("LLAMA_OUTPUT_SHORTLIST_DFLASH_K");
        return (v != nullptr && v[0] != '\0') ? std::max<int64_t>(16, std::atoll(v)) : 0;
    }();
    if (n_pos < 1 || n_pos > shortlist_max_t || cur_pos->ne[2] != 1 || cur_pos->ne[3] != 1) {
        return false;
    }
    if (g.get_weight_scale(output) != nullptr || g.get_input_scale(output) != nullptr) {
        return false;
    }
    for (const auto & lora : *g.loras) {
        if (lora.first->get_weight(output) != nullptr) {
            return false;
        }
    }
    const bool gather_ok =
        (output->type == GGML_TYPE_Q4_K || output->type == GGML_TYPE_Q6_K ||
         output->type == GGML_TYPE_Q4_0 || output->type == GGML_TYPE_Q8_0) &&
        (cur_pos->type == GGML_TYPE_F32) &&
        (output->ne[0] % ggml_blck_size(output->type) == 0);
    if (!gather_ok) {
        return false;
    }

    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
    const int64_t k_short = dflash_k_override > 0 ? dflash_k_override : (int64_t) shortlist_model->output_shortlist_k;
    if (k_short < top_k || k_short >= n_vocab) {
        return false;
    }

    ggml_context * ctx0 = g.ctx0;
    const auto & hparams = g.hparams;

    ggml_tensor * cur_mm = g.build_hadamard_input(output, cur_pos);
    ggml_tensor * approx = ggml_mul_mat(ctx0, shortlist_model->output_q1_0, cur_mm);
    if (approx->ne[0] > n_vocab) {
        approx = ggml_cont(ctx0, ggml_view_2d(ctx0, approx, n_vocab, n_pos, approx->nb[1], 0));
    }

    ggml_tensor * top_idx = ggml_top_k(ctx0, approx, (int) k_short);

    ggml_tensor * gather_args[3] = { output, cur_mm, top_idx };
    ggml_tensor * sub_logits = ggml_custom_4d(ctx0, GGML_TYPE_F32,
            k_short, n_pos, 1, 1,
            gather_args, 3, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_mul_mv_gather"));

    // Apply DFlash2 logit transforms only to the compact [k_short, n_pos] shortlist
    if (hparams.f_logit_scale != 0.0f && hparams.f_logit_scale != 1.0f) {
        sub_logits = ggml_scale(ctx0, sub_logits, hparams.f_logit_scale);
    }
    if (hparams.f_final_logit_softcapping > 0.0f && !hparams.dflash_softcap_post) {
        sub_logits = ggml_scale(ctx0, sub_logits, 1.0f / hparams.f_final_logit_softcapping);
        sub_logits = ggml_tanh(ctx0, sub_logits);
        sub_logits = ggml_scale(ctx0, sub_logits, hparams.f_final_logit_softcapping);
    }

    // Select final top_k from compact [k_short, n_pos], then map back to global vocab IDs & exact unary scores
    ggml_tensor * local_tk = ggml_top_k(ctx0, sub_logits, (int) top_k);

    ggml_tensor * top_idx_rows = ggml_reshape_3d(ctx0, top_idx, 1, k_short, n_pos);
    ggml_tensor * candidates   = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, top_idx_rows, local_tk), top_k, n_pos);

    ggml_tensor * sub_rows = ggml_reshape_3d(ctx0, sub_logits, 1, k_short, n_pos);
    ggml_tensor * unary    = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, sub_rows, local_tk), top_k, n_pos);

    *out_candidates = candidates;
    *out_unary      = unary;
    return true;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
// When `active_only` is true, `candidates`, `unary`, and `gate_inp` cover only
// positions [1 .. block_size - 1] of each block (skipping unused position 0).
static void build_dflash2_selector_impl(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * candidates,
        ggml_tensor * unary,
        ggml_tensor * gate_inp,
        int64_t pos_per_block,
        int64_t pos_off) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * gate = g.build_lora_mm(model.dflash_selector_hidden, gate_inp);

    // Everything below indexes [.., pos_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, pos_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, pos_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  pos_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1 - pos_off, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], (1 - pos_off) * cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2 - pos_off, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    const int64_t n_blocks         = ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size       = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t top_k            = hparams.dflash_selector_top_k;

    // During DFlash2 speculative drafting (n_outputs == 0), raw logits are never consumed
    // and position 0 (the anchor token) is never read by the selector. Slice positions
    // [1 .. block_size - 1] before lm_head, top_k, and selector_hidden (-12.5% work at block=8),
    // and bypass 248K scatter completely when Q1_0 shortlist is active.
    if (n_outputs == 0 && block_size > 1 && inp_tokens != nullptr) {
        const int64_t n_active_per_block = block_size - 1;
        const int64_t n_active           = n_active_per_block * n_blocks;

        ggml_tensor * cur_active = nullptr;
        if (n_blocks == 1) {
            cur_active = ggml_view_2d(ctx0, cur, n_embd, n_active_per_block, cur->nb[1], cur->nb[1]);
        } else {
            ggml_tensor * cur_3d = ggml_reshape_3d(ctx0, cur, n_embd, tokens_per_block, n_blocks);
            cur_active = ggml_cont_2d(ctx0,
                    ggml_view_3d(ctx0, cur_3d, n_embd, n_active_per_block, n_blocks,
                            cur_3d->nb[1], cur_3d->nb[2], cur_3d->nb[1]),
                    n_embd, n_active);
        }

        ggml_tensor * candidates = nullptr;
        ggml_tensor * unary      = nullptr;
        if (!try_build_dflash2_shortlist_topk(*this, model, cur_active, top_k, &candidates, &unary)) {
            ggml_tensor * logits_active = build_logits(cur_active);
            // Active-only logits have shape [n_vocab, n_active]; clear res->t_logits since
            // n_outputs == 0 and no consumer reads raw logits.
            res->t_logits = nullptr;
            candidates = ggml_top_k(ctx0, logits_active, (int) top_k);
            ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits_active, 1, logits_active->ne[0], n_active);
            unary = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_active);
        }

        build_dflash2_selector_impl(*this, model, inp_tokens, candidates, unary, cur_active, n_active_per_block, 1);
        return;
    }

    build_logits(cur);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, (int) top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);

    build_dflash2_selector_impl(*this, model, inp_tokens, candidates, unary, res->t_embd, tokens_per_block, 0);
}
