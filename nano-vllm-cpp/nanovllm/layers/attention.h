#pragma once

#include <torch/torch.h>
#include "nanovllm/kernels/kvcache_kernels.h"
#include "nanovllm/utils/context.h"

namespace nanovllm {

/**
 * Multi-head attention with Flash Attention and KV caching.
 *
 * Supports two modes:
 * 1. Prefill: Process full prompt using flash_attn_varlen_func
 *    - Handles variable-length sequences in batch
 *    - Supports prefix caching (reuses cached K/V blocks)
 *
 * 2. Decode: Generate one token using flash_attn_with_kvcache
 *    - Reads from cached K/V for context
 *    - Only computes attention for new token
 *
 * KV cache layout:
 * - k_cache/v_cache: [num_blocks, block_size, num_kv_heads, head_dim]
 * - Block tables in execution context map sequences to cache blocks
 */
class Attention : public torch::nn::Module {
public:
    /**
     * Create attention layer.
     *
     * @param num_heads Number of attention heads (after TP sharding)
     * @param head_dim Dimension of each head
     * @param scale Attention scale factor (typically 1/sqrt(head_dim))
     * @param num_kv_heads Number of KV heads (for GQA/MQA)
     */
    Attention(int32_t num_heads, int32_t head_dim, float scale, int32_t num_kv_heads);

    /**
     * Set KV cache buffers.
     *
     * Called during initialization by ModelRunner.
     *
     * @param k_cache Key cache tensor
     * @param v_cache Value cache tensor
     */
    void set_kv_cache(torch::Tensor k_cache, torch::Tensor v_cache);

    /**
     * Forward pass.
     *
     * Uses execution context to determine mode and get metadata.
     *
     * @param q Query tensor [num_tokens, num_heads, head_dim]
     * @param k Key tensor [num_tokens, num_kv_heads, head_dim]
     * @param v Value tensor [num_tokens, num_kv_heads, head_dim]
     * @return Output tensor [num_tokens, num_heads, head_dim]
     */
    torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v);

private:
    /**
     * Prefill forward pass using Flash Attention variable-length.
     */
    torch::Tensor forward_prefill(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                  const ExecutionContext& ctx);

    /**
     * Decode forward pass using Flash Attention with KV cache.
     */
    torch::Tensor forward_decode(torch::Tensor q,
                                const ExecutionContext& ctx);

    /**
     * Prefill forward pass using PyTorch SDPA (fallback for CPU/MPS).
     */
    torch::Tensor forward_prefill_sdpa(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                       const ExecutionContext& ctx);

    /**
     * Decode forward pass using PyTorch SDPA (fallback for CPU/MPS).
     */
    torch::Tensor forward_decode_sdpa(torch::Tensor q,
                                     const ExecutionContext& ctx);

    int32_t num_heads_;
    int32_t head_dim_;
    float scale_;
    int32_t num_kv_heads_;
    int32_t block_size_;  ///< KV cache block size

    torch::Tensor k_cache_;  ///< Key cache
    torch::Tensor v_cache_;  ///< Value cache
};


/**
 * Flash Attention function declarations.
 * These are placeholders for Flash Attention C++ API.
 * In practice, you'd link against flash-attn library.
 */
#ifdef USE_FLASH_ATTN

/**
 * Flash Attention for variable-length sequences (prefill).
 *
 * @param q Query [total_q, num_heads, head_dim]
 * @param k Key [total_k, num_kv_heads, head_dim]
 * @param v Value [total_k, num_kv_heads, head_dim]
 * @param cu_seqlens_q Cumulative sequence lengths for queries [batch_size + 1]
 * @param cu_seqlens_k Cumulative sequence lengths for keys [batch_size + 1]
 * @param max_seqlen_q Maximum query sequence length
 * @param max_seqlen_k Maximum key sequence length
 * @param softmax_scale Attention scale
 * @param causal Whether to use causal masking
 * @param block_table Optional block table for prefix caching [batch_size, max_blocks]
 * @return Output [total_q, num_heads, head_dim]
 */
torch::Tensor flash_attn_varlen_func(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor cu_seqlens_q,
    torch::Tensor cu_seqlens_k,
    int32_t max_seqlen_q,
    int32_t max_seqlen_k,
    float softmax_scale,
    bool causal,
    torch::Tensor block_table = torch::Tensor()
);

/**
 * Flash Attention with KV cache (decode).
 *
 * @param q Query [batch_size, 1, num_heads, head_dim]
 * @param k_cache Key cache [num_blocks, block_size, num_kv_heads, head_dim]
 * @param v_cache Value cache [num_blocks, block_size, num_kv_heads, head_dim]
 * @param cache_seqlens Context lengths [batch_size]
 * @param block_table Block table [batch_size, max_blocks]
 * @param softmax_scale Attention scale
 * @param causal Whether to use causal masking
 * @return Output [batch_size, 1, num_heads, head_dim]
 */
torch::Tensor flash_attn_with_kvcache(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor cache_seqlens,
    torch::Tensor block_table,
    float softmax_scale,
    bool causal
);

#endif // USE_FLASH_ATTN

} // namespace nanovllm
