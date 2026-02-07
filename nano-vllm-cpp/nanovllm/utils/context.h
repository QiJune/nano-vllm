#pragma once

#include <torch/torch.h>
#include <optional>

namespace nanovllm {

/**
 * Execution context passed to model layers during forward pass.
 *
 * Contains metadata needed for attention computation:
 * - Phase information (prefill vs decode)
 * - Flash attention parameters (cumulative sequence lengths)
 * - KV cache mapping (slot_mapping, block_tables, context_lens)
 *
 * This is stored in thread-local storage to avoid polluting function signatures.
 * Each thread has its own context that is set before model execution.
 */
struct ExecutionContext {
    /// Whether this is prefill (true) or decode (false) phase
    bool is_prefill = false;

    // Flash Attention parameters (prefill only)
    /// Cumulative sequence lengths for queries (shape: [batch_size + 1])
    std::optional<torch::Tensor> cu_seqlens_q;

    /// Cumulative sequence lengths for keys (shape: [batch_size + 1])
    std::optional<torch::Tensor> cu_seqlens_k;

    /// Maximum sequence length for queries
    int32_t max_seqlen_q = 0;

    /// Maximum sequence length for keys
    int32_t max_seqlen_k = 0;

    // KV cache parameters
    /// Mapping of token positions to KV cache slots (shape: [num_tokens])
    std::optional<torch::Tensor> slot_mapping;

    /// Context lengths for each sequence (shape: [batch_size])
    /// Used in decode phase for flash_attn_with_kvcache
    std::optional<torch::Tensor> context_lens;

    /// Block tables for each sequence (shape: [batch_size, max_num_blocks])
    /// Maps logical blocks to physical block IDs in KV cache
    std::optional<torch::Tensor> block_tables;

    /**
     * Reset context to default state.
     */
    void reset() {
        is_prefill = false;
        cu_seqlens_q = std::nullopt;
        cu_seqlens_k = std::nullopt;
        max_seqlen_q = 0;
        max_seqlen_k = 0;
        slot_mapping = std::nullopt;
        context_lens = std::nullopt;
        block_tables = std::nullopt;
    }
};

/**
 * Get the current thread's execution context.
 *
 * @return Reference to thread-local context
 */
ExecutionContext& get_context();

/**
 * Set the current thread's execution context.
 *
 * @param ctx Context to set
 */
void set_context(const ExecutionContext& ctx);

/**
 * Reset the current thread's execution context to default state.
 */
void reset_context();

/**
 * RAII helper to automatically reset context on scope exit.
 *
 * Example:
 *   {
 *       ContextGuard guard;
 *       set_context(my_context);
 *       model->forward(...);
 *   } // Context automatically reset here
 */
class ContextGuard {
public:
    ContextGuard() = default;
    ~ContextGuard() { reset_context(); }

    // Disable copy and move
    ContextGuard(const ContextGuard&) = delete;
    ContextGuard& operator=(const ContextGuard&) = delete;
    ContextGuard(ContextGuard&&) = delete;
    ContextGuard& operator=(ContextGuard&&) = delete;
};

} // namespace nanovllm
