#pragma once

#include "nanovllm/sampling_params.h"
#include <vector>
#include <cstdint>
#include <atomic>

namespace nanovllm {

/**
 * Status of a sequence in the engine.
 */
enum class SequenceStatus {
    WAITING,   ///< Waiting to be scheduled for prefill
    RUNNING,   ///< Currently being processed (prefill or decode)
    FINISHED   ///< Generation completed (reached EOS or max_tokens)
};

/**
 * Represents a single sequence (prompt + generated tokens) being processed.
 *
 * A sequence consists of:
 * - Prompt tokens: Initial input tokens
 * - Completion tokens: Generated output tokens
 * - Block table: Mapping to KV cache blocks
 * - Sampling parameters: Controls generation behavior
 *
 * Thread-safety: Not thread-safe. External synchronization required.
 */
class Sequence {
public:
    /// Size of each KV cache block (must match Config::kvcache_block_size)
    static constexpr int BLOCK_SIZE = 256;

    /**
     * Create a new sequence from prompt tokens.
     *
     * @param token_ids Initial prompt tokens
     * @param sampling_params Parameters for token generation
     */
    explicit Sequence(std::vector<int32_t> token_ids,
                      const SamplingParams& sampling_params = SamplingParams());

    // Disable copy (sequences are uniquely owned)
    Sequence(const Sequence&) = delete;
    Sequence& operator=(const Sequence&) = delete;

    // Allow move
    Sequence(Sequence&&) noexcept = default;
    Sequence& operator=(Sequence&&) noexcept = default;

    // Accessors
    int64_t seq_id() const { return seq_id_; }
    SequenceStatus status() const { return status_; }
    void set_status(SequenceStatus status) { status_ = status; }

    const std::vector<int32_t>& token_ids() const { return token_ids_; }
    int32_t last_token() const { return last_token_; }
    int32_t num_tokens() const { return num_tokens_; }
    int32_t num_prompt_tokens() const { return num_prompt_tokens_; }
    int32_t num_cached_tokens() const { return num_cached_tokens_; }
    void set_num_cached_tokens(int32_t n) { num_cached_tokens_ = n; }

    const std::vector<int64_t>& block_table() const { return block_table_; }
    std::vector<int64_t>& block_table() { return block_table_; }

    float temperature() const { return temperature_; }
    int32_t max_tokens() const { return max_tokens_; }
    bool ignore_eos() const { return ignore_eos_; }

    // Properties
    bool is_finished() const { return status_ == SequenceStatus::FINISHED; }
    int32_t num_completion_tokens() const { return num_tokens_ - num_prompt_tokens_; }

    /**
     * Get the number of cached blocks (full blocks that are in prefix cache).
     */
    int32_t num_cached_blocks() const {
        return num_cached_tokens_ / BLOCK_SIZE;
    }

    /**
     * Get the total number of blocks needed for current token count.
     */
    int32_t num_blocks() const {
        return (num_tokens_ + BLOCK_SIZE - 1) / BLOCK_SIZE;
    }

    /**
     * Get the number of tokens in the last (partial) block.
     */
    int32_t last_block_num_tokens() const {
        return num_tokens_ - (num_blocks() - 1) * BLOCK_SIZE;
    }

    /**
     * Get tokens for a specific block.
     *
     * @param block_idx Block index (0-based)
     * @return Vector of tokens in that block
     */
    std::vector<int32_t> block(int32_t block_idx) const;

    /**
     * Append a newly generated token to the sequence.
     *
     * @param token_id Token ID to append
     */
    void append_token(int32_t token_id);

    /**
     * Get prompt tokens only.
     */
    std::vector<int32_t> prompt_token_ids() const {
        return std::vector<int32_t>(token_ids_.begin(),
                                     token_ids_.begin() + num_prompt_tokens_);
    }

    /**
     * Get completion tokens only.
     */
    std::vector<int32_t> completion_token_ids() const {
        return std::vector<int32_t>(token_ids_.begin() + num_prompt_tokens_,
                                     token_ids_.end());
    }

    /**
     * Length operator: returns number of tokens.
     */
    size_t size() const { return static_cast<size_t>(num_tokens_); }

    /**
     * Index operator: access token by index.
     */
    int32_t operator[](size_t idx) const { return token_ids_[idx]; }

private:
    static std::atomic<int64_t> seq_counter_;

    int64_t seq_id_;
    SequenceStatus status_;

    // Token data
    std::vector<int32_t> token_ids_;  ///< All tokens (prompt + completion)
    int32_t last_token_;               ///< Last token in sequence
    int32_t num_tokens_;               ///< Total number of tokens
    int32_t num_prompt_tokens_;        ///< Number of prompt tokens
    int32_t num_cached_tokens_;        ///< Number of tokens in prefix cache

    // KV cache blocks
    std::vector<int64_t> block_table_;  ///< Block IDs in KV cache

    // Sampling parameters
    float temperature_;
    int32_t max_tokens_;
    bool ignore_eos_;
};

} // namespace nanovllm
