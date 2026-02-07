#pragma once

#include <torch/torch.h>
#include <optional>
#include <string>

namespace nanovllm {

/**
 * Rotary Position Embedding (RoPE).
 *
 * Encodes position information by rotating query and key vectors.
 * More effective than absolute position embeddings for long sequences.
 *
 * Reference: https://arxiv.org/abs/2104.09864
 */
class RotaryEmbedding : public torch::nn::Module {
public:
    /**
     * Create RoPE module.
     *
     * @param head_size Size of attention head
     * @param rotary_dim Dimension to apply rotation (typically == head_size)
     * @param max_position Maximum position to precompute
     * @param base Base frequency for rotation (typically 10000 or 1000000)
     * @param rope_scaling Optional scaling configuration (not implemented)
     */
    RotaryEmbedding(int32_t head_size, int32_t rotary_dim,
                    int32_t max_position, float base = 10000.0f,
                    const std::optional<std::string>& rope_scaling = std::nullopt);

    /**
     * Apply rotary embedding to query and key.
     *
     * @param positions Position indices for each token [num_tokens]
     * @param query Query tensor [num_tokens, num_heads, head_size]
     * @param key Key tensor [num_tokens, num_kv_heads, head_size]
     * @return Tuple of (rotated_query, rotated_key)
     */
    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor positions,
        torch::Tensor query,
        torch::Tensor key);

private:
    /**
     * Apply rotary embedding to a single tensor.
     *
     * @param x Input tensor [..., dim]
     * @param cos Cosine values
     * @param sin Sine values
     * @return Rotated tensor
     */
    static torch::Tensor apply_rotary_emb(
        torch::Tensor x,
        torch::Tensor cos,
        torch::Tensor sin);

    int32_t head_size_;
    torch::Tensor cos_sin_cache_;  ///< Precomputed [max_pos, 1, head_size] cos/sin
};

/**
 * Factory function to create RoPE with caching (mimics Python lru_cache).
 *
 * @param head_size Size of attention head
 * @param rotary_dim Dimension to apply rotation
 * @param max_position Maximum position
 * @param base Base frequency
 * @param rope_scaling Optional scaling configuration
 * @return Shared pointer to RoPE module
 */
std::shared_ptr<RotaryEmbedding> get_rope(
    int32_t head_size, int32_t rotary_dim, int32_t max_position,
    float base = 10000.0f,
    const std::optional<std::string>& rope_scaling = std::nullopt);


} // namespace nanovllm
