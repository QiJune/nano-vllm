#include "nanovllm/layers/rotary_embedding.h"
#include <cmath>
#include <unordered_map>
#include <mutex>

namespace nanovllm {

RotaryEmbedding::RotaryEmbedding(int32_t head_size, int32_t rotary_dim,
                                 int32_t max_position, float base,
                                 const std::optional<std::string>& rope_scaling)
    : head_size_(head_size) {

    if (rotary_dim != head_size) {
        throw std::invalid_argument("rotary_dim must equal head_size");
    }

    if (rope_scaling.has_value()) {
        throw std::runtime_error("rope_scaling not yet implemented");
    }

    // Compute inverse frequencies
    // inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2) / rotary_dim))
    auto inv_freq = torch::empty({rotary_dim / 2}, torch::kFloat32);
    for (int32_t i = 0; i < rotary_dim / 2; i++) {
        float exponent = static_cast<float>(2 * i) / static_cast<float>(rotary_dim);
        inv_freq[i] = 1.0f / std::pow(base, exponent);
    }

    // Compute frequencies for all positions
    // t = torch.arange(max_position)
    auto t = torch::arange(max_position, torch::kFloat32);

    // freqs = torch.einsum("i,j -> ij", t, inv_freq)
    auto freqs = torch::einsum("i,j->ij", {t, inv_freq});

    // Compute cos and sin
    auto cos = freqs.cos();
    auto sin = freqs.sin();

    // Concatenate and add dimension: [max_pos, rotary_dim]
    auto cache = torch::cat({cos, sin}, /*dim=*/-1);
    cache = cache.unsqueeze(1);  // [max_pos, 1, rotary_dim]

    // Register as buffer (not a parameter, but part of module state)
    register_buffer("cos_sin_cache", cache);
    cos_sin_cache_ = cache;
}

torch::Tensor RotaryEmbedding::apply_rotary_emb(
    torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {

    // Split into two halves
    auto chunks = x.to(torch::kFloat32).chunk(2, /*dim=*/-1);
    auto x1 = chunks[0];
    auto x2 = chunks[1];

    // Apply rotation
    auto y1 = x1 * cos - x2 * sin;
    auto y2 = x2 * cos + x1 * sin;

    // Concatenate and convert back to original dtype
    return torch::cat({y1, y2}, /*dim=*/-1).to(x.dtype());
}

std::tuple<torch::Tensor, torch::Tensor> RotaryEmbedding::forward(
    torch::Tensor positions, torch::Tensor query, torch::Tensor key) {

    // Index into precomputed cache: [num_tokens, 1, head_size]
    //
    // Note: MPS backend may have limitations with index_select when tensors
    // are on different devices. We ensure cache is on the same device as positions.
    // This is a known PyTorch MPS limitation as of 2.4.0.
    torch::Tensor cos_sin;
    if (positions.device() != cos_sin_cache_.device()) {
        // Move cache to same device as positions (one-time cost)
        cos_sin_cache_ = cos_sin_cache_.to(positions.device());
        cos_sin = cos_sin_cache_.index_select(0, positions);
    } else {
        cos_sin = cos_sin_cache_.index_select(0, positions);
    }

    // Split into cos and sin
    auto chunks = cos_sin.chunk(2, /*dim=*/-1);
    auto cos = chunks[0];
    auto sin = chunks[1];

    // Apply rotation to query and key
    // This matches the Python implementation in layers/rotary_embedding.py
    query = apply_rotary_emb(query, cos, sin);
    key = apply_rotary_emb(key, cos, sin);

    return std::make_tuple(query, key);
}

// Factory with caching (thread-safe)
std::shared_ptr<RotaryEmbedding> get_rope(
    int32_t head_size, int32_t rotary_dim, int32_t max_position,
    float base, const std::optional<std::string>& rope_scaling) {

    // Simple cache key (in practice, could use a hash)
    struct CacheKey {
        int32_t head_size;
        int32_t rotary_dim;
        int32_t max_position;
        float base;

        bool operator==(const CacheKey& other) const {
            return head_size == other.head_size &&
                   rotary_dim == other.rotary_dim &&
                   max_position == other.max_position &&
                   std::abs(base - other.base) < 1e-6f;
        }
    };

    struct CacheKeyHash {
        std::size_t operator()(const CacheKey& k) const {
            return std::hash<int32_t>()(k.head_size) ^
                   std::hash<int32_t>()(k.rotary_dim) ^
                   std::hash<int32_t>()(k.max_position) ^
                   std::hash<float>()(k.base);
        }
    };

    static std::unordered_map<CacheKey, std::shared_ptr<RotaryEmbedding>,
                              CacheKeyHash> cache;
    static std::mutex cache_mutex;

    CacheKey key{head_size, rotary_dim, max_position, base};

    std::lock_guard<std::mutex> lock(cache_mutex);

    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    // Create new instance
    auto rope = std::make_shared<RotaryEmbedding>(
        head_size, rotary_dim, max_position, base, rope_scaling);

    cache[key] = rope;
    return rope;
}

} // namespace nanovllm
