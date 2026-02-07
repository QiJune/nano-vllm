#include "nanovllm/kernels/kvcache_kernels.h"
#include <torch/torch.h>

namespace nanovllm {
namespace kernels {

// Forward declaration for CUDA kernel (if available)
#ifdef CUDA_AVAILABLE
void store_kvcache_cuda(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping
);
#endif

void store_kvcache_torch(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping
) {
    // Validate inputs
    TORCH_CHECK(key.dim() == 3, "key must be 3D [N, num_heads, head_dim]");
    TORCH_CHECK(value.dim() == 3, "value must be 3D [N, num_heads, head_dim]");
    TORCH_CHECK(key.sizes() == value.sizes(), "key and value must have same shape");
    TORCH_CHECK(slot_mapping.dim() == 1, "slot_mapping must be 1D");
    TORCH_CHECK(slot_mapping.size(0) == key.size(0),
                "slot_mapping size must match N");

    int64_t N = key.size(0);
    int64_t num_heads = key.size(1);
    int64_t head_dim = key.size(2);

    // Reshape for cache storage
    // key: [N, num_heads, head_dim] -> [N, num_heads * head_dim]
    auto key_flat = key.reshape({N, num_heads * head_dim});
    auto value_flat = value.reshape({N, num_heads * head_dim});

    // Filter valid slots (slot != -1)
    auto valid_mask = slot_mapping != -1;
    auto valid_slots = slot_mapping.masked_select(valid_mask);

    if (valid_slots.numel() == 0) {
        return;  // No valid slots
    }

    // Get indices of valid slots
    auto valid_indices = torch::nonzero(valid_mask).squeeze(-1);

    // Get valid keys/values
    auto valid_keys = key_flat.index_select(0, valid_indices);
    auto valid_values = value_flat.index_select(0, valid_indices);

    // Store to cache using index_put
    // k_cache and v_cache are [num_blocks * block_size, num_heads * head_dim]
    k_cache.index_put_({valid_slots}, valid_keys);
    v_cache.index_put_({valid_slots}, valid_values);
}

// Main dispatch function
void store_kvcache(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping
) {
#ifdef CUDA_AVAILABLE
    // Use optimized CUDA kernel if available
    if (key.is_cuda()) {
        store_kvcache_cuda(key, value, k_cache, v_cache, slot_mapping);
        return;
    }
#endif

    // Fallback to PyTorch operations (CPU/MPS)
    store_kvcache_torch(key, value, k_cache, v_cache, slot_mapping);
}

} // namespace kernels
} // namespace nanovllm
