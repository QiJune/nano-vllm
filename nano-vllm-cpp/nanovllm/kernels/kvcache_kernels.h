#pragma once

#include <torch/torch.h>

namespace nanovllm {
namespace kernels {

/**
 * Store key and value tensors to KV cache using slot mapping.
 *
 * This kernel replaces the Triton store_kvcache_kernel. It copies K and V
 * from computation buffers into the persistent KV cache blocks.
 *
 * For each token i in [0, N):
 *   slot = slot_mapping[i]
 *   if slot != -1:
 *     k_cache[slot] = key[i]
 *     v_cache[slot] = value[i]
 *
 * Layout assumptions:
 * - key: [N, num_heads, head_dim] (contiguous in head_dim)
 * - value: [N, num_heads, head_dim] (contiguous in head_dim)
 * - k_cache/v_cache: [num_blocks, block_size, num_heads, head_dim] flattened
 * - slot_mapping: [N] (int32 or int64)
 *
 * @param key Key tensor [N, num_heads, head_dim]
 * @param value Value tensor [N, num_heads, head_dim]
 * @param k_cache Key cache [num_blocks * block_size, num_heads * head_dim]
 * @param v_cache Value cache [num_blocks * block_size, num_heads * head_dim]
 * @param slot_mapping Slot indices [N], -1 means skip
 */
void store_kvcache(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping
);

/**
 * CUDA kernel implementation (called by store_kvcache).
 * Declared here for testing purposes.
 */
#ifdef CUDA_AVAILABLE
template<typename scalar_t>
void store_kvcache_kernel_launcher(
    const scalar_t* key_ptr,
    int64_t key_stride,
    const scalar_t* value_ptr,
    int64_t value_stride,
    scalar_t* k_cache_ptr,
    scalar_t* v_cache_ptr,
    const int32_t* slot_mapping_ptr,
    int64_t N,
    int64_t D
);
#endif

/**
 * Pure PyTorch fallback implementation (works on all backends).
 * Used when CUDA is not available or for CPU/MPS devices.
 */
void store_kvcache_torch(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping
);

} // namespace kernels
} // namespace nanovllm
