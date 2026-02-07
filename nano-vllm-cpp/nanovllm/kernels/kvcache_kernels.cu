#include "nanovllm/kernels/kvcache_kernels.h"

#ifdef CUDA_AVAILABLE
#include <cuda_runtime.h>
#include <stdexcept>

namespace nanovllm {
namespace kernels {

/**
 * CUDA kernel for storing K/V to cache.
 *
 * Each thread handles one token (one K/V pair).
 * Uses vectorized loads/stores for efficiency.
 */
template<typename scalar_t>
__global__ void store_kvcache_kernel(
    const scalar_t* __restrict__ key_ptr,
    int64_t key_stride,
    const scalar_t* __restrict__ value_ptr,
    int64_t value_stride,
    scalar_t* __restrict__ k_cache_ptr,
    scalar_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ slot_mapping_ptr,
    int64_t N,
    int64_t D
) {
    int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    // Get slot for this token
    int32_t slot = slot_mapping_ptr[idx];

    // Skip if slot is -1 (no cache for this token)
    if (slot == -1) {
        return;
    }

    // Calculate offsets
    const scalar_t* key_src = key_ptr + idx * key_stride;
    const scalar_t* value_src = value_ptr + idx * value_stride;
    scalar_t* key_dst = k_cache_ptr + slot * D;
    scalar_t* value_dst = v_cache_ptr + slot * D;

    // Copy D elements (num_heads * head_dim)
    // Use vectorized loads/stores when possible
    constexpr int VEC_SIZE = sizeof(float4) / sizeof(scalar_t);

    // Vectorized copy (if aligned and D is multiple of VEC_SIZE)
    if (D % VEC_SIZE == 0 &&
        reinterpret_cast<uintptr_t>(key_src) % sizeof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(value_src) % sizeof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(key_dst) % sizeof(float4) == 0 &&
        reinterpret_cast<uintptr_t>(value_dst) % sizeof(float4) == 0) {

        const float4* key_src_vec = reinterpret_cast<const float4*>(key_src);
        const float4* value_src_vec = reinterpret_cast<const float4*>(value_src);
        float4* key_dst_vec = reinterpret_cast<float4*>(key_dst);
        float4* value_dst_vec = reinterpret_cast<float4*>(value_dst);

        int64_t num_vec = D / VEC_SIZE;
        for (int64_t i = 0; i < num_vec; i++) {
            key_dst_vec[i] = key_src_vec[i];
            value_dst_vec[i] = value_src_vec[i];
        }
    } else {
        // Scalar copy
        for (int64_t i = 0; i < D; i++) {
            key_dst[i] = key_src[i];
            value_dst[i] = value_src[i];
        }
    }
}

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
) {
    // Launch configuration
    constexpr int BLOCK_SIZE = 256;
    int num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    store_kvcache_kernel<scalar_t><<<num_blocks, BLOCK_SIZE>>>(
        key_ptr, key_stride,
        value_ptr, value_stride,
        k_cache_ptr, v_cache_ptr,
        slot_mapping_ptr,
        N, D
    );

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA kernel error: " +
                                std::string(cudaGetErrorString(err)));
    }
}

// Explicit template instantiations
template void store_kvcache_kernel_launcher<float>(
    const float*, int64_t, const float*, int64_t,
    float*, float*, const int32_t*, int64_t, int64_t);

template void store_kvcache_kernel_launcher<c10::Half>(
    const c10::Half*, int64_t, const c10::Half*, int64_t,
    c10::Half*, c10::Half*, const int32_t*, int64_t, int64_t);

template void store_kvcache_kernel_launcher<c10::BFloat16>(
    const c10::BFloat16*, int64_t, const c10::BFloat16*, int64_t,
    c10::BFloat16*, c10::BFloat16*, const int32_t*, int64_t, int64_t);

} // namespace kernels
} // namespace nanovllm
#endif // CUDA_AVAILABLE

// ============================================================================
// CUDA-specific interface
// ============================================================================

namespace nanovllm {
namespace kernels {

void store_kvcache_cuda(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor slot_mapping
) {
#ifdef CUDA_AVAILABLE
    // Use optimized CUDA kernel if available
    if (key.is_cuda()) {
        // Validate inputs
        TORCH_CHECK(key.dim() == 3, "key must be 3D [N, num_heads, head_dim]");
        TORCH_CHECK(value.dim() == 3, "value must be 3D [N, num_heads, head_dim]");
        TORCH_CHECK(key.sizes() == value.sizes(), "key and value must have same shape");
        TORCH_CHECK(slot_mapping.dim() == 1, "slot_mapping must be 1D");
        TORCH_CHECK(slot_mapping.size(0) == key.size(0),
                    "slot_mapping size must match N");

        // Check device
        TORCH_CHECK(value.is_cuda(), "value must be on CUDA");
        TORCH_CHECK(k_cache.is_cuda(), "k_cache must be on CUDA");
        TORCH_CHECK(v_cache.is_cuda(), "v_cache must be on CUDA");
        TORCH_CHECK(slot_mapping.is_cuda(), "slot_mapping must be on CUDA");

        // Check contiguity
        TORCH_CHECK(key.stride(2) == 1, "key must be contiguous in head_dim");
        TORCH_CHECK(value.stride(2) == 1, "value must be contiguous in head_dim");

        int64_t N = key.size(0);
        int64_t num_heads = key.size(1);
        int64_t head_dim = key.size(2);
        int64_t D = num_heads * head_dim;

        // Get strides
        int64_t key_stride = key.stride(0);
        int64_t value_stride = value.stride(0);

        // Ensure slot_mapping is int32
        auto slot_mapping_i32 = slot_mapping.to(torch::kInt32);

        // Dispatch based on dtype
        AT_DISPATCH_FLOATING_TYPES_AND2(
            at::ScalarType::Half,
            at::ScalarType::BFloat16,
            key.scalar_type(),
            "store_kvcache",
            [&] {
                store_kvcache_kernel_launcher<scalar_t>(
                    key.data_ptr<scalar_t>(),
                    key_stride,
                    value.data_ptr<scalar_t>(),
                    value_stride,
                    k_cache.data_ptr<scalar_t>(),
                    v_cache.data_ptr<scalar_t>(),
                    slot_mapping_i32.data_ptr<int32_t>(),
                    N,
                    D
                );
            }
        );
    }
}

} // namespace kernels
} // namespace nanovllm
#endif // CUDA_AVAILABLE
