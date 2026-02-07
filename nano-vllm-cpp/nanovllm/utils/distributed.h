#pragma once

#include <torch/torch.h>
#include <cstdint>

namespace nanovllm {
namespace distributed {

/**
 * Initialize distributed process group.
 *
 * @param backend Backend to use ("nccl" for GPU, "gloo" for CPU)
 * @param rank Rank of this process
 * @param world_size Total number of processes
 */
void init_process_group(const std::string& backend, int32_t rank, int32_t world_size);

/**
 * Get rank of current process.
 *
 * @return Rank (0 to world_size-1)
 */
int32_t get_rank();

/**
 * Get total number of processes.
 *
 * @return World size
 */
int32_t get_world_size();

/**
 * Check if distributed is initialized.
 *
 * @return true if distributed is initialized
 */
bool is_initialized();

/**
 * All-reduce operation (sum across all processes).
 *
 * @param tensor Tensor to reduce (in-place)
 */
void all_reduce(torch::Tensor& tensor);

/**
 * Broadcast tensor from source rank to all ranks.
 *
 * @param tensor Tensor to broadcast (in-place)
 * @param src Source rank
 */
void broadcast(torch::Tensor& tensor, int32_t src = 0);

/**
 * Destroy process group.
 */
void destroy_process_group();

/**
 * Helper function to divide and check divisibility.
 *
 * @param numerator Numerator
 * @param denominator Denominator
 * @return numerator / denominator
 * @throws std::invalid_argument if not evenly divisible
 */
inline int32_t divide(int32_t numerator, int32_t denominator) {
    if (numerator % denominator != 0) {
        throw std::invalid_argument("numerator must be divisible by denominator");
    }
    return numerator / denominator;
}

} // namespace distributed
} // namespace nanovllm
