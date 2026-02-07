#include "nanovllm/utils/distributed.h"
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>

#if defined(USE_NCCL) && defined(CUDA_AVAILABLE)
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#endif

// Gloo is not available in all PyTorch builds (especially macOS)
// We'll handle this without the header for now
// #include <torch/csrc/distributed/c10d/ProcessGroupGloo.hpp>

#include <stdexcept>
#include <memory>

namespace nanovllm {
namespace distributed {

namespace {
    // Global process group
    std::shared_ptr<c10d::ProcessGroup> process_group;
    int32_t rank_ = 0;
    int32_t world_size_ = 1;
}

void init_process_group(const std::string& backend, int32_t rank, int32_t world_size) {
    rank_ = rank;
    world_size_ = world_size;

    if (world_size == 1) {
        // Single process, no need for distributed
        return;
    }

#if defined(USE_NCCL) && defined(CUDA_AVAILABLE)
    if (backend == "nccl") {
        // Initialize NCCL process group
        // Note: This is a simplified version. Full implementation would need
        // to set up the rendezvous (e.g., via file store or TCP store)

        // For now, we'll rely on PyTorch's distributed initialization
        // In a real implementation, you'd do:
        // auto store = std::make_shared<c10d::FileStore>(...);
        // process_group = c10d::ProcessGroupNCCL::createProcessGroupNCCL(...);

        throw std::runtime_error("NCCL initialization requires store setup - use Python binding for now");
    }
#else
    if (backend == "nccl") {
        throw std::runtime_error("NCCL not available (requires CUDA). Use single device or gloo backend.");
    }
#endif

    if (backend == "gloo") {
        throw std::runtime_error("Gloo initialization requires store setup - use Python binding for now");
    }

    throw std::runtime_error("Unknown backend: " + backend);
}

int32_t get_rank() {
    return rank_;
}

int32_t get_world_size() {
    return world_size_;
}

bool is_initialized() {
    return process_group != nullptr || world_size_ == 1;
}

void all_reduce(torch::Tensor& tensor) {
    if (world_size_ == 1) {
        return;  // Nothing to reduce
    }

    if (!process_group) {
        throw std::runtime_error("Process group not initialized");
    }

    // Perform all-reduce (sum)
    std::vector<torch::Tensor> tensors = {tensor};
    c10d::AllreduceOptions opts;
    opts.reduceOp = c10d::ReduceOp::SUM;

    process_group->allreduce(tensors, opts)->wait();
}

void broadcast(torch::Tensor& tensor, int32_t src) {
    if (world_size_ == 1) {
        return;
    }

    if (!process_group) {
        throw std::runtime_error("Process group not initialized");
    }

    std::vector<torch::Tensor> tensors = {tensor};
    c10d::BroadcastOptions opts;
    opts.rootRank = src;

    process_group->broadcast(tensors, opts)->wait();
}

void destroy_process_group() {
    process_group.reset();
    rank_ = 0;
    world_size_ = 1;
}

} // namespace distributed
} // namespace nanovllm
