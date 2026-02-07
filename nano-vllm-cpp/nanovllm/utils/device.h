#pragma once

#include <torch/torch.h>
#include <cstddef>

namespace nanovllm {
namespace device {

enum class DeviceType {
    CUDA,
    MPS,   // Metal Performance Shaders (macOS)
    CPU
};

// Detect available device
DeviceType get_available_device();

// Get torch device for the given rank
c10::Device get_torch_device(int rank = 0);

// Check if device supports CUDA graphs
bool supports_cuda_graphs();

// Get memory info (bytes)
struct MemoryInfo {
    size_t free;
    size_t total;
};
MemoryInfo get_memory_info(int device_id = 0);

// Synchronize device
void synchronize();

} // namespace device
} // namespace nanovllm
