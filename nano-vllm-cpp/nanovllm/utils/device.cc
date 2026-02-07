/**
 * Device abstraction layer for cross-platform support.
 *
 * Provides unified interface for:
 * - CUDA (Linux/Windows with NVIDIA GPUs)
 * - MPS/Metal (macOS with Apple Silicon)
 * - CPU (fallback for all platforms)
 *
 * This matches Python's approach of using torch.device() but adds
 * explicit device type detection for platform-specific optimizations.
 */

#include "nanovllm/utils/device.h"

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace nanovllm {
namespace device {

DeviceType get_available_device() {
    // Try CUDA first (highest performance)
#ifdef CUDA_AVAILABLE
    if (torch::cuda::is_available()) {
        return DeviceType::CUDA;
    }
#endif

    // Try MPS on macOS (GPU acceleration)
#ifdef __APPLE__
    if (torch::mps::is_available()) {
        return DeviceType::MPS;
    }
#endif

    // Fallback to CPU
    return DeviceType::CPU;
}

c10::Device get_torch_device(int rank) {
    // Note: This is simpler than Python's approach of setting default device
    // We return a device object that can be used in .to(device) or .device(device)
    auto device_type = get_available_device();

    switch (device_type) {
        case DeviceType::CUDA:
#ifdef CUDA_AVAILABLE
            return c10::Device(torch::kCUDA, rank);
#endif
        case DeviceType::MPS:
            // MPS doesn't support multi-device, always device 0
            return c10::Device(torch::kMPS);
        case DeviceType::CPU:
            return c10::Device(torch::kCPU);
    }

    // Default fallback (should never reach here)
    return c10::Device(torch::kCPU);
}

bool supports_cuda_graphs() {
#ifdef CUDA_AVAILABLE
    return get_available_device() == DeviceType::CUDA;
#else
    return false;
#endif
}

MemoryInfo get_memory_info(int device_id) {
    auto device_type = get_available_device();

#ifdef CUDA_AVAILABLE
    if (device_type == DeviceType::CUDA) {
        // Get CUDA memory info
        c10::cuda::CUDACachingAllocator::DeviceStats stats =
            c10::cuda::CUDACachingAllocator::getDeviceStats(device_id);

        // Get total GPU memory
        size_t free_bytes, total_bytes;
        cudaMemGetInfo(&free_bytes, &total_bytes);

        return {free_bytes, total_bytes};
    }
#endif

#ifdef __APPLE__
    if (device_type == DeviceType::MPS) {
        // Get macOS physical memory
        int64_t physical_memory = 0;
        size_t len = sizeof(physical_memory);
        if (sysctlbyname("hw.memsize", &physical_memory, &len, nullptr, 0) == 0) {
            // Estimate: assume 75% of physical memory is available
            size_t total = static_cast<size_t>(physical_memory);
            size_t free = total * 3 / 4;
            return {free, total};
        }
    }
#endif

    // CPU fallback: estimate available memory
    // This is a conservative estimate - real implementation could use platform APIs
    return {8ULL * 1024 * 1024 * 1024, 16ULL * 1024 * 1024 * 1024};  // 8GB free, 16GB total
}

void synchronize() {
#ifdef CUDA_AVAILABLE
    if (get_available_device() == DeviceType::CUDA) {
        torch::cuda::synchronize();
        return;
    }
#endif

#ifdef __APPLE__
    if (get_available_device() == DeviceType::MPS) {
        // MPS synchronization (if needed)
        // Currently PyTorch MPS operations are synchronous
        return;
    }
#endif

    // CPU: no-op (operations are already synchronous)
}

} // namespace device
} // namespace nanovllm
