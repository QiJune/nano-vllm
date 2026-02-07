#pragma once

#include <torch/torch.h>
#include <string>
#include <map>
#include <vector>

namespace nanovllm {
namespace safetensors {

/**
 * Metadata for a single tensor in a safetensors file.
 */
struct TensorInfo {
    std::string dtype;          // Data type: "BF16", "F16", "F32", "I32", "I64", etc.
    std::vector<int64_t> shape; // Tensor shape
    size_t offset_start;        // Start offset in data section
    size_t offset_end;          // End offset in data section
};

/**
 * SafeTensors file loader.
 *
 * Format:
 * - 8 bytes: header size (little-endian uint64)
 * - N bytes: JSON header with tensor metadata
 * - Remaining bytes: raw tensor data (contiguous)
 */
class SafeTensorsLoader {
public:
    /**
     * Load a safetensors file.
     *
     * @param file_path Path to .safetensors file
     * @return Map of tensor names to tensors
     */
    static std::map<std::string, torch::Tensor> load(const std::string& file_path);

    /**
     * Load only specific tensors from a safetensors file.
     *
     * @param file_path Path to .safetensors file
     * @param tensor_names Names of tensors to load
     * @return Map of tensor names to tensors
     */
    static std::map<std::string, torch::Tensor> load_tensors(
        const std::string& file_path,
        const std::vector<std::string>& tensor_names
    );

private:
    /**
     * Parse the JSON header and extract tensor metadata.
     */
    static std::map<std::string, TensorInfo> parse_header(const std::string& header_json);

    /**
     * Convert dtype string to torch::ScalarType.
     */
    static torch::ScalarType dtype_to_torch(const std::string& dtype);

    /**
     * Calculate tensor size in bytes.
     */
    static size_t tensor_size_bytes(const TensorInfo& info);
};

} // namespace safetensors
} // namespace nanovllm
