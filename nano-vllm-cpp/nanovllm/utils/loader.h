#pragma once

#include <torch/torch.h>
#include <string>
#include <vector>
#include <map>
#include <variant>

namespace nanovllm {

/**
 * Weight loader for loading model weights from disk.
 *
 * Supports:
 * - PyTorch .pt files (via torch::load)
 * - Safetensors files (with external library or fallback)
 * - Packed modules (e.g., QKV, gate_up)
 * - Tensor parallel weight sharding
 */
class WeightLoader {
public:
    /**
     * Load weights from a model directory.
     *
     * Searches for .safetensors or .pt files and loads them into the model.
     * Handles packed modules by mapping weight names appropriately.
     *
     * @param model Module to load weights into
     * @param model_path Directory containing weight files
     */
    static void load_model(torch::nn::Module& model, const std::string& model_path);

    /**
     * Load a single weight file (.pt format).
     *
     * @param file_path Path to .pt file
     * @return Map of weight name to tensor
     */
    static std::map<std::string, torch::Tensor> load_pt_file(const std::string& file_path);

    /**
     * Load a single weight file (.safetensors format).
     *
     * Note: This requires the safetensors C++ library or uses torch serialization.
     *
     * @param file_path Path to .safetensors file
     * @return Map of weight name to tensor
     */
    static std::map<std::string, torch::Tensor> load_safetensors_file(const std::string& file_path);

    /**
     * Find weight files in a directory.
     *
     * @param model_path Directory to search
     * @return Vector of weight file paths
     */
    static std::vector<std::string> find_weight_files(const std::string& model_path);

private:
    /**
     * Load a weight into a parameter.
     *
     * Handles packed modules by looking up the mapping and calling the appropriate
     * weight loading method.
     *
     * @param model Model to load into
     * @param weight_name Original weight name (e.g., "model.layers.0.self_attn.q_proj.weight")
     * @param weight Weight tensor
     * @param packed_mapping Packed modules mapping
     */
    static void load_weight(
        torch::nn::Module& model,
        const std::string& weight_name,
        torch::Tensor weight,
        const std::map<std::string, std::pair<std::string, std::variant<std::string, int>>>& packed_mapping
    );

    /**
     * Get parameter by name (supports nested modules with dot notation).
     */
    static torch::Tensor get_parameter(torch::nn::Module& model, const std::string& param_name);

    /**
     * Get submodule by name (supports dot notation).
     */
    static torch::nn::Module* get_submodule(torch::nn::Module& model, const std::string& module_name);
};

/**
 * Helper function to load model from HuggingFace checkpoint.
 *
 * @param model Model to load weights into
 * @param model_path Path to model directory
 */
void load_model(torch::nn::Module& model, const std::string& model_path);

} // namespace nanovllm
