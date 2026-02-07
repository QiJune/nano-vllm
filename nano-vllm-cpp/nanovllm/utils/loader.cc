#include "nanovllm/utils/loader.h"
#include "nanovllm/utils/safetensors.h"
#include "nanovllm/models/qwen3.h"
#include "nanovllm/layers/linear.h"
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <stdexcept>
#include <sstream>

namespace nanovllm {

namespace fs = std::filesystem;

// Helper function to split strings (C++17 compatible)
static std::vector<std::string> str_split(const std::string& str, char delim) {
    std::vector<std::string> result;
    std::stringstream ss(str);
    std::string item;
    while (std::getline(ss, item, delim)) {
        result.push_back(item);
    }
    return result;
}

// Helper function to check if string ends with suffix (C++17 compatible)
static bool ends_with(const std::string& str, const std::string& suffix) {
    if (str.length() < suffix.length()) return false;
    return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

// Helper function to map safetensors parameter names to module names
// Converts "model.layers.0.attn.weight" -> "model.layer_0.attn.weight"
static std::string map_param_name(const std::string& safetensors_name) {
    std::string result = safetensors_name;

    // Find and replace "layers.N" with "layer_N"
    size_t pos = 0;
    while ((pos = result.find(".layers.", pos)) != std::string::npos) {
        // Replace ".layers." with ".layer_"
        result.replace(pos, 8, ".layer_");
        pos += 7;  // Move past the replacement
    }

    // Handle the case where it starts with "layers." (no leading dot)
    if (result.substr(0, 7) == "layers.") {
        result = "layer_" + result.substr(7);
    }

    return result;
}

std::vector<std::string> WeightLoader::find_weight_files(const std::string& model_path) {
    std::vector<std::string> weight_files;

    if (!fs::exists(model_path) || !fs::is_directory(model_path)) {
        throw std::runtime_error("Model path does not exist or is not a directory: " + model_path);
    }

    // Search for .safetensors and .pt files
    for (const auto& entry : fs::directory_iterator(model_path)) {
        if (entry.is_regular_file()) {
            auto ext = entry.path().extension().string();
            if (ext == ".safetensors" || ext == ".pt" || ext == ".bin") {
                weight_files.push_back(entry.path().string());
            }
        }
    }

    if (weight_files.empty()) {
        throw std::runtime_error("No weight files found in: " + model_path);
    }

    // Sort for consistent loading order
    std::sort(weight_files.begin(), weight_files.end());

    return weight_files;
}

std::map<std::string, torch::Tensor> WeightLoader::load_pt_file(const std::string& file_path) {
    // Note: Weight loading from .pt files is not fully implemented in C++
    // This functionality requires proper pickle/safetensors deserialization support
    // For now, models should be loaded via Python or converted to a supported format
    throw std::runtime_error(
        "Loading .pt files is not yet fully supported in nano-vLLM C++.\n"
        "Please use one of these alternatives:\n"
        "  1. Use safetensors format (recommended)\n"
        "  2. Convert weights using Python binding\n"
        "  3. Load model through torch::jit::load with TorchScript format\n"
        "File attempted: " + file_path
    );
}

std::map<std::string, torch::Tensor> WeightLoader::load_safetensors_file(const std::string& file_path) {
    try {
        // Use our custom safetensors loader
        return safetensors::SafeTensorsLoader::load(file_path);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "Failed to load safetensors file: " + file_path + "\n" +
            "Error: " + std::string(e.what())
        );
    }
}

torch::Tensor WeightLoader::get_parameter(torch::nn::Module& model, const std::string& param_name) {
    // Navigate through nested modules using dot notation
    auto parts = str_split(param_name, '.');

    // Start with the root module
    torch::nn::Module* current = &model;

    // Navigate to the parent module
    for (size_t i = 0; i < parts.size() - 1; i++) {
        auto children = current->named_children();
        bool found = false;

        for (const auto& child : children) {
            if (child.key() == parts[i]) {
                current = child.value().get();
                found = true;
                break;
            }
        }

        if (!found) {
            throw std::runtime_error("Module not found: " + parts[i] + " in " + param_name);
        }
    }

    // Get the parameter
    auto params = current->named_parameters(false);  // false = don't recurse
    std::string param_key = parts.back();

    for (const auto& param : params) {
        if (param.key() == param_key) {
            return param.value();
        }
    }

    throw std::runtime_error("Parameter not found: " + param_name);
}

torch::nn::Module* WeightLoader::get_submodule(torch::nn::Module& model, const std::string& module_name) {
    auto parts = str_split(module_name, '.');
    torch::nn::Module* current = &model;

    for (const auto& part : parts) {
        auto children = current->named_children();
        bool found = false;

        for (const auto& child : children) {
            if (child.key() == part) {
                current = child.value().get();
                found = true;
                break;
            }
        }

        if (!found) {
            throw std::runtime_error("Module not found: " + part + " in " + module_name);
        }
    }

    return current;
}

void WeightLoader::load_weight(
    torch::nn::Module& model,
    const std::string& weight_name,
    torch::Tensor weight,
    const std::map<std::string, std::pair<std::string, std::variant<std::string, int>>>& packed_mapping) {

    // Check if this is a packed module
    std::string actual_param_name = weight_name;
    std::optional<std::variant<std::string, int>> shard_id;

    for (const auto& [orig_name, packed_info] : packed_mapping) {
        if (weight_name.find(orig_name) != std::string::npos) {
            // This is a packed module
            auto [packed_name, shard] = packed_info;
            actual_param_name = weight_name;

            // Replace the original name with the packed name
            size_t pos = actual_param_name.find(orig_name);
            if (pos != std::string::npos) {
                actual_param_name.replace(pos, orig_name.length(), packed_name);
            }

            shard_id = shard;
            break;
        }
    }

    // Get the module containing this parameter
    auto parts = str_split(actual_param_name, '.');
    if (parts.size() < 2) {
        throw std::runtime_error("Invalid parameter name: " + actual_param_name);
    }

    // Get parent module path (everything except the last part which is the param name)
    std::string module_path;
    for (size_t i = 0; i < parts.size() - 1; i++) {
        if (i > 0) module_path += ".";
        module_path += parts[i];
    }

    auto* parent_module = get_submodule(model, module_path);

    // Handle different layer types with their custom weight loading
    if (shard_id.has_value()) {
        // Packed module - need special handling
        if (auto* qkv = dynamic_cast<QKVParallelLinear*>(parent_module)) {
            // QKV parallel linear
            auto component = std::get<std::string>(shard_id.value());
            qkv->load_weights_qkv(weight, component);
        } else if (auto* merged = dynamic_cast<MergedColumnParallelLinear*>(parent_module)) {
            // Merged column parallel (gate_up)
            auto shard_idx = std::get<int>(shard_id.value());
            merged->load_weights_shard(weight, shard_idx);
        } else {
            throw std::runtime_error("Unknown packed module type for: " + weight_name);
        }
    } else {
        // Regular parameter - direct copy
        try {
            // Handle different linear layer types
            if (auto* col_linear = dynamic_cast<ColumnParallelLinear*>(parent_module)) {
                col_linear->load_weights(weight);
            } else if (auto* row_linear = dynamic_cast<RowParallelLinear*>(parent_module)) {
                row_linear->load_weights(weight);
            } else if (auto* vocab_emb = dynamic_cast<VocabParallelEmbedding*>(parent_module)) {
                vocab_emb->load_weights(weight);
            } else {
                // Default: direct copy
                auto param = get_parameter(model, actual_param_name);
                param.copy_(weight);
            }
        } catch (const std::exception& e) {
            // Fallback: direct parameter copy
            try {
                auto param = get_parameter(model, actual_param_name);
                param.copy_(weight);
            } catch (...) {
                throw std::runtime_error("Failed to load weight: " + weight_name + " - " + e.what());
            }
        }
    }
}

void WeightLoader::load_model(torch::nn::Module& model, const std::string& model_path) {
    // Disable gradient tracking during weight loading
    torch::NoGradGuard no_grad;

    // Get packed modules mapping if available
    std::map<std::string, std::pair<std::string, std::variant<std::string, int>>> packed_mapping;

    // Try to get mapping from Qwen3ForCausalLM
    if (auto* qwen_model = dynamic_cast<Qwen3ForCausalLM*>(&model)) {
        packed_mapping = Qwen3ForCausalLM::packed_modules_mapping;
    }

    // Find weight files
    auto weight_files = find_weight_files(model_path);

    std::cout << "Loading weights from " << weight_files.size() << " file(s)..." << std::endl;

    // Load each file
    for (const auto& file_path : weight_files) {
        std::cout << "  Loading: " << fs::path(file_path).filename().string() << std::endl;

        std::map<std::string, torch::Tensor> weights;

        // Determine file type and load
        if (ends_with(file_path, ".safetensors")) {
            weights = load_safetensors_file(file_path);
        } else {
            weights = load_pt_file(file_path);
        }

        // Load each weight
        for (const auto& [name, tensor] : weights) {
            try {
                // Map safetensors parameter names to module names
                std::string mapped_name = map_param_name(name);
                load_weight(model, mapped_name, tensor, packed_mapping);
            } catch (const std::exception& e) {
                std::cerr << "  Warning: Failed to load weight '" << name << "': " << e.what() << std::endl;
            }
        }
    }

    std::cout << "Weight loading complete." << std::endl;
}

// Convenience function
void load_model(torch::nn::Module& model, const std::string& model_path) {
    WeightLoader::load_model(model, model_path);
}

} // namespace nanovllm
