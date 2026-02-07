#include "nanovllm/config.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace nanovllm {

using json = nlohmann::json;

namespace {
    bool is_directory(const std::string& path) {
        struct stat info;
        if (stat(path.c_str(), &info) != 0) {
            return false;
        }
        return (info.st_mode & S_IFDIR) != 0;
    }

    std::string join_path(const std::string& dir, const std::string& file) {
        if (dir.empty()) return file;
        if (dir.back() == '/') return dir + file;
        return dir + "/" + file;
    }
}

ModelConfig ModelConfig::from_pretrained(const std::string& model_path) {
    // Load config.json
    std::string config_path = join_path(model_path, "config.json");

    std::ifstream config_file(config_path);
    if (!config_file.is_open()) {
        throw std::runtime_error("Failed to open config.json: " + config_path);
    }

    json config_json;
    try {
        config_file >> config_json;
    } catch (const json::exception& e) {
        throw std::runtime_error("Failed to parse config.json: " + std::string(e.what()));
    }

    ModelConfig config;

    // Load required fields
    config.vocab_size = config_json.value("vocab_size", 32000);
    config.hidden_size = config_json.value("hidden_size", 4096);
    config.intermediate_size = config_json.value("intermediate_size", 11008);
    config.num_hidden_layers = config_json.value("num_hidden_layers", 32);
    config.num_attention_heads = config_json.value("num_attention_heads", 32);
    config.num_key_value_heads = config_json.value("num_key_value_heads",
                                                     config.num_attention_heads);
    config.max_position_embeddings = config_json.value("max_position_embeddings", 4096);

    // Load optional fields
    config.head_dim = config_json.value("head_dim", -1);
    config.attention_bias = config_json.value("attention_bias", true);
    config.rope_theta = config_json.value("rope_theta", 1000000.0f);

    if (config_json.contains("rope_scaling")) {
        config.rope_scaling = config_json["rope_scaling"].dump();
    }

    config.rms_norm_eps = config_json.value("rms_norm_eps", 1e-6f);
    config.hidden_act = config_json.value("hidden_act", "silu");
    config.tie_word_embeddings = config_json.value("tie_word_embeddings", false);

    return config;
}

Config Config::from_pretrained(const std::string& model_path) {
    if (!is_directory(model_path)) {
        throw std::invalid_argument("model_path must be a valid directory: " + model_path);
    }

    Config config;
    config.model_path = model_path;

    // Load model configuration
    config.model_config = ModelConfig::from_pretrained(model_path);

    // Validate and adjust parameters
    config.validate();

    // Try to load EOS token from tokenizer_config.json
    std::string tokenizer_config_path = join_path(model_path, "tokenizer_config.json");

    {
        std::ifstream tokenizer_file(tokenizer_config_path);
        if (tokenizer_file.is_open()) {
            try {
                json tokenizer_json;
                tokenizer_file >> tokenizer_json;

                if (tokenizer_json.contains("eos_token_id")) {
                    config.eos_token_id = tokenizer_json["eos_token_id"].get<int>();
                } else if (tokenizer_json.contains("eos_token")) {
                    // Sometimes it's nested
                    auto eos_token = tokenizer_json["eos_token"];
                    if (eos_token.is_object() && eos_token.contains("id")) {
                        config.eos_token_id = eos_token["id"].get<int>();
                    }
                }
            } catch (const std::exception&) {
                // Ignore errors loading tokenizer config
                // EOS token will remain -1 and can be set manually
            }
        }
    }

    return config;
}

} // namespace nanovllm
