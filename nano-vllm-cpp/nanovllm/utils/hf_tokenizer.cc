/**
 * HuggingFace Tokenizer C++ Wrapper
 *
 * Wraps the tokenizers-cpp library (mlc-ai/tokenizers-cpp) to provide
 * the nanovllm::Tokenizer interface.
 *
 * This enables:
 * - Text encoding to token IDs
 * - Token ID decoding to text
 * - Automatic EOS token detection from tokenizer config
 * - Full HuggingFace tokenizer.json compatibility
 *
 * The tokenizers-cpp library provides Rust-based HuggingFace tokenizers
 * bindings, giving us the same tokenization as Python transformers library.
 *
 * Usage:
 *   auto tokenizer = HFTokenizer::from_pretrained(model_path);
 *   auto ids = tokenizer->encode("Hello world");
 *   auto text = tokenizer->decode(ids);
 */

#include "nanovllm/utils/hf_tokenizer.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <stdexcept>

namespace nanovllm {

namespace fs = std::filesystem;
using json = nlohmann::json;

// Helper: Load entire file into string
static std::string load_file_as_string(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file: " + path);
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

HFTokenizer::HFTokenizer(
    std::unique_ptr<tokenizers::Tokenizer> tokenizer,
    int32_t eos_token_id,
    size_t vocab_size)
    : tokenizer_(std::move(tokenizer)),
      eos_token_id_(eos_token_id),
      vocab_size_(vocab_size) {
}

std::shared_ptr<HFTokenizer> HFTokenizer::from_file(const std::string& tokenizer_path) {
    // Load tokenizer.json
    std::string tokenizer_json = load_file_as_string(tokenizer_path);

    // Create tokenizer from JSON blob
    auto tokenizer = tokenizers::Tokenizer::FromBlobJSON(tokenizer_json);

    // Get vocab size
    size_t vocab_size = tokenizer->GetVocabSize();

    // Try to detect EOS token ID from the tokenizer
    // Common EOS tokens: "<|endoftext|>", "</s>", "<|im_end|>"
    int32_t eos_token_id = -1;

    std::vector<std::string> eos_candidates = {
        "<|endoftext|>",
        "</s>",
        "<|im_end|>",
        "<|end|>",
        "<eos>"
    };

    for (const auto& candidate : eos_candidates) {
        int32_t id = tokenizer->TokenToId(candidate);
        if (id != -1) {
            eos_token_id = id;
            break;
        }
    }

    // If still not found, try loading from tokenizer_config.json
    if (eos_token_id == -1) {
        try {
            // Get directory from tokenizer_path
            fs::path tokenizer_file_path(tokenizer_path);
            fs::path config_path = tokenizer_file_path.parent_path() / "tokenizer_config.json";

            if (fs::exists(config_path)) {
                std::string config_json = load_file_as_string(config_path.string());
                auto config = json::parse(config_json);

                // Try different fields where EOS token might be
                if (config.contains("eos_token_id")) {
                    eos_token_id = config["eos_token_id"].get<int32_t>();
                } else if (config.contains("eos_token")) {
                    auto eos = config["eos_token"];
                    if (eos.is_string()) {
                        eos_token_id = tokenizer->TokenToId(eos.get<std::string>());
                    } else if (eos.is_object() && eos.contains("content")) {
                        eos_token_id = tokenizer->TokenToId(eos["content"].get<std::string>());
                    }
                }
            }
        } catch (...) {
            // Ignore errors, use default
        }
    }

    // Default to a common value if still not found
    if (eos_token_id == -1) {
        eos_token_id = 2;  // Common default for many models
    }

    return std::shared_ptr<HFTokenizer>(
        new HFTokenizer(std::move(tokenizer), eos_token_id, vocab_size)
    );
}

std::shared_ptr<HFTokenizer> HFTokenizer::from_pretrained(const std::string& model_path) {
    // Look for tokenizer.json in the model directory
    fs::path tokenizer_path = fs::path(model_path) / "tokenizer.json";

    if (!fs::exists(tokenizer_path)) {
        throw std::runtime_error("tokenizer.json not found in: " + model_path);
    }

    return from_file(tokenizer_path.string());
}

std::vector<int32_t> HFTokenizer::encode(const std::string& text) {
    return tokenizer_->Encode(text);
}

std::string HFTokenizer::decode(const std::vector<int32_t>& token_ids) {
    return tokenizer_->Decode(token_ids);
}

} // namespace nanovllm
