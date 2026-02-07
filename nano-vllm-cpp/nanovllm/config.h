#pragma once

#include <string>
#include <optional>
#include <stdexcept>
#include <algorithm>

namespace nanovllm {

/**
 * Model configuration (e.g., Qwen3Config from HuggingFace).
 * Contains architecture parameters for the transformer model.
 */
struct ModelConfig {
    // Architecture parameters
    int vocab_size = 32000;
    int hidden_size = 4096;
    int intermediate_size = 11008;
    int num_hidden_layers = 32;
    int num_attention_heads = 32;
    int num_key_value_heads = 32;  // For GQA/MQA
    int max_position_embeddings = 4096;

    // Attention parameters
    int head_dim = -1;  // If -1, use hidden_size / num_attention_heads
    bool attention_bias = true;  // QKV bias
    float rope_theta = 1000000.0f;
    std::string rope_scaling = "";  // JSON string for rope scaling (empty if none)

    // Normalization
    float rms_norm_eps = 1e-6f;

    // Activation
    std::string hidden_act = "silu";

    // Embedding
    bool tie_word_embeddings = false;

    /**
     * Get the actual head dimension.
     * If head_dim is set (>0), use it; otherwise compute from hidden_size / num_attention_heads.
     */
    int get_head_dim() const {
        return (head_dim > 0) ? head_dim : (hidden_size / num_attention_heads);
    }

    /**
     * Load model configuration from a HuggingFace model directory.
     * Reads config.json file and populates this struct.
     *
     * @param model_path Path to model directory containing config.json
     * @return ModelConfig populated from config.json
     */
    static ModelConfig from_pretrained(const std::string& model_path);
};

/**
 * Engine configuration for nano-vLLM.
 * Controls memory allocation, batching, and parallelism.
 */
struct Config {
    /// Path to model directory (HuggingFace format)
    std::string model_path;

    /// Maximum number of tokens in a single batch
    int max_num_batched_tokens = 16384;

    /// Maximum number of sequences to process concurrently
    int max_num_seqs = 512;

    /// Maximum sequence length (context length)
    int max_model_len = 4096;

    /// Fraction of GPU memory to use for KV cache (0.0-1.0)
    float gpu_memory_utilization = 0.9f;

    /// Number of GPUs for tensor parallelism (1-8)
    int tensor_parallel_size = 1;

    /// Disable CUDA graphs and use eager mode
    bool enforce_eager = false;

    /// KV cache block size (must be multiple of 256)
    int kvcache_block_size = 256;

    /// Number of KV cache blocks (-1 = auto-compute from memory)
    int num_kvcache_blocks = -1;

    /// Model configuration (loaded from HuggingFace config.json)
    ModelConfig model_config;

    /// EOS token ID (-1 = load from tokenizer)
    int eos_token_id = -1;

    /**
     * Create config from a model path.
     * Loads model configuration from config.json and validates parameters.
     *
     * @param model_path Path to model directory
     * @return Config with loaded model configuration
     */
    static Config from_pretrained(const std::string& model_path);

    /**
     * Validate configuration parameters.
     * @throws std::invalid_argument if parameters are invalid
     */
    void validate() const {
        // Note: Directory check will be done in implementation file
        if (model_path.empty()) {
            throw std::invalid_argument("model_path cannot be empty");
        }

        if (kvcache_block_size % 256 != 0) {
            throw std::invalid_argument("kvcache_block_size must be a multiple of 256");
        }

        if (tensor_parallel_size < 1 || tensor_parallel_size > 8) {
            throw std::invalid_argument("tensor_parallel_size must be between 1 and 8");
        }

        if (gpu_memory_utilization <= 0.0f || gpu_memory_utilization > 1.0f) {
            throw std::invalid_argument("gpu_memory_utilization must be between 0 and 1");
        }

        if (max_num_batched_tokens < max_model_len) {
            throw std::invalid_argument("max_num_batched_tokens must be >= max_model_len");
        }

        // Adjust max_model_len to not exceed model's max position embeddings
        const_cast<Config*>(this)->max_model_len =
            std::min(max_model_len, model_config.max_position_embeddings);
    }
};

} // namespace nanovllm
