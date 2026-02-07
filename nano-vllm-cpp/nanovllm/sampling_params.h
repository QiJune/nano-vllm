#pragma once

#include <stdexcept>

namespace nanovllm {

/**
 * Parameters for sampling tokens during text generation.
 */
struct SamplingParams {
    /// Temperature for sampling. Must be > 0 (greedy sampling not permitted)
    float temperature = 1.0f;

    /// Maximum number of tokens to generate
    int max_tokens = 64;

    /// Whether to ignore EOS token and continue generation
    bool ignore_eos = false;

    /**
     * Validate parameters.
     * @throws std::invalid_argument if parameters are invalid
     */
    void validate() const {
        if (temperature <= 1e-10f) {
            throw std::invalid_argument("temperature must be > 0 (greedy sampling is not permitted)");
        }
        if (max_tokens <= 0) {
            throw std::invalid_argument("max_tokens must be positive");
        }
    }
};

} // namespace nanovllm
