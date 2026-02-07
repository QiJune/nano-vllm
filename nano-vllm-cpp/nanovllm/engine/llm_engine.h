#pragma once

#include "nanovllm/config.h"
#include "nanovllm/sampling_params.h"
#include "nanovllm/engine/scheduler.h"
#include "nanovllm/engine/model_runner.h"
#include "nanovllm/engine/sequence.h"
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <functional>

namespace nanovllm {

/**
 * Tokenizer interface for text encoding/decoding.
 *
 * Users can provide their own tokenizer implementation.
 * Default implementations can wrap HuggingFace tokenizers via pybind11.
 */
class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    /**
     * Encode text to token IDs.
     *
     * @param text Input text
     * @return Token IDs
     */
    virtual std::vector<int32_t> encode(const std::string& text) = 0;

    /**
     * Decode token IDs to text.
     *
     * @param token_ids Token IDs
     * @return Decoded text
     */
    virtual std::string decode(const std::vector<int32_t>& token_ids) = 0;

    /**
     * Get EOS token ID.
     */
    virtual int32_t eos_token_id() const = 0;
};

/**
 * Output from a completed generation request.
 */
struct RequestOutput {
    int64_t request_id;                   ///< Unique request identifier
    std::string text;                     ///< Generated text
    std::vector<int32_t> token_ids;       ///< Generated token IDs
    std::vector<int32_t> prompt_token_ids; ///< Original prompt tokens
};

/**
 * Top-level LLM Engine API.
 *
 * This is the main interface for running inference with nano-vLLM.
 * Manages scheduling, execution, and generation.
 *
 * Example usage:
 * ```cpp
 * LLMEngine engine("/path/to/model");
 *
 * SamplingParams params;
 * params.max_tokens = 100;
 * params.temperature = 0.8f;
 *
 * auto outputs = engine.generate({"Hello, how are you?"}, params);
 * std::cout << outputs[0].text << std::endl;
 * ```
 */
class LLMEngine {
public:
    /**
     * Create LLM engine.
     *
     * @param model_path Path to model directory
     * @param tokenizer Optional tokenizer (if null, will try to load default)
     * @param config Optional config (will use defaults and load from model if not provided)
     */
    explicit LLMEngine(
        const std::string& model_path,
        std::shared_ptr<Tokenizer> tokenizer = nullptr,
        const Config* config = nullptr
    );

    /**
     * Destructor - cleanup resources.
     */
    ~LLMEngine();

    /**
     * Add a generation request.
     *
     * @param prompt Text prompt or token IDs
     * @param sampling_params Sampling parameters
     * @return Request ID
     */
    int64_t add_request(
        const std::string& prompt,
        const SamplingParams& sampling_params = SamplingParams()
    );

    /**
     * Add a generation request with pre-tokenized input.
     *
     * @param token_ids Prompt token IDs
     * @param sampling_params Sampling parameters
     * @return Request ID
     */
    int64_t add_request(
        const std::vector<int32_t>& token_ids,
        const SamplingParams& sampling_params = SamplingParams()
    );

    /**
     * Run one step of generation.
     *
     * Schedules sequences, runs inference, and returns completed requests.
     *
     * @return Vector of completed request outputs
     */
    std::vector<RequestOutput> step();

    /**
     * Check if all requests are finished.
     *
     * @return true if no pending requests
     */
    bool is_finished() const;

    /**
     * High-level generation API.
     *
     * Generates completions for a batch of prompts and waits until all complete.
     *
     * @param prompts Input prompts (text or token IDs)
     * @param sampling_params Sampling parameters (single or per-prompt)
     * @param verbose Whether to show progress bar
     * @return Generated outputs
     */
    std::vector<RequestOutput> generate(
        const std::vector<std::string>& prompts,
        const SamplingParams& sampling_params = SamplingParams(),
        bool verbose = true
    );

    /**
     * Generate with per-prompt sampling parameters.
     */
    std::vector<RequestOutput> generate(
        const std::vector<std::string>& prompts,
        const std::vector<SamplingParams>& sampling_params,
        bool verbose = true
    );

    /**
     * Get tokenizer.
     */
    Tokenizer* tokenizer() { return tokenizer_.get(); }

    /**
     * Get config.
     */
    const Config& config() const { return config_; }

private:
    /**
     * Cleanup on exit.
     */
    void exit();

    Config config_;
    std::shared_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<ModelRunner> model_runner_;

    // Request tracking
    int64_t next_request_id_;
    std::map<int64_t, int64_t> seq_id_to_request_id_;  ///< Map sequence ID to request ID
    std::map<int64_t, std::vector<int32_t>> request_prompt_tokens_;  ///< Store prompt tokens
};

/**
 * Simple tokenizer stub for testing (just uses token IDs as-is).
 */
class DummyTokenizer : public Tokenizer {
public:
    explicit DummyTokenizer(int32_t eos_token_id = 2) : eos_token_id_(eos_token_id) {}

    std::vector<int32_t> encode(const std::string& text) override {
        // Simple stub: convert string to character codes
        std::vector<int32_t> tokens;
        for (char c : text) {
            tokens.push_back(static_cast<int32_t>(c));
        }
        return tokens;
    }

    std::string decode(const std::vector<int32_t>& token_ids) override {
        // Simple stub: convert token IDs to characters
        std::string text;
        for (int32_t id : token_ids) {
            if (id >= 0 && id < 256) {
                text.push_back(static_cast<char>(id));
            }
        }
        return text;
    }

    int32_t eos_token_id() const override { return eos_token_id_; }

private:
    int32_t eos_token_id_;
};

} // namespace nanovllm
