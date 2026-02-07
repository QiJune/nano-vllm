#pragma once

#include "nanovllm/engine/llm_engine.h"
#include <tokenizers_cpp.h>
#include <memory>
#include <string>
#include <vector>

namespace nanovllm {

/**
 * HuggingFace tokenizer wrapper using tokenizers-cpp library.
 *
 * Wraps the tokenizers::Tokenizer from mlc-ai/tokenizers-cpp to provide
 * the nanovllm::Tokenizer interface.
 */
class HFTokenizer : public Tokenizer {
public:
    /**
     * Create tokenizer from tokenizer.json file.
     *
     * @param tokenizer_path Path to tokenizer.json file
     */
    static std::shared_ptr<HFTokenizer> from_file(const std::string& tokenizer_path);

    /**
     * Create tokenizer from model directory (looks for tokenizer.json).
     *
     * @param model_path Path to model directory
     */
    static std::shared_ptr<HFTokenizer> from_pretrained(const std::string& model_path);

    /**
     * Encode text to token IDs.
     */
    std::vector<int32_t> encode(const std::string& text) override;

    /**
     * Decode token IDs to text.
     */
    std::string decode(const std::vector<int32_t>& token_ids) override;

    /**
     * Get EOS token ID.
     */
    int32_t eos_token_id() const override { return eos_token_id_; }

    /**
     * Get vocabulary size (not part of base interface, but useful).
     */
    size_t vocab_size() const { return vocab_size_; }

private:
    HFTokenizer(std::unique_ptr<tokenizers::Tokenizer> tokenizer,
                int32_t eos_token_id,
                size_t vocab_size);

    std::unique_ptr<tokenizers::Tokenizer> tokenizer_;
    int32_t eos_token_id_;
    size_t vocab_size_;
};

} // namespace nanovllm
