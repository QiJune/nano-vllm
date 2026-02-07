/**
 * Basic example showing how to use nano-vLLM C++ API with HuggingFace tokenizer.
 *
 * Usage:
 *   ./example /path/to/model
 */

#include <nanovllm/engine/llm_engine.h>
#include <nanovllm/config.h>
#include <nanovllm/sampling_params.h>
#include <nanovllm/utils/hf_tokenizer.h>
#include <iostream>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_path>" << std::endl;
        return 1;
    }

    std::string model_path = argv[1];

    try {
        std::cout << "=== nano-vLLM C++ Example ===" << std::endl;
        std::cout << std::endl;

        // Create tokenizer
        std::cout << "Loading tokenizer from: " << model_path << std::endl;
        auto tokenizer = nanovllm::HFTokenizer::from_pretrained(model_path);
        std::cout << "  Vocabulary size: " << tokenizer->vocab_size() << std::endl;
        std::cout << "  EOS token ID: " << tokenizer->eos_token_id() << std::endl;
        std::cout << std::endl;

        // Create engine with tokenizer
        std::cout << "Loading model from: " << model_path << std::endl;
        nanovllm::LLMEngine engine(model_path, tokenizer);

        std::cout << std::endl;
        std::cout << "Model loaded successfully!" << std::endl;
        std::cout << std::endl;

        // Configure sampling
        nanovllm::SamplingParams sampling_params;
        sampling_params.max_tokens = 64;
        sampling_params.temperature = 0.8f;

        // Single prompt example
        std::cout << "=== Single Prompt Example ===" << std::endl;
        std::vector<std::string> single_prompt = {
            "Once upon a time"
        };

        auto outputs = engine.generate(single_prompt, sampling_params);

        std::cout << std::endl;
        std::cout << "Prompt: " << single_prompt[0] << std::endl;
        std::cout << "Generated: " << outputs[0].text << std::endl;
        std::cout << "Tokens: " << outputs[0].token_ids.size() << std::endl;

        std::cout << std::endl;

        // Batch example
        std::cout << "=== Batch Generation Example ===" << std::endl;
        std::vector<std::string> batch_prompts = {
            "The quick brown fox",
            "In a galaxy far away",
            "Scientists have discovered"
        };

        outputs = engine.generate(batch_prompts, sampling_params);

        std::cout << std::endl;
        for (size_t i = 0; i < outputs.size(); i++) {
            std::cout << "Prompt " << (i + 1) << ": " << batch_prompts[i] << std::endl;
            std::cout << "Generated: " << outputs[i].text << std::endl;
            std::cout << "Tokens: " << outputs[i].token_ids.size() << std::endl;
            std::cout << std::endl;
        }

        std::cout << "=== Example Complete ===" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
