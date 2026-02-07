/**
 * Benchmark program for measuring nano-vLLM C++ performance.
 *
 * Usage:
 *   ./benchmark /path/to/model [options]
 *
 * Options:
 *   --batch-size N       Number of prompts to generate (default: 128)
 *   --max-tokens N       Max tokens per completion (default: 64)
 *   --temperature F      Sampling temperature (default: 0.8)
 *   --prompt-len N       Length of input prompt (default: 16)
 */

#include <nanovllm/engine/llm_engine.h>
#include <nanovllm/config.h>
#include <nanovllm/sampling_params.h>
#include <nanovllm/utils/hf_tokenizer.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <cstring>

struct BenchmarkConfig {
    std::string model_path;
    int batch_size = 128;
    int max_tokens = 64;
    float temperature = 0.8f;
    int prompt_len = 16;
};

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " <model_path> [options]" << std::endl;
    std::cout << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  --batch-size N       Number of prompts (default: 128)" << std::endl;
    std::cout << "  --max-tokens N       Max tokens per completion (default: 64)" << std::endl;
    std::cout << "  --temperature F      Sampling temperature (default: 0.8)" << std::endl;
    std::cout << "  --prompt-len N       Prompt length in tokens (default: 16)" << std::endl;
}

BenchmarkConfig parse_args(int argc, char* argv[]) {
    BenchmarkConfig config;

    if (argc < 2) {
        print_usage(argv[0]);
        std::exit(1);
    }

    config.model_path = argv[1];

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) {
            config.batch_size = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            config.max_tokens = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            config.temperature = std::atof(argv[++i]);
        } else if (strcmp(argv[i], "--prompt-len") == 0 && i + 1 < argc) {
            config.prompt_len = std::atoi(argv[++i]);
        } else {
            std::cerr << "Unknown option: " << argv[i] << std::endl;
            print_usage(argv[0]);
            std::exit(1);
        }
    }

    return config;
}

std::vector<std::string> generate_test_prompts(int num_prompts, int prompt_len) {
    // Generate dummy prompts (in practice, you'd use real text)
    std::vector<std::string> prompts;

    const std::vector<std::string> words = {
        "The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog",
        "A", "journey", "of", "a", "thousand", "miles", "begins", "with", "a", "single", "step",
        "To", "be", "or", "not", "to", "be", "that", "is", "the", "question"
    };

    for (int i = 0; i < num_prompts; i++) {
        std::string prompt;
        for (int j = 0; j < prompt_len; j++) {
            if (j > 0) prompt += " ";
            prompt += words[(i + j) % words.size()];
        }
        prompts.push_back(prompt);
    }

    return prompts;
}

int main(int argc, char* argv[]) {
    auto config = parse_args(argc, argv);

    try {
        std::cout << "=== nano-vLLM C++ Benchmark ===" << std::endl;
        std::cout << std::endl;
        std::cout << "Configuration:" << std::endl;
        std::cout << "  Model: " << config.model_path << std::endl;
        std::cout << "  Batch size: " << config.batch_size << std::endl;
        std::cout << "  Max tokens: " << config.max_tokens << std::endl;
        std::cout << "  Temperature: " << config.temperature << std::endl;
        std::cout << "  Prompt length: " << config.prompt_len << " words" << std::endl;
        std::cout << std::endl;

        // Create tokenizer
        std::cout << "Loading tokenizer..." << std::endl;
        auto tokenizer = nanovllm::HFTokenizer::from_pretrained(config.model_path);
        std::cout << "  Vocabulary: " << tokenizer->vocab_size() << " tokens" << std::endl;
        std::cout << std::endl;

        // Create engine with tokenizer
        std::cout << "Loading model..." << std::endl;
        nanovllm::LLMEngine engine(config.model_path, tokenizer);
        std::cout << std::endl;

        // Configure sampling
        nanovllm::SamplingParams sampling_params;
        sampling_params.max_tokens = config.max_tokens;
        sampling_params.temperature = config.temperature;

        // Generate test prompts
        std::cout << "Generating test prompts..." << std::endl;
        auto prompts = generate_test_prompts(config.batch_size, config.prompt_len);
        std::cout << "  Created " << prompts.size() << " prompts" << std::endl;
        std::cout << std::endl;

        // Warmup run
        std::cout << "Warming up (1 prompt)..." << std::endl;
        {
            std::vector<std::string> warmup_prompts = {prompts[0]};
            engine.generate(warmup_prompts, sampling_params, false);
        }
        std::cout << "  Warmup complete" << std::endl;
        std::cout << std::endl;

        // Benchmark run
        std::cout << "Running benchmark..." << std::endl;
        std::cout << std::endl;

        auto start = std::chrono::high_resolution_clock::now();
        auto outputs = engine.generate(prompts, sampling_params, true);
        auto end = std::chrono::high_resolution_clock::now();

        double total_time = std::chrono::duration<double>(end - start).count();

        // Calculate statistics
        size_t total_prompt_tokens = 0;
        size_t total_completion_tokens = 0;

        for (const auto& output : outputs) {
            total_prompt_tokens += output.prompt_token_ids.size();
            total_completion_tokens += output.token_ids.size();
        }

        size_t total_tokens = total_prompt_tokens + total_completion_tokens;

        double prefill_throughput = total_prompt_tokens / total_time;
        double decode_throughput = total_completion_tokens / total_time;
        double overall_throughput = total_tokens / total_time;

        // Print results
        std::cout << std::endl;
        std::cout << "=== Benchmark Results ===" << std::endl;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << std::endl;
        std::cout << "Timing:" << std::endl;
        std::cout << "  Total time: " << total_time << " seconds" << std::endl;
        std::cout << "  Time per request: " << (total_time / config.batch_size * 1000) << " ms" << std::endl;
        std::cout << std::endl;
        std::cout << "Tokens:" << std::endl;
        std::cout << "  Prompt tokens: " << total_prompt_tokens << std::endl;
        std::cout << "  Completion tokens: " << total_completion_tokens << std::endl;
        std::cout << "  Total tokens: " << total_tokens << std::endl;
        std::cout << std::endl;
        std::cout << "Throughput:" << std::endl;
        std::cout << "  Prefill: " << static_cast<int>(prefill_throughput) << " tok/s" << std::endl;
        std::cout << "  Decode: " << static_cast<int>(decode_throughput) << " tok/s" << std::endl;
        std::cout << "  Overall: " << static_cast<int>(overall_throughput) << " tok/s" << std::endl;
        std::cout << std::endl;

        // Compare with Python baseline (if running on Qwen3-0.6B)
        std::cout << "Target Performance (Python baseline on Qwen3-0.6B, RTX 4070):" << std::endl;
        std::cout << "  Decode: 1434 tok/s" << std::endl;
        std::cout << std::endl;

        if (decode_throughput >= 1434) {
            std::cout << "✓ PASSED: Decode throughput >= baseline" << std::endl;
            double improvement = ((decode_throughput / 1434.0) - 1.0) * 100;
            std::cout << "  Improvement: +" << std::setprecision(1) << improvement << "%" << std::endl;
        } else {
            double shortfall = (1.0 - (decode_throughput / 1434.0)) * 100;
            std::cout << "✗ Below baseline by " << std::setprecision(1) << shortfall << "%" << std::endl;
        }
        std::cout << std::endl;

        std::cout << "=== Benchmark Complete ===" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
