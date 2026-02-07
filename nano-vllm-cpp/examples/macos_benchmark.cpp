/**
 * macOS-specific benchmark for nano-vLLM C++.
 * Tests performance on Metal (MPS) backend.
 */

#include <nanovllm/config.h>
#include <nanovllm/utils/safetensors.h>
#include <nanovllm/utils/device.h>
#include <nanovllm/utils/context.h>
#include <nanovllm/utils/loader.h>
#include <nanovllm/utils/hf_tokenizer.h>
#include <nanovllm/models/qwen3.h>
#include <nanovllm/layers/sampler.h>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_path> [num_iterations]" << std::endl;
        return 1;
    }

    std::string model_path = argv[1];
    int num_iterations = 50;  // Default: generate 50 tokens
    if (argc >= 3) {
        num_iterations = std::atoi(argv[2]);
    }

    try {
        std::cout << "============================================" << std::endl;
        std::cout << "  nano-vLLM C++ Benchmark - macOS/Metal" << std::endl;
        std::cout << "============================================" << std::endl;
        std::cout << std::endl;

        // Device info
        auto device = nanovllm::device::get_torch_device(0);
        auto mem_info = nanovllm::device::get_memory_info(0);

        std::cout << "System Information:" << std::endl;
        std::cout << "  Device: " << device.str() << std::endl;
        std::cout << "  Memory: " << std::fixed << std::setprecision(1)
                  << (mem_info.total / 1024.0 / 1024.0 / 1024.0) << " GB total, "
                  << (mem_info.free / 1024.0 / 1024.0 / 1024.0) << " GB free" << std::endl;
        std::cout << "  CUDA graphs: " << (nanovllm::device::supports_cuda_graphs() ? "Yes" : "No") << std::endl;
        std::cout << std::endl;

        // Load tokenizer
        std::cout << "Loading tokenizer..." << std::endl;
        auto tokenizer = nanovllm::HFTokenizer::from_pretrained(model_path);
        std::cout << "  ✅ Tokenizer loaded (vocab: " << tokenizer->vocab_size() << ")" << std::endl;
        std::cout << std::endl;

        // Load config
        std::cout << "Loading model configuration..." << std::endl;
        auto model_config = nanovllm::ModelConfig::from_pretrained(model_path);
        std::cout << "  Layers: " << model_config.num_hidden_layers << std::endl;
        std::cout << "  Hidden size: " << model_config.hidden_size << std::endl;
        std::cout << "  Vocab: " << model_config.vocab_size << std::endl;
        std::cout << std::endl;

        // Load model
        std::cout << "Loading model weights..." << std::endl;
        auto start_load = std::chrono::high_resolution_clock::now();

        auto model = std::make_shared<nanovllm::Qwen3ForCausalLM>(model_config);
        nanovllm::WeightLoader::load_model(*model, model_path);
        model->to(device);

        auto end_load = std::chrono::high_resolution_clock::now();
        double load_time = std::chrono::duration<double>(end_load - start_load).count();

        std::cout << "  ✅ Model loaded in " << std::fixed << std::setprecision(2)
                  << load_time << " seconds" << std::endl;
        std::cout << std::endl;

        // Create sampler
        auto sampler = std::make_shared<nanovllm::Sampler>();

        // Test prompt
        std::string prompt = "Hello, how are you? I am";
        auto prompt_tokens = tokenizer->encode(prompt);

        std::cout << "Test Configuration:" << std::endl;
        std::cout << "  Prompt: \"" << prompt << "\"" << std::endl;
        std::cout << "  Prompt tokens: " << prompt_tokens.size() << std::endl;
        std::cout << "  Tokens to generate: " << num_iterations << std::endl;
        std::cout << std::endl;

        // Run benchmark
        std::cout << "============================================" << std::endl;
        std::cout << "  Running Inference Benchmark" << std::endl;
        std::cout << "============================================" << std::endl;
        std::cout << std::endl;

        torch::NoGradGuard no_grad;

        // Convert to tensor
        std::vector<int64_t> token_ids_64;
        for (auto id : prompt_tokens) {
            token_ids_64.push_back(static_cast<int64_t>(id));
        }

        // Prefill phase
        std::cout << "Phase 1: Prefill (processing prompt)" << std::endl;
        auto input_ids = torch::tensor(token_ids_64, torch::dtype(torch::kInt64).device(device));
        auto positions = torch::arange(input_ids.size(0), torch::dtype(torch::kInt64).device(device));

        // Set execution context for prefill
        nanovllm::ExecutionContext ctx;
        ctx.is_prefill = true;
        ctx.cu_seqlens_q = torch::tensor({0, static_cast<int32_t>(input_ids.size(0))},
                                         torch::dtype(torch::kInt32).device(device));
        ctx.cu_seqlens_k = ctx.cu_seqlens_q;
        ctx.max_seqlen_q = input_ids.size(0);
        ctx.max_seqlen_k = input_ids.size(0);
        ctx.slot_mapping = torch::full({static_cast<int64_t>(input_ids.size(0))}, -1,
                                       torch::dtype(torch::kInt32).device(device));
        nanovllm::set_context(ctx);

        auto start_prefill = std::chrono::high_resolution_clock::now();
        auto hidden_states = model->forward(input_ids, positions);
        nanovllm::device::synchronize();
        auto end_prefill = std::chrono::high_resolution_clock::now();

        double prefill_time = std::chrono::duration<double>(end_prefill - start_prefill).count();
        double prefill_throughput = input_ids.size(0) / prefill_time;

        std::cout << "  Time: " << std::fixed << std::setprecision(3) << prefill_time << " seconds" << std::endl;
        std::cout << "  Throughput: " << static_cast<int>(prefill_throughput) << " tok/s" << std::endl;
        std::cout << std::endl;

        nanovllm::reset_context();

        // Decode phase
        std::cout << "Phase 2: Decode (generating " << num_iterations << " tokens)" << std::endl;

        std::vector<int64_t> generated;
        auto temperature_tensor = torch::full({1}, 0.8f, torch::dtype(torch::kFloat32).device(device));

        auto start_decode = std::chrono::high_resolution_clock::now();

        int64_t current_pos = token_ids_64.size();
        int64_t current_token = token_ids_64.back();

        for (int i = 0; i < num_iterations; i++) {
            // Single token forward pass
            auto token_tensor = torch::tensor({current_token}, torch::dtype(torch::kInt64).device(device));
            auto pos_tensor = torch::tensor({current_pos}, torch::dtype(torch::kInt64).device(device));

            // Set prefill context (decode mode would require KV cache setup)
            nanovllm::ExecutionContext decode_ctx;
            decode_ctx.is_prefill = true;
            decode_ctx.cu_seqlens_q = torch::tensor({0, 1}, torch::dtype(torch::kInt32).device(device));
            decode_ctx.cu_seqlens_k = torch::tensor({0, 1}, torch::dtype(torch::kInt32).device(device));
            decode_ctx.max_seqlen_q = 1;
            decode_ctx.max_seqlen_k = 1;
            decode_ctx.slot_mapping = torch::full({1}, -1, torch::dtype(torch::kInt32).device(device));
            nanovllm::set_context(decode_ctx);

            auto hs = model->forward(token_tensor, pos_tensor);
            auto logits = model->compute_logits(hs);

            nanovllm::reset_context();

            // Sample next token
            auto next_token = sampler->forward(logits, temperature_tensor);
            current_token = next_token[0].item<int64_t>();
            generated.push_back(current_token);

            current_pos++;

            // Check for EOS
            if (current_token == 151645 || current_token == 151643) {
                std::cout << "  (EOS detected at step " << (i + 1) << ")" << std::endl;
                break;
            }
        }

        nanovllm::device::synchronize();
        auto end_decode = std::chrono::high_resolution_clock::now();

        double decode_time = std::chrono::duration<double>(end_decode - start_decode).count();
        double decode_throughput = generated.size() / decode_time;

        std::cout << "  Generated: " << generated.size() << " tokens" << std::endl;
        std::cout << "  Time: " << std::fixed << std::setprecision(3) << decode_time << " seconds" << std::endl;
        std::cout << "  Throughput: " << static_cast<int>(decode_throughput) << " tok/s" << std::endl;
        std::cout << std::endl;

        // Decode generated tokens
        std::vector<int32_t> generated_32;
        for (auto id : generated) {
            generated_32.push_back(static_cast<int32_t>(id));
        }
        std::string generated_text = tokenizer->decode(generated_32);

        std::cout << "Generated text: \"" << generated_text << "\"" << std::endl;
        std::cout << std::endl;

        // Results summary
        std::cout << "============================================" << std::endl;
        std::cout << "  Performance Summary" << std::endl;
        std::cout << "============================================" << std::endl;
        std::cout << std::endl;
        std::cout << "Prefill Performance:" << std::endl;
        std::cout << "  Throughput: " << static_cast<int>(prefill_throughput) << " tok/s" << std::endl;
        std::cout << "  Tokens: " << input_ids.size(0) << std::endl;
        std::cout << std::endl;
        std::cout << "Decode Performance:" << std::endl;
        std::cout << "  Throughput: " << static_cast<int>(decode_throughput) << " tok/s" << std::endl;
        std::cout << "  Tokens: " << generated.size() << std::endl;
        std::cout << std::endl;
        std::cout << "Overall:" << std::endl;
        std::cout << "  Total tokens: " << (input_ids.size(0) + generated.size()) << std::endl;
        std::cout << "  Total time: " << std::fixed << std::setprecision(2)
                  << (prefill_time + decode_time) << " seconds" << std::endl;
        std::cout << "  Overall throughput: "
                  << static_cast<int>((input_ids.size(0) + generated.size()) / (prefill_time + decode_time))
                  << " tok/s" << std::endl;
        std::cout << std::endl;

        std::cout << "Platform: macOS (Metal/MPS)" << std::endl;
        std::cout << "Mode: Eager (no CUDA graphs)" << std::endl;
        std::cout << "Attention: PyTorch SDPA" << std::endl;
        std::cout << std::endl;

        std::cout << "✅ Benchmark Complete!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
