#include "nanovllm/engine/llm_engine.h"
#include <iostream>
#include <chrono>
#include <iomanip>

namespace nanovllm {

LLMEngine::LLMEngine(
    const std::string& model_path,
    std::shared_ptr<Tokenizer> tokenizer,
    const Config* config)
    : next_request_id_(0) {

    std::cout << "Initializing LLMEngine..." << std::endl;

    // Load or create config
    if (config != nullptr) {
        config_ = *config;
        config_.model_path = model_path;
    } else {
        config_ = Config::from_pretrained(model_path);
    }

    // Create or use provided tokenizer
    if (tokenizer != nullptr) {
        tokenizer_ = tokenizer;
    } else {
        // Use dummy tokenizer as fallback
        std::cerr << "Warning: No tokenizer provided, using DummyTokenizer. "
                  << "For real usage, provide a HuggingFace tokenizer wrapper." << std::endl;
        tokenizer_ = std::make_shared<DummyTokenizer>(config_.eos_token_id);
    }

    // Set EOS token ID from tokenizer
    if (config_.eos_token_id == -1) {
        config_.eos_token_id = tokenizer_->eos_token_id();
    }

    std::cout << "  Model: " << model_path << std::endl;
    std::cout << "  Tensor parallel size: " << config_.tensor_parallel_size << std::endl;
    std::cout << "  Max model length: " << config_.max_model_len << std::endl;
    std::cout << "  Max num sequences: " << config_.max_num_seqs << std::endl;
    std::cout << "  Max batched tokens: " << config_.max_num_batched_tokens << std::endl;
    std::cout << "  GPU memory utilization: " << config_.gpu_memory_utilization << std::endl;

    // Create model runner FIRST (it calculates KV cache blocks)
    model_runner_ = std::make_unique<ModelRunner>(config_, 0);

    // Update config with actual KV cache blocks from model runner
    config_.num_kvcache_blocks = model_runner_->num_kvcache_blocks();

    // Create scheduler with updated config (now has correct num_kvcache_blocks)
    scheduler_ = std::make_unique<Scheduler>(config_);

    std::cout << "LLMEngine initialized successfully" << std::endl;
    std::cout << "  KV cache blocks: " << config_.num_kvcache_blocks << std::endl;
    std::cout << "  Total KV cache capacity: "
              << (config_.num_kvcache_blocks * config_.kvcache_block_size) << " tokens" << std::endl;
}

LLMEngine::~LLMEngine() {
    exit();
}

void LLMEngine::exit() {
    // Cleanup is handled by unique_ptr destructors
    model_runner_.reset();
    scheduler_.reset();
}

int64_t LLMEngine::add_request(
    const std::string& prompt,
    const SamplingParams& sampling_params) {

    // Encode prompt
    auto token_ids = tokenizer_->encode(prompt);
    return add_request(token_ids, sampling_params);
}

int64_t LLMEngine::add_request(
    const std::vector<int32_t>& token_ids,
    const SamplingParams& sampling_params) {

    // Validate sampling params
    sampling_params.validate();

    // Create sequence
    auto seq = std::make_unique<Sequence>(token_ids, sampling_params);
    int64_t seq_id = seq->seq_id();

    // Generate request ID
    int64_t request_id = next_request_id_++;

    // Track mapping
    seq_id_to_request_id_[seq_id] = request_id;
    request_prompt_tokens_[request_id] = token_ids;

    // Add to scheduler
    scheduler_->add(std::move(seq));

    return request_id;
}

std::vector<RequestOutput> LLMEngine::step() {
    // Schedule sequences
    auto scheduler_output = scheduler_->schedule();

    // Run model
    auto token_ids = model_runner_->run(scheduler_output.scheduled_seqs,
                                       scheduler_output.is_prefill);

    // Postprocess (append tokens, check for completion)
    scheduler_->postprocess(scheduler_output.scheduled_seqs, token_ids);

    // Collect finished sequences
    std::vector<RequestOutput> outputs;

    for (auto* seq : scheduler_output.scheduled_seqs) {
        if (seq->is_finished()) {
            // Get request ID
            int64_t seq_id = seq->seq_id();
            auto it = seq_id_to_request_id_.find(seq_id);
            if (it == seq_id_to_request_id_.end()) {
                continue;  // Should not happen
            }

            int64_t request_id = it->second;

            // Get completion tokens
            auto completion_tokens = seq->completion_token_ids();

            // Decode
            std::string text = tokenizer_->decode(completion_tokens);

            // Create output
            RequestOutput output;
            output.request_id = request_id;
            output.text = text;
            output.token_ids = completion_tokens;

            // Get prompt tokens
            auto prompt_it = request_prompt_tokens_.find(request_id);
            if (prompt_it != request_prompt_tokens_.end()) {
                output.prompt_token_ids = prompt_it->second;
            }

            outputs.push_back(output);

            // Cleanup tracking
            seq_id_to_request_id_.erase(seq_id);
            request_prompt_tokens_.erase(request_id);
        }
    }

    return outputs;
}

bool LLMEngine::is_finished() const {
    return scheduler_->is_finished();
}

std::vector<RequestOutput> LLMEngine::generate(
    const std::vector<std::string>& prompts,
    const SamplingParams& sampling_params,
    bool verbose) {

    // Create per-prompt sampling params
    std::vector<SamplingParams> sampling_params_vec(prompts.size(), sampling_params);
    return generate(prompts, sampling_params_vec, verbose);
}

std::vector<RequestOutput> LLMEngine::generate(
    const std::vector<std::string>& prompts,
    const std::vector<SamplingParams>& sampling_params,
    bool verbose) {

    if (prompts.size() != sampling_params.size()) {
        throw std::invalid_argument("prompts and sampling_params must have same size");
    }

    if (prompts.empty()) {
        return {};
    }

    if (verbose) {
        std::cout << "\nGenerating " << prompts.size() << " completions..." << std::endl;
    }

    // Add all requests
    std::vector<int64_t> request_ids;
    for (size_t i = 0; i < prompts.size(); i++) {
        int64_t request_id = add_request(prompts[i], sampling_params[i]);
        request_ids.push_back(request_id);
    }

    // Collect outputs
    std::map<int64_t, RequestOutput> outputs_map;
    size_t completed = 0;

    // Throughput tracking
    double prefill_throughput = 0.0;
    double decode_throughput = 0.0;

    auto start_time = std::chrono::high_resolution_clock::now();

    // Run until all complete
    while (!is_finished()) {
        auto step_start = std::chrono::high_resolution_clock::now();

        // Run one step
        auto step_outputs = step();

        auto step_end = std::chrono::high_resolution_clock::now();
        double step_time = std::chrono::duration<double>(step_end - step_start).count();

        // Estimate throughput (simplified)
        // In Python, it tracks prefill vs decode separately
        // Here we'll just show overall throughput

        // Collect outputs
        for (auto& output : step_outputs) {
            outputs_map[output.request_id] = output;
            completed++;

            if (verbose) {
                std::cout << "  [" << completed << "/" << prompts.size() << "] "
                          << "Completed request " << output.request_id
                          << " (" << output.token_ids.size() << " tokens)" << std::endl;
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double>(end_time - start_time).count();

    if (verbose) {
        // Calculate statistics
        size_t total_completion_tokens = 0;
        size_t total_prompt_tokens = 0;

        for (const auto& [_, output] : outputs_map) {
            total_completion_tokens += output.token_ids.size();
            total_prompt_tokens += output.prompt_token_ids.size();
        }

        double overall_throughput = (total_completion_tokens + total_prompt_tokens) / total_time;

        std::cout << "\nGeneration complete!" << std::endl;
        std::cout << "  Total time: " << std::fixed << std::setprecision(2) << total_time << "s" << std::endl;
        std::cout << "  Prompt tokens: " << total_prompt_tokens << std::endl;
        std::cout << "  Completion tokens: " << total_completion_tokens << std::endl;
        std::cout << "  Overall throughput: " << static_cast<int>(overall_throughput) << " tok/s" << std::endl;
    }

    // Return outputs in request order
    std::vector<RequestOutput> outputs;
    for (int64_t request_id : request_ids) {
        outputs.push_back(outputs_map[request_id]);
    }

    return outputs;
}

} // namespace nanovllm
