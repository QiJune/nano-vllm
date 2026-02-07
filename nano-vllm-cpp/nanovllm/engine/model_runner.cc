#include "nanovllm/engine/model_runner.h"
#include "nanovllm/utils/context.h"
#include "nanovllm/utils/loader.h"
#include "nanovllm/utils/distributed.h"
#include "nanovllm/utils/device.h"

#ifdef CUDA_AVAILABLE
#include <torch/csrc/cuda/memory_snapshot.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif

#include <algorithm>
#include <iostream>

namespace nanovllm {

using namespace distributed;

ModelRunner::ModelRunner(const Config& config, int32_t rank)
    : config_(config),
      block_size_(config.kvcache_block_size),
      enforce_eager_(config.enforce_eager),
      world_size_(config.tensor_parallel_size),
      rank_(rank) {

    std::cout << "Initializing ModelRunner (rank=" << rank_ << ")..." << std::endl;

    // Initialize distributed (if multi-GPU)
    if (world_size_ > 1) {
        // Note: Actual distributed initialization would require proper setup
        // For now, we support single-GPU mode
        throw std::runtime_error("Multi-GPU not fully implemented yet. Use tensor_parallel_size=1");
    }

    // Set device
    auto device = device::get_torch_device(rank_);
    std::cout << "  Using device: " << device.str() << std::endl;

    if (device.is_cuda()) {
#ifdef CUDA_AVAILABLE
        torch::cuda::set_device(rank_);
#endif
    }

    // Set default dtype from config
    auto default_dtype = torch::get_default_dtype();
    torch::ScalarType model_dtype = torch::kFloat16;  // Default to FP16

    // Could read from config.model_config if dtype is specified
    torch::set_default_dtype(caffe2::TypeMeta::fromScalarType(model_dtype));
    // Note: set_default_device not available in all PyTorch versions
    // torch::set_default_device(device);

    std::cout << "  Loading model..." << std::endl;

    // Create model
    model_ = std::make_shared<Qwen3ForCausalLM>(config_.model_config);
    model_->to(device);

    // Load weights
    load_model(*model_, config_.model_path);

    std::cout << "  Model loaded successfully" << std::endl;

    // Create sampler
    sampler_ = std::make_shared<Sampler>();

    // Warmup to measure memory
    std::cout << "  Warming up model..." << std::endl;
    warmup_model();

    // Allocate KV cache
    std::cout << "  Allocating KV cache..." << std::endl;
    allocate_kv_cache();

    // Capture CUDA graphs (if not eager mode)
    if (!enforce_eager_) {
        std::cout << "  Capturing CUDA graphs..." << std::endl;
        capture_cuda_graph();
    }

    // Reset default dtype
    torch::set_default_dtype(default_dtype);

    std::cout << "ModelRunner initialized successfully" << std::endl;
}

ModelRunner::~ModelRunner() {
    exit();
}

void ModelRunner::exit() {
    // Cleanup CUDA graphs
    if (!enforce_eager_ && graph_vars_.has_value()) {
#ifdef CUDA_AVAILABLE
        graphs_.clear();
        graph_pool_.reset();
#endif
        graph_vars_.reset();
    }

    // Synchronize device
    device::synchronize();

    // Destroy process group (if multi-GPU)
    if (world_size_ > 1) {
        destroy_process_group();
    }
}

void ModelRunner::warmup_model() {
    auto device = device::get_torch_device(rank_);

    // Clear cache and reset memory stats (CUDA only)
#ifdef CUDA_AVAILABLE
    if (device.is_cuda()) {
        c10::cuda::CUDACachingAllocator::emptyCache();
        c10::cuda::CUDACachingAllocator::resetPeakStats();
    }
#endif

    // Create dummy sequences for warmup
    int32_t max_num_batched_tokens = config_.max_num_batched_tokens;
    int32_t max_model_len = config_.max_model_len;
    int32_t num_seqs = std::min(max_num_batched_tokens / max_model_len, config_.max_num_seqs);

    std::vector<std::unique_ptr<Sequence>> warmup_seqs;
    std::vector<Sequence*> warmup_seq_ptrs;

    for (int32_t i = 0; i < num_seqs; i++) {
        std::vector<int32_t> tokens(max_model_len, 0);
        auto seq = std::make_unique<Sequence>(tokens);
        warmup_seq_ptrs.push_back(seq.get());
        warmup_seqs.push_back(std::move(seq));
    }

    // Run a forward pass (prefill mode, but we don't care about outputs)
    try {
        torch::NoGradGuard no_grad;

        // Prepare minimal inputs
        auto input_ids = torch::zeros({max_model_len}, torch::dtype(torch::kInt64).device(device));
        auto positions = torch::arange(max_model_len, torch::dtype(torch::kInt64).device(device));

        // Simple forward pass
        model_->forward(input_ids, positions);

    } catch (const std::exception& e) {
        std::cerr << "Warning: Warmup failed: " << e.what() << std::endl;
    }

    // Clear cache again (CUDA only)
#ifdef CUDA_AVAILABLE
    if (device.is_cuda()) {
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
#endif
}

void ModelRunner::allocate_kv_cache() {
    auto& config = config_;
    auto& model_config = config.model_config;
    auto device = device::get_torch_device(rank_);

    // Get memory info
    auto mem_info = device::get_memory_info(rank_);
    size_t free_memory = mem_info.free;
    size_t total_memory = mem_info.total;

    // Get current memory stats (CUDA only)
    size_t peak = 0;
    size_t current = 0;
#ifdef CUDA_AVAILABLE
    if (device.is_cuda()) {
        auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(rank_);
        peak = stats.allocated_bytes[static_cast<size_t>(c10::cuda::CUDACachingAllocator::StatType::AGGREGATE)].peak;
        current = stats.allocated_bytes[static_cast<size_t>(c10::cuda::CUDACachingAllocator::StatType::AGGREGATE)].current;
    }
#endif

    std::cout << "    Device Memory: " << (total_memory / 1024 / 1024) << " MB total, "
              << (free_memory / 1024 / 1024) << " MB free" << std::endl;
    if (peak > 0) {
        std::cout << "    Peak allocated: " << (peak / 1024 / 1024) << " MB" << std::endl;
    }

    // Calculate KV cache size
    int32_t num_kv_heads = model_config.num_key_value_heads / world_size_;
    int32_t head_dim = model_config.get_head_dim();
    int32_t dtype_size = 2;  // FP16 = 2 bytes

    // block_bytes = 2 (K and V) * num_layers * block_size * num_kv_heads * head_dim * dtype_size
    size_t block_bytes = 2 * model_config.num_hidden_layers * block_size_ *
                         num_kv_heads * head_dim * dtype_size;

    // Calculate number of blocks
    size_t available;
#ifdef CUDA_AVAILABLE
    if (device.is_cuda()) {
        // CUDA: Use accurate memory tracking
        size_t used = total_memory - free_memory;
        available = static_cast<size_t>(total_memory * config.gpu_memory_utilization) -
                    used - peak + current;
    } else
#endif
    {
        // MPS/CPU: Use simpler estimation
        // After warmup, model is already loaded, so use available memory directly
        // Apply utilization factor to free memory and reserve 20% for overhead
        available = static_cast<size_t>(free_memory * 0.8);  // Use 80% of free memory
    }

    std::cout << "    Available for KV cache: " << (available / 1024 / 1024) << " MB" << std::endl;
    std::cout << "    Block size: " << (block_bytes / 1024) << " KB" << std::endl;

    num_kvcache_blocks_ = static_cast<int64_t>(available / block_bytes);

    std::cout << "    Calculated blocks: " << num_kvcache_blocks_ << std::endl;

    if (num_kvcache_blocks_ <= 0) {
        std::cerr << "DEBUG: num_kvcache_blocks_ = " << num_kvcache_blocks_ << std::endl;
        std::cerr << "DEBUG: available = " << available << " bytes" << std::endl;
        std::cerr << "DEBUG: block_bytes = " << block_bytes << " bytes" << std::endl;
        std::cerr << "DEBUG: free_memory = " << free_memory << " bytes" << std::endl;
        std::cerr << "DEBUG: total_memory = " << total_memory << " bytes" << std::endl;

        throw std::runtime_error(
            "Not enough memory for KV cache. Available: " +
            std::to_string(available / 1024 / 1024) + " MB, " +
            "Required per block: " + std::to_string(block_bytes / 1024) + " KB"
        );
    }

    // Apply user-specified limit if provided
    if (config.num_kvcache_blocks > 0) {
        num_kvcache_blocks_ = std::min(num_kvcache_blocks_,
                                       static_cast<int64_t>(config.num_kvcache_blocks));
    }

    // MPS has a maximum buffer size limit (~28-30 GB depending on device)
    // Cap the total KV cache size to 20 GB to be safe
    if (!device.is_cuda()) {
        size_t max_kvcache_bytes = 20ULL * 1024 * 1024 * 1024;  // 20 GB limit for MPS
        int64_t max_blocks = static_cast<int64_t>(max_kvcache_bytes / block_bytes);
        if (num_kvcache_blocks_ > max_blocks) {
            std::cout << "    Capping KV cache to MPS limit: " << max_blocks << " blocks" << std::endl;
            num_kvcache_blocks_ = max_blocks;
        }
    }

    std::cout << "    Allocating " << num_kvcache_blocks_ << " KV cache blocks" << std::endl;
    std::cout << "    Block size: " << block_size_ << " tokens" << std::endl;
    std::cout << "    Total KV cache: " << (num_kvcache_blocks_ * block_bytes / 1024 / 1024)
              << " MB" << std::endl;

    // Allocate KV cache tensor
    // Shape: [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
    kv_cache_ = torch::empty(
        {2, model_config.num_hidden_layers, num_kvcache_blocks_, block_size_,
         num_kv_heads, head_dim},
        torch::dtype(torch::kFloat16).device(device)
    );

    // Assign cache slices to each attention layer
    int32_t layer_id = 0;
    for (int32_t i = 0; i < model_->model()->num_layers(); i++) {
        auto* layer = model_->model()->layer(i);
        auto* attn = layer->self_attn()->attn();

        auto k_cache = kv_cache_[0][layer_id];  // [num_blocks, block_size, num_kv_heads, head_dim]
        auto v_cache = kv_cache_[1][layer_id];

        // Flatten for attention layer: [num_blocks * block_size, num_kv_heads * head_dim]
        k_cache = k_cache.flatten(0, 1).flatten(1, 2);
        v_cache = v_cache.flatten(0, 1).flatten(1, 2);

        attn->set_kv_cache(k_cache, v_cache);
        layer_id++;
    }
}

torch::Tensor ModelRunner::prepare_block_tables(const std::vector<Sequence*>& seqs) {
    auto device = device::get_torch_device(rank_);

    // Find max block table length
    int32_t max_len = 0;
    for (const auto* seq : seqs) {
        max_len = std::max(max_len, static_cast<int32_t>(seq->block_table().size()));
    }

    // Create padded block tables
    auto block_tables = torch::full(
        {static_cast<int64_t>(seqs.size()), max_len},
        -1,
        torch::dtype(torch::kInt32).device(device)
    );

    for (size_t i = 0; i < seqs.size(); i++) {
        const auto& block_table = seqs[i]->block_table();
        for (size_t j = 0; j < block_table.size(); j++) {
            block_tables[i][j] = block_table[j];
        }
    }

    return block_tables;
}

std::tuple<torch::Tensor, torch::Tensor> ModelRunner::prepare_prefill(
    const std::vector<Sequence*>& seqs) {

    std::vector<int32_t> input_ids_vec;
    std::vector<int32_t> positions_vec;
    std::vector<int32_t> cu_seqlens_q_vec = {0};
    std::vector<int32_t> cu_seqlens_k_vec = {0};
    int32_t max_seqlen_q = 0;
    int32_t max_seqlen_k = 0;
    std::vector<int32_t> slot_mapping_vec;
    torch::Tensor block_tables;
    bool has_prefix_cache = false;

    for (const auto* seq : seqs) {
        int32_t seqlen = seq->num_tokens();
        int32_t num_cached = seq->num_cached_tokens();

        // Add tokens from cached position onwards
        for (int32_t i = num_cached; i < seqlen; i++) {
            input_ids_vec.push_back((*seq)[i]);
            positions_vec.push_back(i);
        }

        int32_t seqlen_q = seqlen - num_cached;
        int32_t seqlen_k = seqlen;

        cu_seqlens_q_vec.push_back(cu_seqlens_q_vec.back() + seqlen_q);
        cu_seqlens_k_vec.push_back(cu_seqlens_k_vec.back() + seqlen_k);

        max_seqlen_q = std::max(max_seqlen_q, seqlen_q);
        max_seqlen_k = std::max(max_seqlen_k, seqlen_k);

        // Build slot mapping (skip if warmup - no block table)
        if (!seq->block_table().empty()) {
            for (int32_t i = seq->num_cached_blocks(); i < seq->num_blocks(); i++) {
                int32_t start = seq->block_table()[i] * block_size_;
                int32_t end;

                if (i != seq->num_blocks() - 1) {
                    end = start + block_size_;
                } else {
                    end = start + seq->last_block_num_tokens();
                }

                for (int32_t slot = start; slot < end; slot++) {
                    slot_mapping_vec.push_back(slot);
                }
            }
        }
    }

    // Check for prefix caching
    if (cu_seqlens_k_vec.back() > cu_seqlens_q_vec.back()) {
        has_prefix_cache = true;
        block_tables = prepare_block_tables(seqs);
    }

    // Convert to tensors
    auto device = device::get_torch_device(rank_);
    auto input_ids = torch::tensor(input_ids_vec, torch::dtype(torch::kInt64).device(device));
    auto positions = torch::tensor(positions_vec, torch::dtype(torch::kInt64).device(device));
    auto cu_seqlens_q = torch::tensor(cu_seqlens_q_vec, torch::dtype(torch::kInt32).device(device));
    auto cu_seqlens_k = torch::tensor(cu_seqlens_k_vec, torch::dtype(torch::kInt32).device(device));
    auto slot_mapping = torch::tensor(slot_mapping_vec, torch::dtype(torch::kInt32).device(device));

    // Set execution context
    ExecutionContext ctx;
    ctx.is_prefill = true;
    ctx.cu_seqlens_q = cu_seqlens_q;
    ctx.cu_seqlens_k = cu_seqlens_k;
    ctx.max_seqlen_q = max_seqlen_q;
    ctx.max_seqlen_k = max_seqlen_k;
    ctx.slot_mapping = slot_mapping;

    if (has_prefix_cache) {
        ctx.block_tables = block_tables;
    }

    set_context(ctx);

    return std::make_tuple(input_ids, positions);
}

std::tuple<torch::Tensor, torch::Tensor> ModelRunner::prepare_decode(
    const std::vector<Sequence*>& seqs) {

    std::vector<int32_t> input_ids_vec;
    std::vector<int32_t> positions_vec;
    std::vector<int32_t> slot_mapping_vec;
    std::vector<int32_t> context_lens_vec;

    for (const auto* seq : seqs) {
        input_ids_vec.push_back(seq->last_token());
        positions_vec.push_back(seq->num_tokens() - 1);
        context_lens_vec.push_back(seq->num_tokens());

        int32_t slot = seq->block_table().back() * block_size_ +
                      seq->last_block_num_tokens() - 1;
        slot_mapping_vec.push_back(slot);
    }

    // Convert to tensors
    auto device = device::get_torch_device(rank_);
    auto input_ids = torch::tensor(input_ids_vec, torch::dtype(torch::kInt64).device(device));
    auto positions = torch::tensor(positions_vec, torch::dtype(torch::kInt64).device(device));
    auto slot_mapping = torch::tensor(slot_mapping_vec, torch::dtype(torch::kInt32).device(device));
    auto context_lens = torch::tensor(context_lens_vec, torch::dtype(torch::kInt32).device(device));
    auto block_tables = prepare_block_tables(seqs);

    // Set execution context
    ExecutionContext ctx;
    ctx.is_prefill = false;
    ctx.slot_mapping = slot_mapping;
    ctx.context_lens = context_lens;
    ctx.block_tables = block_tables;
    set_context(ctx);

    return std::make_tuple(input_ids, positions);
}

torch::Tensor ModelRunner::prepare_sample(const std::vector<Sequence*>& seqs) {
    auto device = device::get_torch_device(rank_);
    std::vector<float> temperatures;
    for (const auto* seq : seqs) {
        temperatures.push_back(seq->temperature());
    }
    return torch::tensor(temperatures, torch::dtype(torch::kFloat32).device(device));
}

torch::Tensor ModelRunner::run_model(torch::Tensor input_ids, torch::Tensor positions, bool is_prefill) {
    torch::NoGradGuard no_grad;

    // Use eager mode for prefill, large batches, or non-CUDA devices
    if (is_prefill || enforce_eager_ || !device::supports_cuda_graphs() || input_ids.size(0) > 512) {
        auto hidden_states = model_->forward(input_ids, positions);
        return model_->compute_logits(hidden_states);
    }

    // CUDA graph mode for decode (only on CUDA)
#ifdef CUDA_AVAILABLE
    int32_t bs = input_ids.size(0);
    auto& ctx = get_context();

    // Find appropriate graph
    int32_t graph_bs = *std::lower_bound(graph_bs_.begin(), graph_bs_.end(), bs);
    auto& graph = graphs_.at(graph_bs);
    auto& vars = graph_vars_.value();

    // Copy inputs to pre-allocated buffers
    vars.input_ids.slice(0, 0, bs).copy_(input_ids);
    vars.positions.slice(0, 0, bs).copy_(positions);
    vars.slot_mapping.fill_(-1);
    vars.slot_mapping.slice(0, 0, bs).copy_(ctx.slot_mapping.value());
    vars.context_lens.zero_();
    vars.context_lens.slice(0, 0, bs).copy_(ctx.context_lens.value());
    vars.block_tables.slice(0, 0, bs).slice(1, 0, ctx.block_tables->size(1)).copy_(ctx.block_tables.value());

    // Replay graph
    graph.replay();

    // Extract outputs
    auto outputs = vars.outputs.slice(0, 0, bs);
    return model_->compute_logits(outputs);
#else
    // This code path should never be reached on non-CUDA platforms
    // because of the supports_cuda_graphs() check above
    throw std::runtime_error("CUDA graphs not available");
#endif
}

std::vector<int32_t> ModelRunner::run(const std::vector<Sequence*>& seqs, bool is_prefill) {
    // Prepare inputs
    auto [input_ids, positions] = is_prefill ? prepare_prefill(seqs) : prepare_decode(seqs);

    // Prepare sampling (only on rank 0)
    torch::Tensor temperatures;
    if (rank_ == 0) {
        temperatures = prepare_sample(seqs);
    }

    // Run model
    auto logits = run_model(input_ids, positions, is_prefill);

    // Sample tokens (only on rank 0)
    std::vector<int32_t> token_ids;
    if (rank_ == 0 && logits.defined()) {
        auto tokens = sampler_->forward(logits, temperatures);
        token_ids = std::vector<int32_t>(tokens.data_ptr<int64_t>(),
                                         tokens.data_ptr<int64_t>() + tokens.numel());
    }

    // Reset context
    reset_context();

    return token_ids;
}

void ModelRunner::capture_cuda_graph() {
    // Skip if not CUDA
    if (!device::supports_cuda_graphs()) {
        std::cout << "    CUDA graphs not supported on this device, using eager mode" << std::endl;
        return;
    }

#ifdef CUDA_AVAILABLE
    auto& config = config_;
    auto& model_config = config.model_config;
    auto device = device::get_torch_device(rank_);

    int32_t max_bs = std::min(config_.max_num_seqs, 512);
    int32_t max_num_blocks = (config_.max_model_len + block_size_ - 1) / block_size_;

    // Pre-allocate tensors
    auto input_ids = torch::zeros({max_bs}, torch::dtype(torch::kInt64).device(device));
    auto positions = torch::zeros({max_bs}, torch::dtype(torch::kInt64).device(device));
    auto slot_mapping = torch::zeros({max_bs}, torch::dtype(torch::kInt32).device(device));
    auto context_lens = torch::zeros({max_bs}, torch::dtype(torch::kInt32).device(device));
    auto block_tables = torch::zeros({max_bs, max_num_blocks}, torch::dtype(torch::kInt32).device(device));
    auto outputs = torch::zeros({max_bs, model_config.hidden_size}, torch::dtype(torch::kFloat16).device(device));

    // Batch sizes to capture
    graph_bs_ = {1, 2, 4, 8};
    for (int32_t bs = 16; bs <= max_bs; bs += 16) {
        graph_bs_.push_back(bs);
    }

    std::cout << "    Capturing graphs for batch sizes: ";
    for (auto bs : graph_bs_) std::cout << bs << " ";
    std::cout << std::endl;

    // Capture graphs (in reverse order for memory efficiency)
    for (auto it = graph_bs_.rbegin(); it != graph_bs_.rend(); ++it) {
        int32_t bs = *it;

        // Set context
        ExecutionContext ctx;
        ctx.is_prefill = false;
        ctx.slot_mapping = slot_mapping.slice(0, 0, bs);
        ctx.context_lens = context_lens.slice(0, 0, bs);
        ctx.block_tables = block_tables.slice(0, 0, bs);
        set_context(ctx);

        // Warmup
        torch::NoGradGuard no_grad;
        auto out = model_->forward(input_ids.slice(0, 0, bs), positions.slice(0, 0, bs));
        outputs.slice(0, 0, bs).copy_(out);

        // Capture
        c10::cuda::CUDAGraph graph;
        graph.capture_begin(graph_pool_);
        out = model_->forward(input_ids.slice(0, 0, bs), positions.slice(0, 0, bs));
        outputs.slice(0, 0, bs).copy_(out);
        graph.capture_end();

        // Save pool from first graph
        if (!graph_pool_.has_value()) {
            graph_pool_ = graph.pool();
        }

        graphs_[bs] = std::move(graph);
        c10::cuda::synchronize();
        reset_context();
    }

    // Save graph variables
    graph_vars_ = GraphVariables{
        input_ids, positions, slot_mapping, context_lens, block_tables, outputs
    };

    std::cout << "    CUDA graphs captured successfully" << std::endl;
#endif // CUDA_AVAILABLE
}

} // namespace nanovllm
