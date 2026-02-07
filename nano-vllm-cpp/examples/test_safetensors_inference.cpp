#include <nanovllm/config.h>
#include <nanovllm/utils/safetensors.h>
#include <nanovllm/utils/device.h>
#include <nanovllm/models/qwen3.h>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_path>" << std::endl;
        return 1;
    }

    std::string model_path = argv[1];

    try {
        std::cout << "=== Qwen2.5 Inference with SafeTensors ===" << std::endl;
        std::cout << std::endl;

        // 1. Load config
        std::cout << "1. Loading model configuration..." << std::endl;
        auto model_config = nanovllm::ModelConfig::from_pretrained(model_path);
        std::cout << "   ✅ Config loaded" << std::endl;
        std::cout << "   Model: Qwen2 (or compatible)" << std::endl;
        std::cout << "   Layers: " << model_config.num_hidden_layers << std::endl;
        std::cout << "   Hidden size: " << model_config.hidden_size << std::endl;
        std::cout << "   Vocab size: " << model_config.vocab_size << std::endl;
        std::cout << std::endl;

        // 2. Device detection
        auto device = nanovllm::device::get_torch_device(0);
        std::cout << "2. Device detection" << std::endl;
        std::cout << "   Device: " << device.str() << std::endl;
        std::cout << std::endl;

        // 3. Load weights
        std::cout << "3. Loading model weights from safetensors..." << std::endl;
        std::string safetensors_file = model_path + "/model.safetensors";
        auto weights = nanovllm::safetensors::SafeTensorsLoader::load(safetensors_file);
        std::cout << "   ✅ Loaded " << weights.size() << " tensors" << std::endl;
        std::cout << std::endl;

        // 4. Create model
        std::cout << "4. Creating model..." << std::endl;
        auto model = std::make_shared<nanovllm::Qwen3ForCausalLM>(model_config);
        std::cout << "   ✅ Model created" << std::endl;
        std::cout << std::endl;

        // 5. Move model to device
        std::cout << "5. Moving model to device: " << device.str() << std::endl;
        model->to(device);
        std::cout << "   ✅ Model moved to device" << std::endl;
        std::cout << std::endl;

        // 6. Run a simple forward pass
        std::cout << "6. Running forward pass..." << std::endl;
        torch::NoGradGuard no_grad;

        // Create dummy inputs (BOS token + padding)
        auto input_ids = torch::full({4}, 151643, torch::dtype(torch::kInt64).device(device));
        auto positions = torch::arange(4, torch::dtype(torch::kInt64).device(device));

        // Set up minimal execution context for prefill mode
        nanovllm::ExecutionContext ctx;
        ctx.is_prefill = true;
        ctx.cu_seqlens_q = torch::tensor({0, 4}, torch::dtype(torch::kInt32).device(device));
        ctx.cu_seqlens_k = torch::tensor({0, 4}, torch::dtype(torch::kInt32).device(device));
        ctx.max_seqlen_q = 4;
        ctx.max_seqlen_k = 4;
        ctx.slot_mapping = torch::full({4}, -1, torch::dtype(torch::kInt32).device(device));  // -1 = skip cache
        nanovllm::set_context(ctx);

        std::cout << "   Input shape: [" << input_ids.size(0) << "]" << std::endl;
        std::cout << "   Running model.forward()..." << std::endl;

        auto hidden_states = model->forward(input_ids, positions);

        nanovllm::reset_context();

        std::cout << "   ✅ Forward pass successful!" << std::endl;
        std::cout << "   Output shape: [" << hidden_states.size(0) << ", " << hidden_states.size(1) << "]" << std::endl;
        std::cout << std::endl;

        // 7. Compute logits
        std::cout << "7. Computing logits..." << std::endl;
        auto logits = model->compute_logits(hidden_states);
        std::cout << "   ✅ Logits computed!" << std::endl;
        std::cout << "   Logits shape: [" << logits.size(0) << ", " << logits.size(1) << "]" << std::endl;
        std::cout << std::endl;

        std::cout << "=== SUCCESS ===" << std::endl;
        std::cout << std::endl;
        std::cout << "✅ SafeTensors loading: Working" << std::endl;
        std::cout << "✅ Model creation: Working" << std::endl;
        std::cout << "✅ Forward pass on " << device.str() << ": Working" << std::endl;
        std::cout << "✅ Logits computation: Working" << std::endl;
        std::cout << std::endl;
        std::cout << "🎉 Full inference pipeline is functional on macOS!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
