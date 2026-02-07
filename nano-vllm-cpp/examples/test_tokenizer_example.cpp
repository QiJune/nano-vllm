#include <nanovllm/utils/hf_tokenizer.h>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_path>" << std::endl;
        return 1;
    }

    std::string model_path = argv[1];

    try {
        std::cout << "=== HuggingFace Tokenizer Test ===" << std::endl;
        std::cout << std::endl;

        // Load tokenizer
        std::cout << "Loading tokenizer from: " << model_path << std::endl;
        auto tokenizer = nanovllm::HFTokenizer::from_pretrained(model_path);

        std::cout << "✅ Tokenizer loaded successfully!" << std::endl;
        std::cout << "   Vocabulary size: " << tokenizer->vocab_size() << std::endl;
        std::cout << "   EOS token ID: " << tokenizer->eos_token_id() << std::endl;
        std::cout << std::endl;

        // Test encoding
        std::vector<std::string> test_prompts = {
            "Hello, how are you?",
            "Once upon a time",
            "The quick brown fox jumps over the lazy dog"
        };

        for (const auto& prompt : test_prompts) {
            std::cout << "Prompt: \"" << prompt << "\"" << std::endl;

            auto token_ids = tokenizer->encode(prompt);
            std::cout << "  Encoded: [";
            for (size_t i = 0; i < std::min(token_ids.size(), size_t(10)); i++) {
                std::cout << token_ids[i];
                if (i < std::min(token_ids.size(), size_t(10)) - 1) {
                    std::cout << ", ";
                }
            }
            if (token_ids.size() > 10) {
                std::cout << ", ...";
            }
            std::cout << "]" << std::endl;
            std::cout << "  Num tokens: " << token_ids.size() << std::endl;

            // Test decoding
            auto decoded = tokenizer->decode(token_ids);
            std::cout << "  Decoded: \"" << decoded << "\"" << std::endl;
            std::cout << "  Match: " << (decoded == prompt ? "✅ Yes" : "❌ No") << std::endl;
            std::cout << std::endl;
        }

        std::cout << "=== Tokenizer Test Complete ===" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
