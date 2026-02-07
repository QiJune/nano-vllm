#include "nanovllm/engine/block_manager.h"
#include <xxhash.h>
#include <algorithm>
#include <stdexcept>
#include <cstring>

namespace nanovllm {

BlockManager::BlockManager(int64_t num_blocks, int32_t block_size)
    : block_size_(block_size) {

    if (num_blocks <= 0) {
        throw std::invalid_argument("num_blocks must be positive");
    }
    if (block_size <= 0) {
        throw std::invalid_argument("block_size must be positive");
    }

    // Initialize all blocks
    blocks_.reserve(num_blocks);
    for (int64_t i = 0; i < num_blocks; i++) {
        blocks_.emplace_back(i);
        free_block_ids_.push_back(i);
    }
}

int64_t BlockManager::compute_hash(const std::vector<int32_t>& token_ids,
                                    int64_t prefix_hash) {
    XXH64_state_t* state = XXH64_createState();
    if (!state) {
        throw std::runtime_error("Failed to create xxhash state");
    }

    XXH64_reset(state, 0);

    // Hash prefix if provided (little-endian)
    if (prefix_hash != -1) {
        uint64_t prefix_le = static_cast<uint64_t>(prefix_hash);
        XXH64_update(state, &prefix_le, sizeof(prefix_le));
    }

    // Hash token IDs
    if (!token_ids.empty()) {
        XXH64_update(state, token_ids.data(),
                     token_ids.size() * sizeof(int32_t));
    }

    int64_t hash = static_cast<int64_t>(XXH64_digest(state));
    XXH64_freeState(state);

    return hash;
}

bool BlockManager::can_allocate(const Sequence* seq) const {
    return static_cast<int64_t>(free_block_ids_.size()) >= seq->num_blocks();
}

Block* BlockManager::allocate_block(int64_t block_id) {
    Block* block = &blocks_[block_id];

    if (block->ref_count() != 0) {
        throw std::runtime_error("Attempting to allocate block with ref_count != 0");
    }

    block->reset();

    // Remove from free list - O(n) operation but necessary for prefix caching
    // Python uses deque which also has O(n) remove, so this matches Python behavior
    // Note: Could optimize with unordered_set if this becomes bottleneck
    auto it = std::find(free_block_ids_.begin(), free_block_ids_.end(), block_id);
    if (it == free_block_ids_.end()) {
        throw std::runtime_error("Block not in free list");
    }
    free_block_ids_.erase(it);

    // Add to used set - O(log n) or O(1) average
    used_block_ids_.insert(block_id);

    return block;
}

void BlockManager::deallocate_block(int64_t block_id) {
    Block* block = &blocks_[block_id];

    if (block->ref_count() != 0) {
        throw std::runtime_error("Attempting to deallocate block with ref_count != 0");
    }

    // Remove from used set
    used_block_ids_.erase(block_id);

    // Add to free list
    free_block_ids_.push_back(block_id);
}

void BlockManager::allocate(Sequence* seq) {
    if (!seq->block_table().empty()) {
        throw std::invalid_argument("Sequence already has blocks allocated");
    }

    int64_t h = -1;
    bool cache_miss = false;

    for (int32_t i = 0; i < seq->num_blocks(); i++) {
        std::vector<int32_t> token_ids = seq->block(i);

        // Compute hash only for full blocks
        if (static_cast<int32_t>(token_ids.size()) == block_size_) {
            h = compute_hash(token_ids, h);
        } else {
            h = -1;
        }

        // Check cache hit
        int64_t block_id = -1;
        auto it = hash_to_block_id_.find(h);
        if (h != -1 && it != hash_to_block_id_.end()) {
            block_id = it->second;
            // Verify token IDs match (hash collision check)
            if (blocks_[block_id].token_ids() != token_ids) {
                cache_miss = true;
            }
        } else {
            cache_miss = true;
        }

        Block* block = nullptr;

        if (cache_miss) {
            // Allocate new block - optimized O(1) path for common case
            // Take from front of free list
            if (free_block_ids_.empty()) {
                throw std::runtime_error("No free blocks available");
            }
            block_id = free_block_ids_.front();
            free_block_ids_.pop_front();  // O(1) for deque

            block = &blocks_[block_id];
            if (block->ref_count() != 0) {
                throw std::runtime_error("Free block has non-zero ref_count");
            }
            block->reset();
            used_block_ids_.insert(block_id);
        } else {
            // Cache hit: reuse block
            seq->set_num_cached_tokens(seq->num_cached_tokens() + block_size_);

            if (used_block_ids_.count(block_id) > 0) {
                // Block already in use, increment ref count
                block = &blocks_[block_id];
                block->increment_ref();
            } else {
                // Block cached but not currently used - need to move from free list
                block = allocate_block(block_id);  // O(n) but rare (cache hit case)
            }
        }

        // Update hash mapping for full blocks
        if (h != -1) {
            block->update(h, token_ids);
            hash_to_block_id_[h] = block_id;
        }

        // Add to sequence block table
        seq->block_table().push_back(block_id);
    }
}

void BlockManager::deallocate(Sequence* seq) {
    // Deallocate blocks in reverse order
    auto& block_table = seq->block_table();

    for (auto it = block_table.rbegin(); it != block_table.rend(); ++it) {
        int64_t block_id = *it;
        Block* block = &blocks_[block_id];

        block->decrement_ref();
        if (block->ref_count() == 0) {
            deallocate_block(block_id);
        }
    }

    // Clear sequence state
    seq->set_num_cached_tokens(0);
    block_table.clear();
}

bool BlockManager::can_append(const Sequence* seq) const {
    // Need a new block if we're about to start a new block
    int32_t tokens_in_last_block = seq->size() % block_size_;
    bool needs_new_block = (tokens_in_last_block == 0);  // Just finished a block, need new one

    // Actually the Python code checks if tokens_in_last_block == 1
    // which means we just added the first token to a new block
    needs_new_block = (tokens_in_last_block == 1);

    if (needs_new_block) {
        return !free_block_ids_.empty();
    }
    return true;
}

void BlockManager::may_append(Sequence* seq) {
    auto& block_table = seq->block_table();
    if (block_table.empty()) {
        throw std::runtime_error("Sequence has no blocks allocated");
    }

    int64_t last_block_id = block_table.back();
    Block* last_block = &blocks_[last_block_id];

    int32_t tokens_in_last_block = seq->size() % block_size_;

    if (tokens_in_last_block == 1) {
        // Just added first token to a new block, need to allocate actual block
        if (last_block->hash() == -1) {
            throw std::runtime_error("Expected last block to have hash when appending");
        }

        int64_t new_block_id = free_block_ids_[0];
        allocate_block(new_block_id);
        block_table.push_back(new_block_id);

    } else if (tokens_in_last_block == 0) {
        // Just completed a block, compute its hash
        if (last_block->hash() != -1) {
            throw std::runtime_error("Expected last block to not have hash");
        }

        std::vector<int32_t> token_ids = seq->block(seq->num_blocks() - 1);

        // Get prefix hash from previous block
        int64_t prefix_hash = -1;
        if (block_table.size() > 1) {
            int64_t prev_block_id = block_table[block_table.size() - 2];
            prefix_hash = blocks_[prev_block_id].hash();
        }

        int64_t h = compute_hash(token_ids, prefix_hash);
        last_block->update(h, token_ids);
        hash_to_block_id_[h] = last_block_id;

    } else {
        // Still filling current block, nothing to do
        if (last_block->hash() != -1) {
            throw std::runtime_error("Expected last block to not have hash while filling");
        }
    }
}

} // namespace nanovllm
