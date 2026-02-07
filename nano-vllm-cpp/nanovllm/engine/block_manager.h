#pragma once

#include "nanovllm/engine/sequence.h"
#include <vector>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <cstdint>

namespace nanovllm {

/**
 * A single block in the KV cache.
 *
 * Each block can store BLOCK_SIZE tokens' KV states.
 * Blocks are reference counted and can be shared across sequences
 * through prefix caching.
 */
class Block {
public:
    explicit Block(int64_t block_id)
        : block_id_(block_id), ref_count_(0), hash_(-1) {}

    int64_t block_id() const { return block_id_; }
    int32_t ref_count() const { return ref_count_; }
    int64_t hash() const { return hash_; }
    const std::vector<int32_t>& token_ids() const { return token_ids_; }

    /**
     * Update block with new hash and token IDs.
     */
    void update(int64_t hash, const std::vector<int32_t>& token_ids) {
        hash_ = hash;
        token_ids_ = token_ids;
    }

    /**
     * Reset block for reuse (ref_count = 1, clear hash and tokens).
     */
    void reset() {
        ref_count_ = 1;
        hash_ = -1;
        token_ids_.clear();
    }

    void increment_ref() { ref_count_++; }
    void decrement_ref() { ref_count_--; }

private:
    int64_t block_id_;
    int32_t ref_count_;
    int64_t hash_;  ///< xxhash64 of block contents (with prefix chain)
    std::vector<int32_t> token_ids_;  ///< Token IDs stored in this block
};

/**
 * Manages allocation of KV cache blocks with prefix caching.
 *
 * Key features:
 * - Reference counting for shared blocks
 * - xxhash64-based prefix caching with hash chaining
 * - Free block pool management
 *
 * Thread-safety: Not thread-safe. External synchronization required.
 */
class BlockManager {
public:
    /**
     * Create a block manager.
     *
     * @param num_blocks Total number of blocks available
     * @param block_size Size of each block in tokens
     */
    BlockManager(int64_t num_blocks, int32_t block_size);

    /**
     * Compute xxhash64 of token IDs with optional prefix hash.
     *
     * Hash chaining: hash(prefix_hash || token_ids)
     * This enables detecting shared prefixes across sequences.
     *
     * @param token_ids Token IDs to hash
     * @param prefix_hash Hash of previous block (-1 if none)
     * @return 64-bit hash value
     */
    static int64_t compute_hash(const std::vector<int32_t>& token_ids,
                                 int64_t prefix_hash = -1);

    /**
     * Check if enough free blocks are available for a sequence.
     *
     * @param seq Sequence to check
     * @return true if allocation would succeed
     */
    bool can_allocate(const Sequence* seq) const;

    /**
     * Allocate blocks for a sequence, using prefix cache when possible.
     *
     * This implements the core prefix caching logic:
     * - For each block in the sequence:
     *   - Compute hash with prefix chain
     *   - Check if hash exists in cache and tokens match
     *   - If cache hit: reuse block, increment ref_count
     *   - If cache miss: allocate new block from free pool
     *
     * Updates seq->block_table and seq->num_cached_tokens.
     *
     * @param seq Sequence to allocate blocks for
     */
    void allocate(Sequence* seq);

    /**
     * Deallocate blocks for a sequence.
     *
     * Decrements ref_count for all blocks. Blocks with ref_count==0
     * are returned to the free pool.
     *
     * @param seq Sequence to deallocate blocks for
     */
    void deallocate(Sequence* seq);

    /**
     * Check if a new token can be appended to the sequence.
     *
     * During decode, each sequence generates one token at a time.
     * A new block is needed when we exceed the current block's capacity.
     *
     * @param seq Sequence to check
     * @return true if append would succeed
     */
    bool can_append(const Sequence* seq) const;

    /**
     * Prepare sequence for appending a new token (during decode).
     *
     * If the sequence has filled its last block, allocate a new one.
     * If the last block just became full, compute its hash and update cache.
     *
     * @param seq Sequence to prepare for append
     */
    void may_append(Sequence* seq);

    // Statistics
    int64_t num_free_blocks() const { return static_cast<int64_t>(free_block_ids_.size()); }
    int64_t num_used_blocks() const { return static_cast<int64_t>(used_block_ids_.size()); }
    int64_t num_total_blocks() const { return static_cast<int64_t>(blocks_.size()); }

private:
    /**
     * Allocate a specific block (internal).
     */
    Block* allocate_block(int64_t block_id);

    /**
     * Deallocate a specific block (internal).
     */
    void deallocate_block(int64_t block_id);

    int32_t block_size_;
    std::vector<Block> blocks_;  ///< All blocks (indexed by block_id)
    std::unordered_map<int64_t, int64_t> hash_to_block_id_;  ///< Prefix cache lookup
    std::deque<int64_t> free_block_ids_;  ///< Free block pool (FIFO)
    std::unordered_set<int64_t> used_block_ids_;  ///< Currently used blocks
};

} // namespace nanovllm
