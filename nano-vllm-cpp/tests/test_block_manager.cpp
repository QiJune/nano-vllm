#include "nanovllm/engine/block_manager.h"
#include "nanovllm/engine/sequence.h"
#include "nanovllm/sampling_params.h"
#include <gtest/gtest.h>
#include <vector>

using namespace nanovllm;

class BlockManagerTest : public ::testing::Test {
protected:
    static constexpr int BLOCK_SIZE = 256;
    static constexpr int NUM_BLOCKS = 10;

    BlockManager* block_manager;

    void SetUp() override {
        block_manager = new BlockManager(NUM_BLOCKS, BLOCK_SIZE);
    }

    void TearDown() override {
        delete block_manager;
    }

    std::vector<int32_t> make_tokens(int start, int count) {
        std::vector<int32_t> tokens;
        for (int i = 0; i < count; i++) {
            tokens.push_back(start + i);
        }
        return tokens;
    }
};

TEST_F(BlockManagerTest, ComputeHash) {
    // Test basic hash computation
    std::vector<int32_t> tokens1 = {1, 2, 3, 4, 5};
    std::vector<int32_t> tokens2 = {1, 2, 3, 4, 5};
    std::vector<int32_t> tokens3 = {5, 4, 3, 2, 1};

    int64_t hash1 = BlockManager::compute_hash(tokens1);
    int64_t hash2 = BlockManager::compute_hash(tokens2);
    int64_t hash3 = BlockManager::compute_hash(tokens3);

    // Same tokens should give same hash
    EXPECT_EQ(hash1, hash2);

    // Different tokens should give different hash (very high probability)
    EXPECT_NE(hash1, hash3);

    // Test prefix hash chaining
    int64_t hash_with_prefix = BlockManager::compute_hash(tokens1, 12345);
    EXPECT_NE(hash1, hash_with_prefix);
}

TEST_F(BlockManagerTest, BasicAllocation) {
    // Create a sequence with exactly 1 block
    std::vector<int32_t> tokens = make_tokens(0, BLOCK_SIZE);
    Sequence seq(tokens);

    EXPECT_TRUE(block_manager->can_allocate(&seq));
    EXPECT_EQ(block_manager->num_free_blocks(), NUM_BLOCKS);

    // Allocate blocks
    block_manager->allocate(&seq);

    EXPECT_EQ(seq.block_table().size(), 1);
    EXPECT_EQ(block_manager->num_free_blocks(), NUM_BLOCKS - 1);
    EXPECT_EQ(block_manager->num_used_blocks(), 1);

    // Deallocate
    block_manager->deallocate(&seq);

    EXPECT_EQ(seq.block_table().size(), 0);
    EXPECT_EQ(block_manager->num_free_blocks(), NUM_BLOCKS);
    EXPECT_EQ(block_manager->num_used_blocks(), 0);
}

TEST_F(BlockManagerTest, MultiBlockAllocation) {
    // Create a sequence with 3 blocks
    int num_tokens = BLOCK_SIZE * 2 + BLOCK_SIZE / 2;
    std::vector<int32_t> tokens = make_tokens(0, num_tokens);
    Sequence seq(tokens);

    EXPECT_EQ(seq.num_blocks(), 3);
    EXPECT_TRUE(block_manager->can_allocate(&seq));

    block_manager->allocate(&seq);

    EXPECT_EQ(seq.block_table().size(), 3);
    EXPECT_EQ(block_manager->num_free_blocks(), NUM_BLOCKS - 3);
    EXPECT_EQ(block_manager->num_used_blocks(), 3);
}

TEST_F(BlockManagerTest, PrefixCaching) {
    // Create two sequences with shared prefix
    std::vector<int32_t> prefix = make_tokens(0, BLOCK_SIZE);
    std::vector<int32_t> suffix1 = make_tokens(BLOCK_SIZE, BLOCK_SIZE);
    std::vector<int32_t> suffix2 = make_tokens(BLOCK_SIZE + 100, BLOCK_SIZE);

    // First sequence: prefix + suffix1
    std::vector<int32_t> tokens1 = prefix;
    tokens1.insert(tokens1.end(), suffix1.begin(), suffix1.end());
    Sequence seq1(tokens1);

    // Second sequence: same prefix + different suffix
    std::vector<int32_t> tokens2 = prefix;
    tokens2.insert(tokens2.end(), suffix2.begin(), suffix2.end());
    Sequence seq2(tokens2);

    // Allocate first sequence
    block_manager->allocate(&seq1);
    EXPECT_EQ(seq1.num_cached_tokens(), 0);  // No cache hit for first allocation
    EXPECT_EQ(block_manager->num_used_blocks(), 2);

    // Allocate second sequence - should reuse first block
    block_manager->allocate(&seq2);
    EXPECT_EQ(seq2.num_cached_tokens(), BLOCK_SIZE);  // First block is cached
    EXPECT_EQ(block_manager->num_used_blocks(), 3);  // Only one new block allocated

    // First blocks should be the same
    EXPECT_EQ(seq1.block_table()[0], seq2.block_table()[0]);

    // Second blocks should be different
    EXPECT_NE(seq1.block_table()[1], seq2.block_table()[1]);
}

TEST_F(BlockManagerTest, RefCounting) {
    // Create two sequences with same tokens (full sharing)
    std::vector<int32_t> tokens = make_tokens(0, BLOCK_SIZE);
    Sequence seq1(tokens);
    Sequence seq2(tokens);

    // Allocate both
    block_manager->allocate(&seq1);
    block_manager->allocate(&seq2);

    // Should share the same block
    EXPECT_EQ(seq1.block_table()[0], seq2.block_table()[0]);
    EXPECT_EQ(block_manager->num_used_blocks(), 1);  // Only one block used
    EXPECT_EQ(seq2.num_cached_tokens(), BLOCK_SIZE);  // Fully cached

    // Deallocate first sequence - block should still be used
    block_manager->deallocate(&seq1);
    EXPECT_EQ(block_manager->num_used_blocks(), 1);

    // Deallocate second sequence - block should be freed
    block_manager->deallocate(&seq2);
    EXPECT_EQ(block_manager->num_used_blocks(), 0);
    EXPECT_EQ(block_manager->num_free_blocks(), NUM_BLOCKS);
}

TEST_F(BlockManagerTest, CanAllocate) {
    // Fill up all blocks
    std::vector<Sequence> sequences;
    for (int i = 0; i < NUM_BLOCKS; i++) {
        std::vector<int32_t> tokens = make_tokens(i * 1000, BLOCK_SIZE);
        sequences.emplace_back(tokens);
        block_manager->allocate(&sequences.back());
    }

    EXPECT_EQ(block_manager->num_free_blocks(), 0);

    // Should not be able to allocate more
    std::vector<int32_t> new_tokens = make_tokens(10000, BLOCK_SIZE);
    Sequence new_seq(new_tokens);
    EXPECT_FALSE(block_manager->can_allocate(&new_seq));

    // Deallocate one sequence
    block_manager->deallocate(&sequences[0]);
    EXPECT_TRUE(block_manager->can_allocate(&new_seq));
}

TEST_F(BlockManagerTest, AppendToken) {
    // Create a sequence and allocate
    std::vector<int32_t> tokens = make_tokens(0, 10);
    Sequence seq(tokens);
    block_manager->allocate(&seq);

    int initial_blocks = seq.block_table().size();

    // Append tokens until we need a new block
    for (int i = 0; i < BLOCK_SIZE - 10 + 1; i++) {
        seq.append_token(1000 + i);

        if (block_manager->can_append(&seq)) {
            block_manager->may_append(&seq);
        }
    }

    // Should have allocated a new block
    EXPECT_GT(seq.block_table().size(), initial_blocks);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
